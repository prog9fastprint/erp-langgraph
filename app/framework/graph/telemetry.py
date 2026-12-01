"""Error classification, redacted tool telemetry, and provider token accounting."""

import asyncio
import json
import logging
import re

import httpx
from langchain_core.messages import AIMessage
from pydantic import ValidationError

_SECRET_KEYS = {
    "api_key", "access_token", "auth_token", "user_token", "refresh_token",
    "password", "authorization", "cookie", "headers", "token", "secret",
    "pdf_path", "file_path", "storage_path", "internal_path",
}
_LARGE_TOOL_PAYLOAD_BYTES = 32 * 1024
ERROR_CATEGORIES = frozenset({
    "permission_denied",
    "validation_error",
    "upstream_timeout",
    "upstream_http_4xx",
    "upstream_http_5xx",
    "rag_unavailable",
    "invalid_connector_response",
    "connector_exception",
})


class InvalidConnectorResponseError(TypeError):
    """Raised when a connector returns a non-dictionary tool payload."""


def scrub_secrets(value):
    """Recursively strip secret-bearing keys from nested payloads before model exposure."""
    if isinstance(value, dict):
        return {str(key): scrub_secrets(item) for key, item in value.items() if str(key).casefold() not in _SECRET_KEYS}
    if isinstance(value, (list, tuple)):
        return [scrub_secrets(item) for item in value]
    return value


def count_records(result: dict) -> int | None:
    """Return record count from common tool payload envelopes, or None if unavailable."""
    for key in ("records_found", "total_count", "count"):
        if type(result.get(key)) is int and result[key] >= 0:
            return result[key]
    for key in ("results", "records", "items", "rows", "data"):
        if isinstance(result.get(key), list):
            return len(result[key])
    return None


def sanitize_request_id(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "", value)[:64]
    return cleaned or None


def _positive_ints(values) -> list[int]:
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(value for value in values if type(value) is int and value > 0))


def effective_company_ids(effective: dict, result: dict | None = None) -> list[int]:
    if isinstance(result, dict):
        from_result = _positive_ints(result.get("company_ids"))
        if from_result:
            return from_result
    from_effective = _positive_ints(effective.get("company_ids"))
    if from_effective:
        return from_effective
    company_id = effective.get("company_id")
    if type(company_id) is int and company_id > 0:
        return [company_id]
    return []


def _exception_chain(exc: BaseException):
    seen_ids: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen_ids:
        seen_ids.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _extract_status_code(exc: BaseException) -> int | None:
    for current in _exception_chain(exc):
        code = getattr(current, "status_code", None)
        if type(code) is int:
            return code
        response = getattr(current, "response", None)
        resp_code = getattr(response, "status_code", None)
        if type(resp_code) is int:
            return resp_code
    return None


def classify_tool_error(
    exc: BaseException | None = None,
    *,
    result: dict | None = None,
    is_rag: bool = False,
) -> str | None:
    """Classify a tool exception or error payload into a stable observability category."""
    if exc is not None:
        if isinstance(exc, InvalidConnectorResponseError):
            return "invalid_connector_response"
        chain = list(_exception_chain(exc))
        if any(isinstance(cur, ValidationError) for cur in chain):
            return "validation_error"
        if any(isinstance(cur, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)) for cur in chain):
            return "upstream_timeout"
        if any(isinstance(cur, PermissionError) for cur in chain):
            return "permission_denied"
        code = _extract_status_code(exc)
        if code == 403:
            return "permission_denied"
        if isinstance(code, int) and 400 <= code < 500:
            return "upstream_http_4xx"
        if isinstance(code, int) and 500 <= code < 600:
            return "upstream_http_5xx"
        msg = " ".join(str(cur) for cur in chain).casefold()
        if "timeout" in msg or "timed out" in msg:
            return "upstream_timeout"
        if is_rag:
            return "rag_unavailable"
        return "connector_exception"

    if result is None:
        return None
    if not isinstance(result, dict):
        return "invalid_connector_response"
    if not result.get("error"):
        return None
    explicit = result.get("error_category")
    if isinstance(explicit, str) and explicit in ERROR_CATEGORIES:
        return explicit
    code = result.get("status_code") if type(result.get("status_code")) is int else None
    if code == 403:
        return "permission_denied"
    if isinstance(code, int) and 400 <= code < 500:
        return "upstream_http_4xx"
    if isinstance(code, int) and 500 <= code < 600:
        return "upstream_http_5xx"
    err_text = str(result.get("error") or "").casefold()
    if "fields" in result or any(tok in err_text for tok in ("invalid tool arguments", "tidak valid", "validation")):
        return "validation_error"
    if any(
        tok in err_text
        for tok in (
            "permission", "forbidden", "tidak memiliki akses", "approval is required",
            "authorized company is required", "tool unavailable", "unauthorized",
        )
    ):
        return "permission_denied"
    if "timeout" in err_text or "timed out" in err_text:
        return "upstream_timeout"
    if any(tok in err_text for tok in ("format respons", "must be a dictionary", "invalid response")):
        return "invalid_connector_response"
    if is_rag or ("rag" in err_text and "unavailable" in err_text) or ("vector" in err_text and "unavailable" in err_text):
        return "rag_unavailable"
    return "connector_exception"


def serialize_tool_payload(result: dict) -> tuple[dict, str, int]:
    """Scrub a tool result, attach empty-result hint when needed, and compute UTF-8 byte length."""
    payload = scrub_secrets(result)
    if not payload or count_records(payload) == 0:
        payload["hint"] = "No matching records. Review the scope, date range or filters."
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    return payload, serialized, len(serialized.encode("utf-8"))


def emit_tool_log(
    log: logging.Logger,
    *,
    request_id: str | None,
    agent_id: str,
    tool_name: str,
    effective_companies: list[int],
    elapsed_ms: float,
    payload_bytes: int,
    records_found: int | None,
    error_category: str | None,
    status: str,
) -> None:
    """Emit redacted JSON tool telemetry and warn when serialized ToolMessage exceeds 32 KB."""
    clean_req_id = sanitize_request_id(request_id)
    entry = {
        "event": "tool_execution",
        "request_id": clean_req_id,
        "agent_id": str(agent_id),
        "tool_name": str(tool_name),
        "effective_company_ids": list(effective_companies),
        "elapsed_ms": round(float(elapsed_ms), 2),
        "payload_bytes": int(payload_bytes),
        "records_found": records_found,
        "error_category": error_category,
        "status": status,
    }
    log_fn = log.warning if status == "error" else log.info
    log_fn("%s", json.dumps(entry, ensure_ascii=False, sort_keys=True))
    if payload_bytes > _LARGE_TOOL_PAYLOAD_BYTES:
        log.warning(
            "%s",
            json.dumps(
                {
                    "event": "tool_payload_large",
                    "request_id": clean_req_id,
                    "agent_id": str(agent_id),
                    "tool_name": str(tool_name),
                    "payload_bytes": int(payload_bytes),
                    "threshold_bytes": _LARGE_TOOL_PAYLOAD_BYTES,
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )


def _non_negative_int(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def extract_token_usage(response: AIMessage) -> tuple[int, int, int] | None:
    """Extract provider (input, output, total) token counts from usage_metadata or response_metadata."""
    candidates = [getattr(response, "usage_metadata", None)]
    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        for key in ("token_usage", "usage", "usage_metadata"):
            candidates.append(resp_meta.get(key))
    for usage in candidates:
        if not isinstance(usage, dict):
            continue
        input_tokens = next(
            (val for key in ("input_tokens", "prompt_tokens", "prompt_token_count")
             if (val := _non_negative_int(usage.get(key))) is not None),
            None,
        )
        output_tokens = next(
            (val for key in ("output_tokens", "completion_tokens", "candidates_token_count")
             if (val := _non_negative_int(usage.get(key))) is not None),
            None,
        )
        total_tokens = next(
            (val for key in ("total_tokens", "total_token_count")
             if (val := _non_negative_int(usage.get(key))) is not None),
            None,
        )
        if input_tokens is not None or output_tokens is not None or total_tokens is not None:
            in_tok = input_tokens or 0
            out_tok = output_tokens or 0
            tot_tok = total_tokens if total_tokens is not None else (in_tok + out_tok)
            return in_tok, out_tok, tot_tok
    return None
