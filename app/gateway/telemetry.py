"""Gateway response serialization, HTTP status classification, and redacted request telemetry."""

import json
import logging
import time
from typing import Any, Dict, Optional

from fastapi import Request

from app.core.metrics import MetricsRegistry, metrics as default_metrics
from app.schemas.chat import ChatResponse, ChatUsageDetail
from app.services.llm import get_default_model_name

logger = logging.getLogger("api_main")


def classify_http_status(status_code: int) -> str:
    """Map an HTTP status code to a stable observability error category."""
    if status_code in (401, 403):
        return "permission_denied"
    if status_code == 429:
        return "rate_limited"
    if 400 <= status_code < 500:
        return "validation_error"
    if 500 <= status_code < 600:
        return "internal_error"
    return "http_error"


def registered_agent_label(request: Request, agent_id: str) -> str:
    """Bound Prometheus agent_id labels to registered agent identifiers or 'unknown'."""
    registry = getattr(request.app.state, "agent_registry", None)
    if registry is not None and agent_id in registry.list_agents():
        return agent_id
    return "unknown"


def build_chat_usage(final_state: Dict[str, Any]) -> Optional[ChatUsageDetail]:
    """Build ChatUsageDetail from graph final_state usage_details or fallback summary fields."""
    raw = final_state.get("usage_details")
    if isinstance(raw, dict):
        return ChatUsageDetail.model_validate(raw)
    if any(
        key in final_state
        for key in ("llm_calls", "input_tokens", "output_tokens", "total_tokens", "ttft_ms", "payload_bytes")
    ):
        return ChatUsageDetail(
            primary_provider=str(final_state.get("active_provider") or ""),
            primary_model=str(final_state.get("active_model") or get_default_model_name()),
            llm_calls=int(final_state.get("llm_calls") or 0),
            input_tokens=int(final_state.get("input_tokens") or 0),
            output_tokens=int(final_state.get("output_tokens") or 0),
            cached_input_tokens=int(final_state.get("cached_input_tokens") or 0),
            reasoning_tokens=int(final_state.get("reasoning_tokens") or 0),
            total_tokens=int(final_state.get("total_tokens") or 0),
            llm_elapsed_ms=round(float(final_state.get("llm_elapsed_ms") or 0.0), 2),
            ttft_ms=final_state.get("ttft_ms"),
            payload_bytes=int(final_state.get("payload_bytes") or 0),
            llm_payload_bytes=int(final_state.get("llm_payload_bytes") or final_state.get("payload_bytes") or 0),
            compacted_tools_count=int(final_state.get("compacted_tools_count") or 0),
        )
    return None


def build_error_response_payload(detail: str, partial_usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build error JSON payload carrying optional partial usage telemetry."""
    payload: Dict[str, Any] = {"detail": detail}
    if isinstance(partial_usage, dict):
        payload["usage"] = ChatUsageDetail.model_validate(partial_usage).model_dump()
    return payload


def build_chat_response(final_state: Dict[str, Any], started_at: float) -> ChatResponse:
    """Serialize final AgentState into ChatResponse with resolved_company_id and timing."""
    raw_status = final_state.get("verification_status")
    if raw_status is not None:
        verification_status_str = str(raw_status.value) if hasattr(raw_status, "value") else str(raw_status)
    else:
        verification_status_str = None

    raw_company_id = final_state.get("company_id")
    resolved_company_id = int(raw_company_id) if raw_company_id is not None else None
    raw_company_ids = final_state.get("company_ids")
    resolved_company_ids = [int(c) for c in raw_company_ids] if raw_company_ids else None
    execution_time_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    model_used = final_state.get("active_model") or get_default_model_name()
    query_mode = final_state.get("query_mode")
    needs_clarification = bool(
        final_state.get("needs_clarification") or query_mode == "clarification"
    )

    return ChatResponse(
        final_answer=final_state.get("final_answer"),
        detected_domain=final_state.get("detected_domain"),
        verification_status=verification_status_str,
        error_message=final_state.get("error_message"),
        suggested_followups=final_state.get("suggested_followups") or [],
        resolved_company_id=resolved_company_id,
        resolved_company_ids=resolved_company_ids,
        execution_time_ms=execution_time_ms,
        model_used=model_used,
        table_query_meta=final_state.get("table_query_meta"),
        entity_links=final_state.get("entity_links") or [],
        sources=final_state.get("sources") or [],
        needs_clarification=needs_clarification,
        query_mode=query_mode,
        usage=build_chat_usage(final_state),
    )


def request_context_telemetry_fields(
    payload: Any,
    *,
    service_key_verified: Optional[bool] = None,
) -> Dict[str, Any]:
    """Return non-PII integer/boolean request context counts for diagnostic logs."""
    roles = getattr(payload, "user_roles", None)
    attachments = getattr(payload, "attachments", None)
    thread_attachments = getattr(payload, "thread_attachments", None)
    effective_roles = (roles if service_key_verified is True else ()) or ()
    fields: Dict[str, Any] = {
        "user_roles_count": len(effective_roles),
        "attachments_count": len(attachments or ()),
        "thread_attachments_count": len(thread_attachments or ()),
    }
    if service_key_verified is not None:
        fields["service_key_verified"] = bool(service_key_verified)
    return fields


def emit_request_log(
    *,
    request: Request,
    request_id: str,
    transport: str,
    agent_id: str,
    effective_company_ids: list[int],
    elapsed_ms: float,
    status_code: int,
    status_label: str,
    error_category: Optional[str] = None,
    tool_error_categories: Optional[list[str]] = None,
    llm_calls: Optional[int] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    llm_elapsed_ms: Optional[float] = None,
    ttft_ms: Optional[float] = None,
    payload_bytes: Optional[int] = None,
    llm_payload_bytes: Optional[int] = None,
    compacted_tools_count: Optional[int] = None,
    exception_type: Optional[str] = None,
    service_key_verified: Optional[bool] = None,
    user_roles_count: Optional[int] = None,
    attachments_count: Optional[int] = None,
    thread_attachments_count: Optional[int] = None,
    metrics_registry: MetricsRegistry = default_metrics,
) -> None:
    """Emit a redacted JSON request log and update Prometheus request metrics."""
    metrics_registry.record_request(
        registered_agent_label(request, agent_id), transport, status_label, status_code, elapsed_ms,
        llm_calls=llm_calls, input_tokens=input_tokens, output_tokens=output_tokens, ttft_ms=ttft_ms,
    )
    entry: Dict[str, Any] = {
        "event": "chat_request",
        "transport": transport,
        "request_id": request_id,
        "agent_id": str(agent_id),
        "effective_company_ids": list(effective_company_ids),
        "elapsed_ms": round(float(elapsed_ms), 2),
        "status_code": int(status_code),
        "status": status_label,
        "error_category": error_category,
        "tool_error_categories": list(tool_error_categories or []),
        "llm_calls": llm_calls,
    }
    if input_tokens is not None:
        entry["input_tokens"] = int(input_tokens)
    if output_tokens is not None:
        entry["output_tokens"] = int(output_tokens)
    if total_tokens is not None:
        entry["total_tokens"] = int(total_tokens)
    if llm_elapsed_ms is not None:
        entry["llm_elapsed_ms"] = round(float(llm_elapsed_ms), 2)
    if ttft_ms is not None:
        entry["ttft_ms"] = round(float(ttft_ms), 2)
    if payload_bytes is not None:
        entry["payload_bytes"] = int(payload_bytes)
    if llm_payload_bytes is not None:
        entry["llm_payload_bytes"] = int(llm_payload_bytes)
    if compacted_tools_count is not None:
        entry["compacted_tools_count"] = int(compacted_tools_count)
    if exception_type is not None:
        entry["exception_type"] = exception_type
    if service_key_verified is not None:
        entry["service_key_verified"] = bool(service_key_verified)
    if user_roles_count is not None:
        entry["user_roles_count"] = int(user_roles_count)
    if attachments_count is not None:
        entry["attachments_count"] = int(attachments_count)
    if thread_attachments_count is not None:
        entry["thread_attachments_count"] = int(thread_attachments_count)
    log_fn = logger.warning if status_label == "error" else logger.info
    log_fn("%s", json.dumps(entry, ensure_ascii=False, sort_keys=True))
