"""SSE event stream generator with bounded queue and proxy keepalive heartbeats."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
import json
import time
from typing import Any, Optional

from fastapi import Request, status

from app.core.config import settings
from app.gateway.security import safe_company_ids
from app.gateway.telemetry import request_context_telemetry_fields
from app.schemas.chat import ChatRequest, ChatResponse


def build_sse_event_generator(
    *,
    request: Request,
    payload: ChatRequest,
    agent_id: str,
    request_id: str,
    started_at: float,
    agent_kwargs: dict[str, Any],
    stream_events: Callable[..., AsyncIterator[tuple[str, dict[str, Any]]]],
    build_response: Callable[[dict[str, Any], float], ChatResponse],
    emit_log: Callable[..., None],
    safe_error_detail: Callable[[Any], str],
    service_key_verified: Optional[bool] = None,
):
    """Create an async SSE frame generator bridging LangGraph events and proxy heartbeats."""
    telemetry_fields = request_context_telemetry_fields(
        payload, service_key_verified=service_key_verified,
    )

    async def _event_generator():
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=256)

        async def _producer():
            try:
                events = stream_events(**agent_kwargs)
                async with aclosing(events):
                    async for event_type, payload_data in events:
                        if event_type in {"step", "tool_start", "tool_end", "token"}:
                            data = json.dumps(payload_data, ensure_ascii=False)
                        elif event_type == "complete":
                            chat_response = build_response(payload_data, started_at)
                            emit_log(
                                request=request,
                                request_id=request_id,
                                transport="sse",
                                agent_id=agent_id,
                                effective_company_ids=safe_company_ids(
                                    payload_data.get("company_ids"),
                                    payload_data.get("company_id"),
                                    payload.company_ids,
                                    payload.company_id,
                                ),
                                elapsed_ms=chat_response.execution_time_ms or (time.perf_counter() - started_at) * 1000.0,
                                status_code=status.HTTP_200_OK,
                                status_label="error" if chat_response.verification_status == "ERROR" else "success",
                                error_category=payload_data.get("last_error_category"),
                                tool_error_categories=payload_data.get("error_categories"),
                                llm_calls=payload_data.get("llm_calls", 0),
                                input_tokens=payload_data.get("input_tokens", 0),
                                output_tokens=payload_data.get("output_tokens", 0),
                                total_tokens=payload_data.get("total_tokens", 0),
                                llm_elapsed_ms=payload_data.get("llm_elapsed_ms", 0.0),
                                ttft_ms=payload_data.get("ttft_ms"),
                                payload_bytes=payload_data.get("payload_bytes", 0),
                                llm_payload_bytes=payload_data.get(
                                    "llm_payload_bytes", payload_data.get("payload_bytes", 0),
                                ),
                                compacted_tools_count=payload_data.get("compacted_tools_count", 0),
                                **telemetry_fields,
                            )
                            data = chat_response.model_dump_json()
                        elif event_type == "error":
                            emit_log(
                                request=request,
                                request_id=request_id,
                                transport="sse",
                                agent_id=agent_id,
                                effective_company_ids=safe_company_ids(payload.company_ids, payload.company_id),
                                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                status_label="error",
                                error_category=payload_data.get("error_category") or "internal_error",
                                **telemetry_fields,
                            )
                            error_body = {"detail": safe_error_detail(payload_data.get("detail", "Unknown error"))}
                            if isinstance(payload_data.get("usage"), dict):
                                error_body["usage"] = payload_data["usage"]
                            data = json.dumps(error_body, ensure_ascii=False)
                        else:
                            continue
                        await q.put(f"event: {event_type}\ndata: {data}\n\n")
            except Exception as exc:
                emit_log(
                    request=request,
                    request_id=request_id,
                    transport="sse",
                    agent_id=agent_id,
                    effective_company_ids=safe_company_ids(payload.company_ids, payload.company_id),
                    elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    status_label="error",
                    error_category="internal_error",
                    exception_type=type(exc).__name__,
                    **telemetry_fields,
                )
                error_body: dict[str, Any] = {"detail": safe_error_detail(str(exc))}
                partial_usage = getattr(exc, "_usage_details", None)
                if isinstance(partial_usage, dict):
                    error_body["usage"] = partial_usage
                await q.put(
                    f"event: error\ndata: {json.dumps(error_body, ensure_ascii=False)}\n\n"
                )
            finally:
                if not asyncio.current_task().cancelling():
                    await q.put(None)

        producer_task = asyncio.create_task(_producer())
        heartbeat_sec = float(getattr(settings, "SSE_HEARTBEAT_SECONDS", 15.0))

        try:
            while True:
                try:
                    frame = await asyncio.wait_for(q.get(), timeout=heartbeat_sec)
                    if frame is None:
                        break
                    yield frame
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            if not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except (asyncio.CancelledError, Exception):
                    pass

    return _event_generator()
