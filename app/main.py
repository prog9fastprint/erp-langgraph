"""
Main FastAPI application entry point for ERP AI Orchestrator.
"""
import asyncio
from contextlib import aclosing, asynccontextmanager
import hmac
import json
import logging
import os
import re
import sys
import time
from typing import Annotated, Any, Dict, Optional, Set, Tuple
import uuid

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.bootstrap import initialize_default_tool_catalog, register_default_agents
from app.core.config import _is_test_runtime, settings
from app.core.metrics import metrics
from app.core.rate_limit import build_rate_limit_key, chat_rate_limiter
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.registry import AgentRegistry
from app.framework.spec import AgentSpec
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm import get_default_model_name
from app.services.vector_service import vector_service

_LOG_LEVEL_NAME = (settings.LOG_LEVEL or "info").strip().upper()
logging.basicConfig(level=getattr(logging, _LOG_LEVEL_NAME, logging.INFO))
logger = logging.getLogger("api_main")

_BACKGROUND_TASKS: Set[asyncio.Task[Any]] = set()


def _on_background_task_done(task: asyncio.Task[Any]) -> None:
    """Detach finished lifespan background task and consume unexpected exceptions."""
    _BACKGROUND_TASKS.discard(task)
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logger.debug("Background lifespan task exited with error: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup agent registry/checkpointer initialization and graceful resource cleanup on shutdown."""
    app.state.agent_registry = register_default_agents(AgentRegistry())
    checkpointer = CheckpointerFactory(
        settings.CHECKPOINT_DB_URL, test_runtime=_is_test_runtime(),
        max_threads=settings.MAX_CHECKPOINT_THREADS,
    )
    await checkpointer.startup()
    app.state.agent_checkpointer = checkpointer
    try:
        loop = asyncio.get_running_loop()
        if loop.is_running():
            is_test_env = "unittest" in sys.modules or os.environ.get("FASTPRINT_TEST_ENV") == "true" or settings.APP_ENV == "test"
            if not is_test_env:
                try:
                    vector_service._get_genai_client()
                except Exception as emb_warm_err:
                    logger.debug("Startup Gemini embedding client pre-warm skipped: %s", emb_warm_err)

            if not is_test_env and settings.VECTOR_DB_URL:
                init_vec_task = loop.create_task(vector_service.initialize_table())
                _BACKGROUND_TASKS.add(init_vec_task)
                init_vec_task.add_done_callback(_on_background_task_done)

                if settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED:
                    init_task = loop.create_task(initialize_default_tool_catalog())
                    _BACKGROUND_TASKS.add(init_task)
                    init_task.add_done_callback(_on_background_task_done)
    except Exception as exc:
        logger.debug("Background pre-warm or catalog sync skipped during lifespan initialization: %s", exc)

    try:
        yield
    finally:
        await checkpointer.shutdown()
        for agent_id in app.state.agent_registry.list_agents():
            for connector in app.state.agent_registry.get(agent_id).connectors.values():
                try:
                    await connector.aclose()
                except Exception as exc:
                    logger.warning(
                        "Failed to close connector '%s' for agent '%s' during shutdown: %s",
                        getattr(connector, "name", "unknown"),
                        agent_id,
                        exc,
                    )
        pending_tasks = [task for task in list(_BACKGROUND_TASKS) if not task.done()]
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        _BACKGROUND_TASKS.clear()

        try:
            await vector_service.close_pool()
        except Exception as exc:
            logger.warning("Failed to close VectorService asyncpg pool during shutdown: %s", exc)


_is_prod_env = settings.APP_ENV.strip().lower() == "production"
app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="FastPrint ERP Dedicated AI Orchestrator Service",
    docs_url=None if _is_prod_env else "/docs",
    redoc_url=None if _is_prod_env else "/redoc",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_observability_headers(request: Request, call_next):
    """Attach X-Request-ID and X-Process-Time-Ms headers to every HTTP response."""
    raw_request_id = request.headers.get("X-Request-ID") or ""
    sanitized_request_id = re.sub(r"[^A-Za-z0-9._-]", "", raw_request_id)[:64]
    request_id = sanitized_request_id or uuid.uuid4().hex
    request.state.request_id = request_id

    started_at = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.get("/health", summary="Health check", tags=["System"])
async def health_check():
    """
    Health check endpoint returning system status.
    """
    revision = os.getenv("APP_GIT_SHA", "")
    return {
        "status": "healthy",
        "revision": revision if re.fullmatch(r"[0-9a-f]{40}", revision) else "unknown",
    }


@app.get("/health/ready", summary="Readiness check", tags=["System"])
async def readiness_check(request: Request):
    """
    Report boolean readiness status for LLM provider, ERP connection config, and Vector DB
    without exposing URLs, credentials, or internal environment details.
    """
    provider = (settings.V2_AGENT_PROVIDER or "openai").strip().lower()
    if provider == "openai":
        llm_configured = bool((settings.OPENAI_API_KEY or "").strip())
    elif provider == "gemini":
        llm_configured = bool(settings.get_gemini_api_keys())
    else:
        llm_configured = bool((settings.OPENROUTER_API_KEY or "").strip())

    erp_configured = bool((settings.ERP_BASE_URL or "").strip())
    vector_db_configured = bool((getattr(vector_service, "db_url", None) or settings.VECTOR_DB_URL or "").strip())
    is_ready = llm_configured and erp_configured
    registry = _get_app_agent_registry(request.app)
    agents_registered = registry.list_agents()

    payload = {
        "status": "ready" if is_ready else "degraded",
        "checks": {
            "llm_provider": provider,
            "llm_configured": llm_configured,
            "erp_configured": erp_configured,
            "rag_enabled": any(registry.get(agent_id).enable_rag for agent_id in agents_registered),
            "vector_db_configured": vector_db_configured,
            "agents_registered": list(agents_registered),
        },
    }
    return JSONResponse(
        content=payload,
        status_code=status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
    )


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    """Extract JWT token from an Authorization: Bearer <token> header."""
    if not authorization or not isinstance(authorization, str):
        return None
    match = re.match(r"^\s*Bearer\s+(.+?)\s*$", authorization, re.IGNORECASE)
    if not match:
        return None
    token = match.group(1).strip()
    return token or None


def _verify_service_key(x_internal_service_key: str | None) -> bool:
    expected_key = (settings.INTERNAL_SERVICE_KEY or "").strip()
    provided_key = (x_internal_service_key or "").strip()
    service_key_verified = bool(
        expected_key and provided_key and hmac.compare_digest(provided_key.encode(), expected_key.encode())
    )

    if settings.REQUIRE_SERVICE_KEY and not service_key_verified:
        if not expected_key:
            logger.error(
                "REQUIRE_SERVICE_KEY is enabled but INTERNAL_SERVICE_KEY is not configured; denying request."
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: invalid or missing X-Internal-Service-Key.",
        )
    return service_key_verified


@app.get("/metrics", include_in_schema=False)
async def metrics_endpoint(
    x_internal_service_key: Annotated[str | None, Header(alias="X-Internal-Service-Key")] = None,
) -> Response:
    _verify_service_key(x_internal_service_key)
    return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


def _resolve_and_validate_auth(
    payload: ChatRequest,
    authorization: Optional[str] = None,
    x_internal_service_key: Optional[str] = None,
) -> Tuple[Optional[str], bool]:
    """
    Resolve user JWT from body user_token or Authorization Bearer header,
    enforce dedicated INTERNAL_SERVICE_KEY trust (no ERP_API_TOKEN fallback),
    and reject missing user tokens in production/staging or when REQUIRE_USER_TOKEN is enabled.
    """
    service_key_verified = _verify_service_key(x_internal_service_key)

    body_token = (payload.user_token or payload.auth_token or "").strip() or None
    header_token = _extract_bearer_token(authorization)
    effective_token = body_token or header_token

    if settings.is_strict_user_token_required() and not effective_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required: valid user_token or Authorization Bearer header must be provided.",
        )

    return effective_token, service_key_verified


def _enforce_chat_rate_limit(
    request: Request,
    payload: ChatRequest,
    effective_token: Optional[str],
    service_key_verified: bool,
) -> None:
    """Enforce per-user/token/IP sliding-window rate limit on chat endpoints."""
    if not settings.RATE_LIMIT_ENABLED:
        return

    client_host = request.client.host if request.client else None
    forwarded_for = request.headers.get("X-Forwarded-For")
    bucket_key = build_rate_limit_key(
        user_id=payload.user_id,
        effective_token=effective_token,
        client_host=client_host,
        forwarded_for=forwarded_for,
        service_key_verified=service_key_verified,
        trust_proxy_headers=bool(settings.TRUST_PROXY_HEADERS),
    )
    allowed, retry_after = chat_rate_limiter.check(
        key=bucket_key,
        limit=settings.RATE_LIMIT_MAX_REQUESTS,
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


def _build_workflow_kwargs(
    payload: ChatRequest,
    effective_token: Optional[str],
    service_key_verified: bool = False,
) -> Dict[str, Any]:
    """Construct keyword arguments forwarded to arun_workflow and astream_workflow_steps."""
    kwargs: Dict[str, Any] = {
        "user_query": payload.query,
        "user_token": effective_token,
        "company_id": payload.company_id,
        "thread_id": payload.thread_id,
        "company_id_explicit": ("company_id" in payload.model_fields_set),
    }
    if payload.company_ids is not None:
        kwargs["company_ids"] = payload.company_ids
    kwargs["service_key_verified"] = service_key_verified
    if service_key_verified:
        if payload.authorized_company_ids is not None:
            kwargs["authorized_company_ids"] = payload.authorized_company_ids
        if payload.user_roles is not None:
            kwargs["user_roles"] = payload.user_roles
    else:
        if payload.authorized_company_ids is not None or payload.user_roles is not None:
            logger.warning("Stripping unverified company grants and roles without verified X-Internal-Service-Key.")
        kwargs.update(authorized_company_ids=[], user_roles=[])
    if payload.history is not None:
        kwargs["history"] = payload.history
    if payload.auth_token is not None:
        kwargs["auth_token"] = payload.auth_token
    if payload.user_id is not None:
        kwargs["user_id"] = payload.user_id
    if payload.attachments is not None:
        kwargs["attachments"] = [a.model_dump() for a in payload.attachments]
    if payload.thread_attachments is not None:
        kwargs["thread_attachments"] = [a.model_dump() for a in payload.thread_attachments]
    return kwargs


def _build_chat_response(final_state: Dict[str, Any], started_at: float) -> ChatResponse:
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
        needs_clarification=needs_clarification,
        query_mode=query_mode,
    )


def _get_app_agent_registry(application: FastAPI) -> AgentRegistry:
    registry = getattr(application.state, "agent_registry", None)
    if registry is None:
        registry = register_default_agents(AgentRegistry())
        application.state.agent_registry = registry
    return registry


def _enforce_agent_access_policy(spec: AgentSpec, context: dict, service_key_verified: bool) -> None:
    if spec.required_roles:
        roles = set(context.get("user_roles") or ())
        if not service_key_verified or roles.isdisjoint({"admin", *spec.required_roles}):
            raise HTTPException(status_code=403, detail="Forbidden: missing required role for this agent.")

    if spec.preflight_hooks or spec.allow_unscoped_access is True:
        return
    granted = set(_safe_company_ids(context.get("authorized_company_ids")))
    company_id = context.get("company_id")
    requested = list(context.get("company_ids") or ())
    if requested and (company_id is None or not context.get("company_id_explicit")):
        company_id = requested[0]
    if company_id is not None:
        requested.append(company_id)
    if (
        not service_key_verified or not requested
        or any(type(item) is not int or item <= 0 or item not in granted for item in requested)
    ):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: agent requires verified company scope or explicit preflight policy.",
        )
    context["company_id"] = company_id


async def _build_agent_kwargs(request: Request, payload: ChatRequest, workflow_kwargs: dict, service_key_verified: bool):
    registry = _get_app_agent_registry(request.app)
    checkpointer = getattr(request.app.state, "agent_checkpointer", None)
    if checkpointer is None:
        checkpointer = CheckpointerFactory(
            settings.CHECKPOINT_DB_URL, test_runtime=_is_test_runtime(),
            max_threads=settings.MAX_CHECKPOINT_THREADS,
        )
        request.app.state.agent_checkpointer = checkpointer
    agent_id = payload.agent_id if payload.agent_id is not None else settings.DEFAULT_AGENT_ID
    try:
        spec = registry.get(agent_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Agent tidak tersedia.") from None
    context = {key: value for key, value in workflow_kwargs.items()
               if key not in {"user_query", "thread_id", "history", "auth_token", "user_id"}}
    context["attachments_trusted"] = service_key_verified
    context["request_id"] = request.state.request_id
    if service_key_verified and workflow_kwargs.get("user_id"):
        context["user_id"] = workflow_kwargs["user_id"]
    _enforce_agent_access_policy(spec, context, service_key_verified)
    for hook in spec.preflight_hooks:
        result = await hook(payload.query, context.copy())
        if not result.allowed:
            raise HTTPException(status_code=result.status_code, detail=result.detail)
        context.update(result.context_updates)
    return {
        "spec": spec, "query": payload.query, "user_context": context,
        "history": workflow_kwargs.get("history"),
        "thread_id": payload.thread_id if context.get("user_token") or context.get("user_id") else None,
        "checkpointer": request.app.state.agent_checkpointer,
    }


def _safe_company_ids(*sources: Any) -> list[int]:
    """Return deduplicated positive integer company IDs from the first populated source."""
    for source in sources:
        if isinstance(source, (list, tuple)):
            ids = list(dict.fromkeys(v for v in source if type(v) is int and v > 0))
            if ids:
                return ids
        elif type(source) is int and source > 0:
            return [source]
    return []


def _classify_http_status(status_code: int) -> str:
    if status_code in (401, 403):
        return "permission_denied"
    if status_code == 429:
        return "rate_limited"
    if 400 <= status_code < 500:
        return "validation_error"
    if 500 <= status_code < 600:
        return "internal_error"
    return "http_error"


def _registered_agent_label(request: Request, agent_id: str) -> str:
    registry = getattr(request.app.state, "agent_registry", None)
    if registry is not None and agent_id in registry.list_agents():
        return agent_id
    return "unknown"


def _emit_request_log(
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
) -> None:
    """Emit a redacted JSON request log without tokens, service keys, or raw query/PDF content."""
    metrics.record_request(
        _registered_agent_label(request, agent_id), transport, status_label, status_code, elapsed_ms,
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
    log_fn = logger.warning if status_label == "error" else logger.info
    log_fn("%s", json.dumps(entry, ensure_ascii=False, sort_keys=True))


@app.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute conversational AI workflow for FastPrint ERP",
    tags=["Chat"],
)
async def chat_endpoint(
    request: Request,
    payload: ChatRequest,
    response: Response,
    authorization: Annotated[Optional[str], Header()] = None,
    x_internal_service_key: Annotated[Optional[str], Header(alias="X-Internal-Service-Key")] = None,
) -> ChatResponse:
    """
    Handle natural language ERP inquiries via LangGraph StateGraph pipeline.
    """
    started_at = time.perf_counter()
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    agent_id = payload.agent_id if payload.agent_id is not None else settings.DEFAULT_AGENT_ID
    try:
        effective_token, service_key_verified = _resolve_and_validate_auth(
            payload=payload,
            authorization=authorization,
            x_internal_service_key=x_internal_service_key,
        )
        _enforce_chat_rate_limit(
            request=request,
            payload=payload,
            effective_token=effective_token,
            service_key_verified=service_key_verified,
        )
        workflow_kwargs = _build_workflow_kwargs(
            payload,
            effective_token,
            service_key_verified=service_key_verified,
        )
        agent_kwargs = await _build_agent_kwargs(request, payload, workflow_kwargs, service_key_verified)
        final_state = await arun_agent(**agent_kwargs)
        response.headers["X-Orchestrator-LLM-Calls"] = str(final_state.get("llm_calls", 0))
        response.headers["X-Orchestrator-Input-Tokens"] = str(final_state.get("input_tokens", 0))
        response.headers["X-Orchestrator-Output-Tokens"] = str(final_state.get("output_tokens", 0))
        if (ttft_ms := final_state.get("ttft_ms")) is not None:
            response.headers["X-Orchestrator-TTFT-Ms"] = f"{ttft_ms:.2f}"
        chat_response = _build_chat_response(final_state, started_at)
        _emit_request_log(
            request=request,
            request_id=request_id,
            transport="chat",
            agent_id=agent_id,
            effective_company_ids=_safe_company_ids(
                final_state.get("company_ids"),
                final_state.get("company_id"),
                payload.company_ids,
                payload.company_id,
            ),
            elapsed_ms=chat_response.execution_time_ms or (time.perf_counter() - started_at) * 1000.0,
            status_code=status.HTTP_200_OK,
            status_label="error" if chat_response.verification_status == "ERROR" else "success",
            error_category=final_state.get("last_error_category"),
            tool_error_categories=final_state.get("error_categories"),
            llm_calls=final_state.get("llm_calls", 0),
            input_tokens=final_state.get("input_tokens", 0),
            output_tokens=final_state.get("output_tokens", 0),
            total_tokens=final_state.get("total_tokens", 0),
            llm_elapsed_ms=final_state.get("llm_elapsed_ms", 0.0),
            ttft_ms=final_state.get("ttft_ms"),
            payload_bytes=final_state.get("payload_bytes", 0),
            llm_payload_bytes=final_state.get("llm_payload_bytes", final_state.get("payload_bytes", 0)),
            compacted_tools_count=final_state.get("compacted_tools_count", 0),
        )
        return chat_response
    except HTTPException as exc:
        _emit_request_log(
            request=request,
            request_id=request_id,
            transport="chat",
            agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=exc.status_code,
            status_label="error",
            error_category=_classify_http_status(exc.status_code),
        )
        raise
    except Exception as exc:
        _emit_request_log(
            request=request,
            request_id=request_id,
            transport="chat",
            agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            status_label="error",
            error_category="internal_error",
            exception_type=type(exc).__name__,
        )
        detail = (
            "Chat workflow failed due to an internal server error."
            if settings.APP_ENV.strip().lower() == "production"
            else f"Chat workflow failed: {str(exc)}"
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail,
        )


@app.post(
    "/api/v1/chat/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream real-time LangGraph node progress, tool lifecycle, tokens, and final response via SSE",
    tags=["Chat"],
)
async def chat_stream_endpoint(
    request: Request,
    payload: ChatRequest,
    authorization: Annotated[Optional[str], Header()] = None,
    x_internal_service_key: Annotated[Optional[str], Header(alias="X-Internal-Service-Key")] = None,
) -> StreamingResponse:
    """
    Execute LangGraph StateGraph pipeline and stream real-time events via Server-Sent Events (SSE):
      - event: step (node progress updates)
      - event: tool_start (sanitized ERP tool name and input filters)
      - event: tool_end (tool duration, execution status, and record counts)
      - event: token (synthesizer text chunks for typing effect)
      - event: complete (final ChatResponse payload)
      - : ping (heartbeat comment every 15s to keep proxy connections alive)
      - event: error (pipeline failure diagnostics)
    """
    started_at = time.perf_counter()
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    agent_id = payload.agent_id if payload.agent_id is not None else settings.DEFAULT_AGENT_ID
    try:
        effective_token, service_key_verified = _resolve_and_validate_auth(
            payload=payload,
            authorization=authorization,
            x_internal_service_key=x_internal_service_key,
        )
        _enforce_chat_rate_limit(
            request=request,
            payload=payload,
            effective_token=effective_token,
            service_key_verified=service_key_verified,
        )
        workflow_kwargs = _build_workflow_kwargs(
            payload,
            effective_token,
            service_key_verified=service_key_verified,
        )
        agent_kwargs = await _build_agent_kwargs(request, payload, workflow_kwargs, service_key_verified)
    except HTTPException as exc:
        _emit_request_log(
            request=request,
            request_id=request_id,
            transport="sse",
            agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=exc.status_code,
            status_label="error",
            error_category=_classify_http_status(exc.status_code),
        )
        raise
    except Exception as exc:
        _emit_request_log(
            request=request,
            request_id=request_id,
            transport="sse",
            agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            status_label="error",
            error_category="internal_error",
            exception_type=type(exc).__name__,
        )
        raise

    async def _event_generator():
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=256)

        async def _producer():
            try:
                events = astream_agent_events(**agent_kwargs)
                async with aclosing(events):
                    async for event_type, payload_data in events:
                        if event_type in {"step", "tool_start", "tool_end", "token"}:
                            data = json.dumps(payload_data, ensure_ascii=False)
                        elif event_type == "complete":
                            chat_response = _build_chat_response(payload_data, started_at)
                            _emit_request_log(
                                request=request,
                                request_id=request_id,
                                transport="sse",
                                agent_id=agent_id,
                                effective_company_ids=_safe_company_ids(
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
                            )
                            data = chat_response.model_dump_json()
                        elif event_type == "error":
                            _emit_request_log(
                                request=request,
                                request_id=request_id,
                                transport="sse",
                                agent_id=agent_id,
                                effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
                                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                status_label="error",
                                error_category=payload_data.get("error_category") or "internal_error",
                            )
                            detail = (
                                "Chat workflow failed due to an internal server error."
                                if settings.APP_ENV.strip().lower() == "production"
                                else f"Chat workflow failed: {payload_data.get('detail', 'Unknown error')}"
                            )
                            data = json.dumps({"detail": detail}, ensure_ascii=False)
                        else:
                            continue
                        await q.put(f"event: {event_type}\ndata: {data}\n\n")
            except Exception as exc:
                _emit_request_log(
                    request=request,
                    request_id=request_id,
                    transport="sse",
                    agent_id=agent_id,
                    effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
                    elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    status_label="error",
                    error_category="internal_error",
                    exception_type=type(exc).__name__,
                )
                detail = (
                    "Chat workflow failed due to an internal server error."
                    if settings.APP_ENV.strip().lower() == "production"
                    else f"Chat workflow failed: {str(exc)}"
                )
                await q.put(f"event: error\ndata: {json.dumps({'detail': detail}, ensure_ascii=False)}\n\n")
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

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


__all__ = ["app", "ChatRequest", "ChatResponse"]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=(settings.APP_ENV.strip().lower() == "development"),
    )

