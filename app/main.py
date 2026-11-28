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

from app.agents import register_default_agents
from app.agents.fastprint_erp.django_client import aclose_shared_django_client
from app.agents.fastprint_erp.hooks import resolve_requested_scope
from app.core.config import _is_test_runtime, settings
from app.core.rate_limit import build_rate_limit_key, chat_rate_limiter
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.registry import AgentRegistry
from app.graph.workflow import (
    arun_workflow,
    astream_workflow_events,
    astream_workflow_steps,
    shutdown_workflow_executor,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm import (
    afetch_free_models_catalog,
    get_chat_model,
    get_default_model_name,
    get_router_chat_model,
)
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
    """Manage startup pre-warm tasks and graceful resource cleanup on shutdown."""
    use_v2 = settings.ORCHESTRATOR_ENGINE == "v2"
    checkpointer = None
    if use_v2:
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
            has_openrouter_cfg = bool((settings.OPENROUTER_API_KEY or "").strip()) or (
                settings.MODEL_PROVIDER.strip().lower() == "openrouter"
            )
            if has_openrouter_cfg and not use_v2:
                prewarm_task = loop.create_task(afetch_free_models_catalog())
                _BACKGROUND_TASKS.add(prewarm_task)
                prewarm_task.add_done_callback(_on_background_task_done)

            is_test_env = "unittest" in sys.modules or os.environ.get("FASTPRINT_TEST_ENV") == "true" or settings.APP_ENV == "test"
            if not is_test_env:
                try:
                    if not use_v2:
                        get_chat_model()
                        get_router_chat_model()
                except Exception as llm_warm_err:
                    logger.debug("Startup LLM client pre-warm skipped: %s", llm_warm_err)

                try:
                    vector_service._get_genai_client()
                except Exception as emb_warm_err:
                    logger.debug("Startup Gemini embedding client pre-warm skipped: %s", emb_warm_err)

            if not is_test_env and settings.VECTOR_DB_URL:
                init_vec_task = loop.create_task(vector_service.initialize_table())
                _BACKGROUND_TASKS.add(init_vec_task)
                init_vec_task.add_done_callback(_on_background_task_done)

                if settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED:
                    from app.services.tool_registry_service import get_tool_registry_service
                    registry = get_tool_registry_service()
                    init_task = loop.create_task(registry.initialize_catalog(force_update=False))
                    _BACKGROUND_TASKS.add(init_task)
                    init_task.add_done_callback(_on_background_task_done)
    except Exception as exc:
        logger.debug("Background pre-warm or catalog sync skipped during lifespan initialization: %s", exc)

    try:
        yield
    finally:
        if checkpointer is not None:
            await checkpointer.shutdown()
            for agent_id in app.state.agent_registry.list_agents():
                for connector in app.state.agent_registry.get(agent_id).connectors.values():
                    await connector.aclose()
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

        try:
            await aclose_shared_django_client()
        except Exception as exc:
            logger.warning("Failed to close shared Django httpx client during shutdown: %s", exc)

        try:
            shutdown_workflow_executor(wait=False)
        except Exception as exc:
            logger.warning("Failed to shutdown workflow executor during shutdown: %s", exc)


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
    return {"status": "healthy"}


@app.get("/health/ready", summary="Readiness check", tags=["System"])
async def readiness_check():
    """
    Report boolean readiness status for LLM provider, ERP connection config, and Vector DB
    without exposing URLs, credentials, or internal environment details.
    """
    provider = (
        (settings.V2_AGENT_PROVIDER if settings.ORCHESTRATOR_ENGINE == "v2" else settings.MODEL_PROVIDER)
        or "openai"
    ).strip().lower()
    if provider == "openai":
        llm_configured = bool((settings.OPENAI_API_KEY or "").strip())
    elif provider == "gemini":
        llm_configured = bool(settings.get_gemini_api_keys())
    else:
        llm_configured = bool((settings.OPENROUTER_API_KEY or "").strip())

    erp_configured = bool((settings.ERP_BASE_URL or "").strip())
    vector_db_configured = bool((getattr(vector_service, "db_url", None) or settings.VECTOR_DB_URL or "").strip())
    is_ready = llm_configured and erp_configured

    payload = {
        "status": "ready" if is_ready else "degraded",
        "checks": {
            "llm_provider": provider,
            "llm_configured": llm_configured,
            "erp_configured": erp_configured,
            "rag_enabled": bool(settings.ENABLE_RAG),
            "vector_db_configured": vector_db_configured,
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
    expected_key = (settings.INTERNAL_SERVICE_KEY or "").strip()
    provided_key = (x_internal_service_key or "").strip()
    service_key_verified = bool(
        expected_key and provided_key and hmac.compare_digest(provided_key, expected_key)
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
    if payload.authorized_company_ids is not None:
        if service_key_verified:
            kwargs["authorized_company_ids"] = payload.authorized_company_ids
        else:
            logger.warning(
                "Stripping unverified client-supplied authorized_company_ids without verified X-Internal-Service-Key."
            )
            kwargs["authorized_company_ids"] = []
    if payload.history is not None:
        kwargs["history"] = payload.history
    if payload.auth_token is not None:
        kwargs["auth_token"] = payload.auth_token
    if payload.user_id is not None:
        kwargs["user_id"] = payload.user_id
    if payload.user_roles is not None:
        if service_key_verified:
            kwargs["user_roles"] = payload.user_roles
        else:
            logger.warning("Stripping unverified client-supplied user_roles without verified X-Internal-Service-Key.")
            kwargs["user_roles"] = []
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


def _build_agent_kwargs(request: Request, payload: ChatRequest, workflow_kwargs: dict, service_key_verified: bool):
    registry = getattr(request.app.state, "agent_registry", None)
    if registry is None:
        registry = register_default_agents(AgentRegistry())
        request.app.state.agent_registry = registry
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
    if service_key_verified and workflow_kwargs.get("user_id"):
        context["user_id"] = workflow_kwargs["user_id"]
    if spec.agent_id == "fastprint_erp":
        requested, _ = resolve_requested_scope(payload.query, context, {})
        grants = context.get("authorized_company_ids")
        if not requested or (grants is not None and not set(requested).intersection(grants)):
            raise HTTPException(status_code=403, detail="Anda tidak memiliki akses ke cabang yang diminta.")
    return {
        "spec": spec, "query": payload.query, "user_context": context,
        "history": workflow_kwargs.get("history"),
        "thread_id": payload.thread_id if context.get("user_token") or context.get("user_id") else None,
        "checkpointer": request.app.state.agent_checkpointer,
    }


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
        started_at = time.perf_counter()
        workflow_kwargs = _build_workflow_kwargs(
            payload,
            effective_token,
            service_key_verified=service_key_verified,
        )
        if settings.ORCHESTRATOR_ENGINE == "v2":
            final_state = await arun_agent(**_build_agent_kwargs(request, payload, workflow_kwargs, service_key_verified))
            response.headers["X-Orchestrator-LLM-Calls"] = str(final_state.get("llm_calls", 0))
        else:
            final_state = await arun_workflow(**workflow_kwargs)
        return _build_chat_response(final_state, started_at)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error processing chat endpoint request: %s", exc)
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
    agent_kwargs = (
        _build_agent_kwargs(request, payload, workflow_kwargs, service_key_verified)
        if settings.ORCHESTRATOR_ENGINE == "v2" else None
    )
    started_at = time.perf_counter()

    is_test_env = (
        "unittest" in sys.modules
        or os.environ.get("FASTPRINT_TEST_ENV") == "true"
        or settings.APP_ENV.strip().lower() == "test"
    )
    token_delay_sec = 0.0 if is_test_env else 0.01

    async def _event_generator():
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=256)

        async def _producer():
            try:
                events = (
                    astream_agent_events(**agent_kwargs) if agent_kwargs is not None else astream_workflow_events(
                        **workflow_kwargs, token_delay_sec=token_delay_sec, steps_generator=astream_workflow_steps,
                    )
                )
                async with aclosing(events):
                    async for event_type, payload_data in events:
                        if event_type in {"step", "tool_start", "tool_end", "token"}:
                            data = json.dumps(payload_data, ensure_ascii=False)
                        elif event_type == "complete":
                            data = _build_chat_response(payload_data, started_at).model_dump_json()
                        elif event_type == "error":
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
                logger.exception("Unhandled error during chat SSE stream producer: %s", exc)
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

