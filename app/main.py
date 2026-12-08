"""
Main FastAPI application entry point for ERP AI Orchestrator.
"""
import asyncio
from contextlib import asynccontextmanager
import logging
import os
import re
import sys
import time
from typing import Annotated, Any, Optional, Set
import uuid

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.bootstrap import initialize_default_tool_catalog, register_default_agents
from app.core.config import _is_test_runtime, settings
from app.core.metrics import metrics
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.registry import AgentRegistry
from app.gateway.security import (
    build_workflow_kwargs as _build_workflow_kwargs,
    enforce_agent_access_policy as _enforce_agent_access_policy,
    enforce_chat_rate_limit as _enforce_chat_rate_limit,
    resolve_and_validate_auth as _resolve_and_validate_auth,
    safe_company_ids as _safe_company_ids,
    verify_service_key as _verify_service_key,
)
from app.gateway.streaming import build_sse_event_generator
from app.gateway.telemetry import (
    build_chat_response as _build_chat_response,
    build_error_response_payload as _build_error_response_payload,
    classify_http_status as _classify_http_status,
    emit_request_log as _emit_gateway_request_log,
    request_context_telemetry_fields as _request_context_telemetry_fields,
)
from app.schemas.chat import ChatRequest, ChatResponse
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

                if settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED and not settings.TOOL_CATALOG_DISCOVERY_ENABLED:
                    init_task = loop.create_task(initialize_default_tool_catalog())
                    _BACKGROUND_TASKS.add(init_task)
                    init_task.add_done_callback(_on_background_task_done)

            if not is_test_env and settings.TOOL_CATALOG_DISCOVERY_ENABLED:
                for agent_id in app.state.agent_registry.list_agents():
                    provider = app.state.agent_registry.get(agent_id).tool_provider
                    if provider is None:
                        continue

                    async def _sync_and_poll(cat_provider=provider) -> None:
                        await cat_provider.sync_once()
                        await cat_provider.run_periodic_sync()

                    sync_task = loop.create_task(_sync_and_poll())
                    _BACKGROUND_TASKS.add(sync_task)
                    sync_task.add_done_callback(_on_background_task_done)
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
    """Health check endpoint returning liveness status and deployed revision."""
    revision = os.getenv("APP_GIT_SHA", "")
    return {
        "status": "healthy",
        "revision": revision if re.fullmatch(r"[0-9a-f]{40}", revision) else "unknown",
    }


@app.get("/health/ready", summary="Readiness check", tags=["System"])
async def readiness_check(request: Request):
    """Report boolean readiness status for LLM provider, ERP connection config, and Vector DB."""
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
    catalog_status = _collect_catalog_status(registry, agents_registered)

    payload = {
        "status": "ready" if is_ready else "degraded",
        "checks": {
            "llm_provider": provider,
            "llm_configured": llm_configured,
            "erp_configured": erp_configured,
            "rag_enabled": any(registry.get(agent_id).enable_rag for agent_id in agents_registered),
            "vector_db_configured": vector_db_configured,
            "agents_registered": list(agents_registered),
            **catalog_status,
        },
    }
    return JSONResponse(
        content=payload,
        status_code=status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
    )


@app.post("/api/v1/internal/catalog/refresh", include_in_schema=False)
async def refresh_tool_catalog_endpoint(
    request: Request,
    x_internal_service_key: Annotated[str | None, Header(alias="X-Internal-Service-Key")] = None,
):
    """Trigger immediate manifest refresh for agents configured with a DynamicToolCatalogProvider."""
    _verify_service_key(x_internal_service_key)
    registry = _get_app_agent_registry(request.app)
    results = {}
    for agent_id in registry.list_agents():
        provider = registry.get(agent_id).tool_provider
        if provider is not None:
            results[agent_id] = await provider.sync_once()
    if not results:
        return {"status": "disabled", "detail": "No dynamic tool catalog provider configured."}
    if len(results) == 1:
        agent_id, summary = next(iter(results.items()))
        return {"agent_id": agent_id, **summary}
    return {"status": "ok", "agents": results}


@app.get("/metrics", include_in_schema=False)
async def metrics_endpoint(
    x_internal_service_key: Annotated[str | None, Header(alias="X-Internal-Service-Key")] = None,
) -> Response:
    _verify_service_key(x_internal_service_key)
    return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")


def _collect_catalog_status(registry: AgentRegistry, agent_ids: tuple[str, ...]) -> dict[str, Any]:
    for agent_id in agent_ids:
        provider = registry.get(agent_id).tool_provider
        if provider is not None:
            info = provider.status()
            return {
                "catalog_sync_state": info["sync_state"],
                "catalog_hash": info["catalog_hash"],
                "catalog_tools_count": info["tools_count"],
                "catalog_quarantined_count": len(info.get("quarantined_tools") or {}),
            }
    return {
        "catalog_sync_state": "disabled",
        "catalog_hash": None,
        "catalog_tools_count": None,
        "catalog_quarantined_count": 0,
    }


def _get_app_agent_registry(application: FastAPI) -> AgentRegistry:
    registry = getattr(application.state, "agent_registry", None)
    if registry is None:
        registry = register_default_agents(AgentRegistry())
        application.state.agent_registry = registry
    return registry


def _emit_request_log(**kwargs: Any) -> None:
    _emit_gateway_request_log(**kwargs, metrics_registry=metrics)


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


def _safe_error_detail(exc: Any) -> str:
    if settings.APP_ENV.strip().lower() == "production":
        return "Chat workflow failed due to an internal server error."
    return f"Chat workflow failed: {exc}"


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
    """Handle natural language ERP inquiries via LangGraph StateGraph pipeline."""
    started_at = time.perf_counter()
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    agent_id = payload.agent_id if payload.agent_id is not None else settings.DEFAULT_AGENT_ID
    service_key_verified: Optional[bool] = None
    try:
        effective_token, service_key_verified = _resolve_and_validate_auth(
            payload=payload, authorization=authorization, x_internal_service_key=x_internal_service_key,
        )
        _enforce_chat_rate_limit(
            request=request, payload=payload,
            effective_token=effective_token, service_key_verified=service_key_verified,
        )
        workflow_kwargs = _build_workflow_kwargs(payload, effective_token, service_key_verified=service_key_verified)
        agent_kwargs = await _build_agent_kwargs(request, payload, workflow_kwargs, service_key_verified)
        final_state = await arun_agent(**agent_kwargs)
        response.headers["X-Orchestrator-LLM-Calls"] = str(final_state.get("llm_calls", 0))
        response.headers["X-Orchestrator-Input-Tokens"] = str(final_state.get("input_tokens", 0))
        response.headers["X-Orchestrator-Output-Tokens"] = str(final_state.get("output_tokens", 0))
        if (ttft_ms := final_state.get("ttft_ms")) is not None:
            response.headers["X-Orchestrator-TTFT-Ms"] = f"{ttft_ms:.2f}"
        chat_response = _build_chat_response(final_state, started_at)
        _emit_request_log(
            request=request, request_id=request_id, transport="chat", agent_id=agent_id,
            effective_company_ids=_safe_company_ids(
                final_state.get("company_ids"), final_state.get("company_id"),
                payload.company_ids, payload.company_id,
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
            **_request_context_telemetry_fields(payload, service_key_verified=service_key_verified),
        )
        return chat_response
    except HTTPException as exc:
        _emit_request_log(
            request=request, request_id=request_id, transport="chat", agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=exc.status_code, status_label="error",
            error_category=_classify_http_status(exc.status_code),
            **_request_context_telemetry_fields(payload, service_key_verified=service_key_verified),
        )
        raise
    except Exception as exc:
        _emit_request_log(
            request=request, request_id=request_id, transport="chat", agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, status_label="error",
            error_category="internal_error", exception_type=type(exc).__name__,
            **_request_context_telemetry_fields(payload, service_key_verified=service_key_verified),
        )
        partial_usage = getattr(exc, "_usage_details", None)
        if isinstance(partial_usage, dict):
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=_build_error_response_payload(_safe_error_detail(str(exc)), partial_usage),
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=_safe_error_detail(str(exc)),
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
    """Execute LangGraph StateGraph pipeline and stream real-time events via Server-Sent Events (SSE)."""
    started_at = time.perf_counter()
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    agent_id = payload.agent_id if payload.agent_id is not None else settings.DEFAULT_AGENT_ID
    service_key_verified: Optional[bool] = None
    try:
        effective_token, service_key_verified = _resolve_and_validate_auth(
            payload=payload, authorization=authorization, x_internal_service_key=x_internal_service_key,
        )
        _enforce_chat_rate_limit(
            request=request, payload=payload,
            effective_token=effective_token, service_key_verified=service_key_verified,
        )
        workflow_kwargs = _build_workflow_kwargs(payload, effective_token, service_key_verified=service_key_verified)
        agent_kwargs = await _build_agent_kwargs(request, payload, workflow_kwargs, service_key_verified)
    except HTTPException as exc:
        _emit_request_log(
            request=request, request_id=request_id, transport="sse", agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=exc.status_code, status_label="error",
            error_category=_classify_http_status(exc.status_code),
            **_request_context_telemetry_fields(payload, service_key_verified=service_key_verified),
        )
        raise
    except Exception as exc:
        _emit_request_log(
            request=request, request_id=request_id, transport="sse", agent_id=agent_id,
            effective_company_ids=_safe_company_ids(payload.company_ids, payload.company_id),
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, status_label="error",
            error_category="internal_error", exception_type=type(exc).__name__,
            **_request_context_telemetry_fields(payload, service_key_verified=service_key_verified),
        )
        raise

    return StreamingResponse(
        build_sse_event_generator(
            request=request,
            payload=payload,
            agent_id=agent_id,
            request_id=request_id,
            started_at=started_at,
            agent_kwargs=agent_kwargs,
            stream_events=astream_agent_events,
            build_response=_build_chat_response,
            emit_log=_emit_request_log,
            safe_error_detail=_safe_error_detail,
            service_key_verified=service_key_verified,
        ),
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
