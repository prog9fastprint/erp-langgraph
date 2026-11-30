"""Three-node native tool-calling graph and event adapter."""

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from uuid import uuid4

import httpx
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import ValidationError

from app.framework.connectors.registry import AgentConnectorRegistry
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.state import CoreAgentState, create_core_initial_state
from app.framework.rag import KNOWLEDGE_TOOL, KnowledgeSearch
from app.framework.spec import AgentSpec
from app.framework.tool_registry import ScopedToolRetriever, to_tool_schema
from app.services.llm import get_bound_chat_model

logger = logging.getLogger(__name__)
_EMPTY_ANSWER = "Belum ada jawaban yang dapat ditampilkan. Coba tambahkan detail pada pertanyaan Anda."
_FOLLOWUPS = re.compile(r"```json:followups\b\s*(.*?)(?:```|\Z)", re.IGNORECASE | re.DOTALL)
_SECRET_KEYS = {
    "api_key", "access_token", "auth_token", "user_token", "refresh_token",
    "password", "authorization", "cookie", "headers", "token", "secret",
    "pdf_path", "file_path", "storage_path", "internal_path",
}
_PUBLIC_FILTERS = {"company_id", "company_ids", "date_from", "date_to", "as_of_date", "limit", "offset"}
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


class _InvalidConnectorResponseError(TypeError):
    """Raised when a connector returns a non-dictionary tool payload."""


def _sanitize_request_id(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "", value)[:64]
    return cleaned or None


def _positive_ints(values) -> list[int]:
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(value for value in values if type(value) is int and value > 0))


def _effective_company_ids(effective: dict, result: dict | None = None) -> list[int]:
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
        if isinstance(exc, _InvalidConnectorResponseError):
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


def _serialize_tool_payload(result: dict) -> tuple[dict, str, int]:
    payload = _scrub(result)
    if not payload or _records(payload) == 0:
        payload["hint"] = "No matching records. Review the scope, date range or filters."
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    return payload, serialized, len(serialized.encode("utf-8"))


def _emit_tool_log(
    *,
    request_id: str | None,
    agent_id: str,
    tool_name: str,
    effective_company_ids: list[int],
    elapsed_ms: float,
    payload_bytes: int,
    records_found: int | None,
    error_category: str | None,
    status: str,
) -> None:
    clean_req_id = _sanitize_request_id(request_id)
    entry = {
        "event": "tool_execution",
        "request_id": clean_req_id,
        "agent_id": str(agent_id),
        "tool_name": str(tool_name),
        "effective_company_ids": list(effective_company_ids),
        "elapsed_ms": round(float(elapsed_ms), 2),
        "payload_bytes": int(payload_bytes),
        "records_found": records_found,
        "error_category": error_category,
        "status": status,
    }
    log_fn = logger.warning if status == "error" else logger.info
    log_fn("%s", json.dumps(entry, ensure_ascii=False, sort_keys=True))
    if payload_bytes > _LARGE_TOOL_PAYLOAD_BYTES:
        logger.warning(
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


def _extract_token_usage(response: AIMessage) -> tuple[int, int, int] | None:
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


def _scrub(value):
    if isinstance(value, dict):
        return {str(key): _scrub(item) for key, item in value.items() if str(key).casefold() not in _SECRET_KEYS}
    if isinstance(value, (list, tuple)):
        return [_scrub(item) for item in value]
    return value


def _merge_metadata(current: dict, update: dict) -> dict:
    merged = {**current, **update}
    if current.get("verification_status") == "VALID" and update.get("verification_status") == "EMPTY":
        merged["verification_status"] = "VALID"
    for name in ("entity_links", "suggested_followups"):
        if name in current and name in update:
            merged[name] = [*current[name], *(item for item in update[name] if item not in current[name])]
    return merged


def _finalize(message: AIMessage, metadata: dict, spec: AgentSpec) -> dict:
    text = message.text
    match = _FOLLOWUPS.search(text)
    followups = []
    if match:
        try:
            parsed = json.loads(match[1])
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            for item in parsed[:4]:
                if isinstance(item, dict) and all(isinstance(item.get(key), str) and item[key].strip()
                                                  for key in ("label", "query")):
                    followups.append({"label": item["label"][:100], "query": item["query"][:500]})
    answer = _FOLLOWUPS.sub("", text).strip() or _EMPTY_ANSWER
    ui = dict(metadata)
    marker = "[[CLARIFICATION]]"
    if answer.startswith(marker):
        answer = answer.removeprefix(marker).strip() or _EMPTY_ANSWER
        ui.update(needs_clarification=True, query_mode="clarification", verification_status="CLARIFICATION")
    ui.update(
        final_answer=answer,
        llm_calls=ui.get("llm_calls", 0),
        input_tokens=ui.get("input_tokens", 0),
        output_tokens=ui.get("output_tokens", 0),
        total_tokens=ui.get("total_tokens", 0),
        llm_elapsed_ms=round(float(ui.get("llm_elapsed_ms", 0.0)), 2),
        payload_bytes=ui.get("payload_bytes", 0),
    )
    if followups and not ui.get("suggested_followups"):
        ui["suggested_followups"] = followups
    if spec.sanitize_followups and ui.get("suggested_followups"):
        ui["suggested_followups"] = spec.sanitize_followups(ui["suggested_followups"])
    return {"messages": [AIMessage(content=answer)], "ui_metadata": ui}


def _history_messages(history) -> list:
    messages = []
    for item in (history or [])[-20:]:
        role = item.get("role") if isinstance(item, dict) else item.role
        content = item.get("content") if isinstance(item, dict) else item.content
        if isinstance(content, str) and role in {"user", "assistant"}:
            messages.append((HumanMessage if role == "user" else AIMessage)(content=content))
    return messages


def _window(messages: list, size: int = 24) -> list:
    start = max(0, len(messages) - size)
    while start < len(messages) and not isinstance(messages[start], HumanMessage):
        start += 1
    if start == len(messages):
        for index in range(len(messages) - 1, -1, -1):
            if isinstance(messages[index], HumanMessage):
                return messages[index:]
    return messages[start:]


def _records(result: dict) -> int | None:
    for key in ("records_found", "total_count", "count"):
        if type(result.get(key)) is int and result[key] >= 0:
            return result[key]
    for key in ("results", "records", "items", "rows", "data"):
        if isinstance(result.get(key), list):
            return len(result[key])
    return None


def _build_graph(spec: AgentSpec, saver, query: str, context: dict):
    retriever = ScopedToolRetriever(spec)
    connectors = AgentConnectorRegistry(spec)
    knowledge = KnowledgeSearch(connectors, spec.rag_fallback_connector)
    raw_roles = context.get("user_roles")
    roles = tuple(raw_roles) if raw_roles is not None else None
    seen: dict[tuple[str, str], tuple[dict, str | None, str]] = {}
    model = None

    async def prepare_context(state: CoreAgentState) -> dict:
        session = deepcopy(state["session_context"])
        session.pop("prompt_context", None)
        session.pop("tool_context", None)
        metadata: dict = {}
        prompt_context = []
        pinned = []
        excluded = []
        messages = _window(state["messages"])
        previous_turn = []
        for message in reversed(messages[:-1]):
            previous_turn.append(message)
            if isinstance(message, HumanMessage):
                break
        previous_calls = [
            call for message in reversed(previous_turn) if isinstance(message, AIMessage)
            for call in message.tool_calls
        ]
        pinned.extend(call["name"] for call in previous_calls)
        hook_context = {
            **context, "prior_tool_calls": previous_calls,
            "prior_user_query": previous_turn[-1].text if previous_turn and isinstance(previous_turn[-1], HumanMessage) else "",
        }
        update = {}
        if len(messages) != len(state["messages"]):
            update["messages"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]
        for hook in spec.pre_run_hooks:
            result = await hook(query, deepcopy(hook_context), deepcopy(session))
            session.update(result.session_context)
            metadata = _merge_metadata(metadata, result.ui_metadata)
            pinned.extend(result.pinned_tools)
            excluded.extend(result.excluded_tools)
            if result.prompt_context:
                prompt_context.append(result.prompt_context)
            if result.short_circuit_answer:
                answer = _finalize(AIMessage(content=result.short_circuit_answer), metadata, spec)
                answer["messages"] = [*update.get("messages", []), *answer["messages"]]
                return {**answer, "session_context": session}
        session["prompt_context"] = "\n".join(prompt_context)
        return {
            **update, "session_context": session, "ui_metadata": metadata,
            "selected_tools": await retriever.select(query, roles, tuple(pinned), tuple(excluded)),
        }

    async def agent(state: CoreAgentState) -> dict:
        nonlocal model
        can_call = state["tool_iterations"] < spec.max_tool_iterations
        schemas = [to_tool_schema(retriever.tools[name]) for name in state["selected_tools"]] if can_call else []
        if model is None or not can_call:
            model = get_bound_chat_model(
                schemas, provider=spec.provider, model_name=spec.model_name,
                reasoning_effort=spec.reasoning_effort,
            )
        prompt = "\n\n".join(part for part in (
            spec.system_prompt, state["conversation_summary"], state["session_context"].get("prompt_context"),
        ) if part)
        llm_started = time.perf_counter()
        response = await model.ainvoke([SystemMessage(content=prompt), *_window(state["messages"])])
        llm_elapsed_ms = round((time.perf_counter() - llm_started) * 1000, 2)
        metadata = {
            **state["ui_metadata"],
            "llm_calls": state["ui_metadata"].get("llm_calls", 0) + 1,
            "llm_elapsed_ms": round(float(state["ui_metadata"].get("llm_elapsed_ms", 0.0)) + llm_elapsed_ms, 2),
        }
        usage = _extract_token_usage(response)
        if usage is not None:
            in_tok, out_tok, tot_tok = usage
            metadata["input_tokens"] = int(state["ui_metadata"].get("input_tokens", 0)) + in_tok
            metadata["output_tokens"] = int(state["ui_metadata"].get("output_tokens", 0)) + out_tok
            metadata["total_tokens"] = int(state["ui_metadata"].get("total_tokens", 0)) + tot_tok
        name = response.response_metadata.get("model_name") or response.response_metadata.get("model")
        if name:
            metadata["active_model"] = name
        if response.tool_calls and can_call:
            calls = [
                {"name": call["name"], "args": _scrub(call["args"]),
                 "id": call.get("id") or uuid4().hex, "type": "tool_call"}
                for call in response.tool_calls
            ]
            return {"messages": [AIMessage(content="", tool_calls=calls)], "ui_metadata": metadata}
        return _finalize(response, metadata, spec)

    async def execute_tools(state: CoreAgentState, config: RunnableConfig) -> dict:
        session = state["session_context"]
        request_context = {key: value for key, value in context.items()
                           if key not in {"history", "attachments", "thread_attachments"}}
        effective = {**session.get("tool_context", {}), **request_context, "query": query, **{
            key: session[key] for key in ("company_id", "company_ids") if key in session
        }}

        request_id = _sanitize_request_id(context.get("request_id"))
        base_companies = _effective_company_ids(effective)

        async def dispatch(tool, args):
            if tool.is_write and (
                spec.approval_hook is None or await spec.approval_hook(tool, deepcopy(args), deepcopy(effective)) is not True
            ):
                result = {"error": "Explicit human approval is required."}
                _, serialized, payload_bytes = _serialize_tool_payload(result)
                _emit_tool_log(
                    request_id=request_id, agent_id=spec.agent_id, tool_name=tool.name,
                    effective_company_ids=base_companies, elapsed_ms=0.0, payload_bytes=payload_bytes,
                    records_found=None, error_category="permission_denied", status="error",
                )
                return result, "permission_denied", serialized

            filters = {key: value for key, value in args.items() if key in _PUBLIC_FILTERS}
            await adispatch_custom_event("tool_start", {"tool": tool.name, "input": filters}, config=config)
            started = time.perf_counter()
            error_category = None
            is_rag = tool is KNOWLEDGE_TOOL
            try:
                result = await (
                    knowledge.execute(args, deepcopy(effective)) if is_rag
                    else connectors.execute_tool(tool, deepcopy(args), deepcopy(effective))
                )
                if not isinstance(result, dict):
                    raise _InvalidConnectorResponseError("Connector result must be a dictionary")
                error_category = classify_tool_error(result=result, is_rag=is_rag)
            except Exception as exc:
                error_category = classify_tool_error(exc, is_rag=is_rag)
                result = {"error": "The tool could not retrieve data. Check the filters or try again."}
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            count = _records(result)
            status = "error" if (error_category is not None or result.get("error")) else "success"
            if status == "error" and error_category is None:
                error_category = "connector_exception"
            _, serialized, payload_bytes = _serialize_tool_payload(result)
            _emit_tool_log(
                request_id=request_id, agent_id=spec.agent_id, tool_name=tool.name,
                effective_company_ids=_effective_company_ids(effective, result),
                elapsed_ms=elapsed_ms, payload_bytes=payload_bytes,
                records_found=count, error_category=error_category, status=status,
            )
            event_payload = {
                "tool": tool.name, "elapsed_ms": elapsed_ms,
                "records_found": count, "status": status,
            }
            if error_category is not None:
                event_payload["error_category"] = error_category
            await adispatch_custom_event("tool_end", event_payload, config=config)
            return result, error_category, serialized

        tasks = {}
        prepared = []
        for call in state["messages"][-1].tool_calls:
            tool = retriever.tools.get(call["name"])
            if tool is None or tool.name not in state["selected_tools"] or not retriever.eligible(tool, roles):
                err = {"error": "Tool unavailable or requires explicit approval."}
                _, serialized, payload_bytes = _serialize_tool_payload(err)
                _emit_tool_log(
                    request_id=request_id, agent_id=spec.agent_id, tool_name=call["name"],
                    effective_company_ids=base_companies, elapsed_ms=0.0, payload_bytes=payload_bytes,
                    records_found=None, error_category="permission_denied", status="error",
                )
                prepared.append((call, None, {}, None, (err, "permission_denied", serialized)))
                continue
            try:
                args = tool.schema.model_validate(call["args"]).model_dump(mode="json", exclude_none=True)
            except ValidationError as exc:
                fields = sorted({".".join(map(str, error["loc"])) for error in exc.errors()})
                err = {"error": "Invalid tool arguments.", "fields": fields}
                _, serialized, payload_bytes = _serialize_tool_payload(err)
                _emit_tool_log(
                    request_id=request_id, agent_id=spec.agent_id, tool_name=call["name"],
                    effective_company_ids=base_companies, elapsed_ms=0.0, payload_bytes=payload_bytes,
                    records_found=None, error_category="validation_error", status="error",
                )
                prepared.append((call, None, {}, None, (err, "validation_error", serialized)))
                continue
            key = (tool.name, json.dumps(args, sort_keys=True))
            prepared.append((call, tool, args, key, None))
            if key not in seen:
                tasks[key] = (tool, args)
        if tasks:
            results = await asyncio.gather(*(dispatch(tool, args) for tool, args in tasks.values()))
            seen.update(zip(tasks, results, strict=True))

        messages = []
        metadata = dict(state["ui_metadata"])
        presented = set()
        answers = []
        unresolved = False
        for call, tool, args, key, error in prepared:
            result, error_category, serialized = error if error is not None else seen[key]
            if error_category is not None:
                categories = list(metadata.get("error_categories") or [])
                if error_category not in categories:
                    categories.append(error_category)
                metadata["error_categories"] = categories
                metadata["last_error_category"] = error_category
            metadata["payload_bytes"] = int(metadata.get("payload_bytes", 0)) + len(serialized.encode("utf-8"))
            messages.append(ToolMessage(name=call["name"], tool_call_id=call["id"], content=serialized))
            if tool is None:
                unresolved = True
                continue
            if key in presented:
                continue
            presented.add(key)
            if tool.domain:
                metadata["detected_domain"] = tool.domain
            answer = None
            for hook in spec.post_tool_hooks:
                post = await hook(query, tool, deepcopy(args), deepcopy(result), deepcopy(effective), deepcopy(session))
                metadata = _merge_metadata(metadata, post.ui_metadata)
                answer = post.deterministic_answer or answer
            if answer:
                answers.append(answer)
            else:
                unresolved = True
        if answers and (not unresolved or metadata.get("needs_clarification")):
            finished = _finalize(AIMessage(content="\n\n".join(answers)), metadata, spec)
            messages.extend(finished["messages"])
            metadata = finished["ui_metadata"]
        return {"messages": messages, "ui_metadata": metadata, "tool_iterations": state["tool_iterations"] + 1}

    def after_context(state: CoreAgentState):
        return END if state["ui_metadata"].get("final_answer") else "agent"

    graph = StateGraph(CoreAgentState)
    graph.add_node("prepare_context", prepare_context)
    graph.add_node("agent", agent)
    graph.add_node("execute_tools", execute_tools)
    graph.add_edge(START, "prepare_context")
    graph.add_conditional_edges("prepare_context", after_context, [END, "agent"])
    graph.add_conditional_edges(
        "agent", lambda state: END if state["ui_metadata"].get("final_answer") else "execute_tools",
        [END, "execute_tools"],
    )
    graph.add_conditional_edges("execute_tools", after_context, [END, "agent"])
    return graph.compile(checkpointer=saver)


_default_checkpointer = CheckpointerFactory()


@asynccontextmanager
async def _execution(
    spec: AgentSpec, query: str, *, user_context: dict | None = None, session_context: dict | None = None,
    thread_id: str | None = None, history=None, checkpointer: CheckpointerFactory = _default_checkpointer,
):
    context = deepcopy(user_context or {})
    context["history"] = history or []
    thread = str(thread_id or "").strip()
    allowed = context.get("authorized_company_ids")
    identity = [spec.agent_id, context.get("user_id"), context.get("user_token"), thread,
                sorted(allowed) if allowed is not None else None, context.get("user_roles")]
    effective_thread = hashlib.sha256(json.dumps(identity).encode()).hexdigest() if thread else uuid4().hex
    config = {
        "configurable": {"thread_id": effective_thread},
        "recursion_limit": 2 * spec.max_tool_iterations + 5,
    }
    async with checkpointer.thread(effective_thread, ephemeral=not thread) as saver:
        graph = _build_graph(spec, saver, query, context)
        previous = (await graph.aget_state(config)).values if thread else {}
        messages = [] if previous.get("messages") else _history_messages(history)
        messages.append(HumanMessage(content=query))
        state = create_core_initial_state(
            spec.agent_id, messages,
            session_context={**previous.get("session_context", {}), **(session_context or {})},
            conversation_summary=previous.get("conversation_summary", ""),
        )
        yield graph, state, config


def _complete(state: CoreAgentState) -> dict:
    scope = {key: state["session_context"][key] for key in ("company_id", "company_ids")
             if key in state["session_context"]}
    return {**scope, **state["ui_metadata"]}


async def arun_agent(spec: AgentSpec, query: str, **kwargs) -> dict:
    """Run the agent and return the response with plugin UI metadata."""
    async with _execution(spec, query, **kwargs) as (graph, state, config):
        return _complete(await graph.ainvoke(state, config))


async def astream_agent_events(spec: AgentSpec, query: str, **kwargs) -> AsyncIterator[tuple[str, dict]]:
    """Stream progress live and publish only finalized answer text as token events."""
    async with _execution(spec, query, **kwargs) as (graph, state, config):
        async with aclosing(graph.astream_events(state, config, version="v2")) as events:
            started = {}
            async for event in events:
                kind, name, data = event["event"], event["name"], event["data"]
                if kind == "on_custom_event" and name in {"tool_start", "tool_end"}:
                    yield name, data
                elif name in {"prepare_context", "agent", "execute_tools"} and event["metadata"].get("langgraph_node") == name:
                    if kind == "on_chain_start":
                        started[event["run_id"]] = time.perf_counter()
                    elif kind == "on_chain_end":
                        began = started.pop(event["run_id"], time.perf_counter())
                        metadata = data["output"].get("ui_metadata", {})
                        yield "step", {
                            "node": name, "status": "completed",
                            "elapsed_ms": round((time.perf_counter() - began) * 1000, 2),
                            "model": metadata.get("active_model"),
                        }
                elif kind == "on_chain_end" and not event["parent_ids"]:
                    final = _complete(data["output"])
                    answer = final["final_answer"]
                    # Only the committed answer can be streamed: partial model output may contain tool calls.
                    for offset in range(0, len(answer), 64):
                        yield "token", {"content": answer[offset:offset + 64]}
                    yield "complete", final
