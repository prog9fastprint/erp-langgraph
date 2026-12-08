"""Three-node native tool-calling graph and event adapter."""

import asyncio
import hashlib
import json
import inspect
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from typing import Any
from uuid import uuid4

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.messages import (
    AIMessage, AIMessageChunk, HumanMessage, RemoveMessage, SystemMessage, ToolMessage,
    message_chunk_to_message,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import ValidationError

from app.core.config import settings
from app.framework.connectors.registry import AgentConnectorRegistry
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.sources import render_sources, select_sources, source_prompt
from app.framework.graph.streaming import _CLARIFICATION, _FOLLOWUPS, _SOURCES, _SafeTokenStreamBuffer
from app.framework.graph.state import CoreAgentState, create_core_initial_state
from app.framework.json_schema_validator import JsonSchemaValidationError
from app.framework.graph.telemetry import (
    ERROR_CATEGORIES as ERROR_CATEGORIES,
    InvalidConnectorResponseError,
    classify_tool_error as classify_tool_error,
    count_records,
    effective_company_ids,
    emit_tool_log,
    extract_detailed_token_usage,
    extract_token_usage as extract_token_usage,
    sanitize_request_id,
    scrub_secrets,
    serialize_tool_payload,
)
from app.framework.rag import KNOWLEDGE_TOOL, KnowledgeSearch
from app.framework.spec import AgentSpec, FollowupContext, ToolRunEvidence
from app.framework.tool_registry import ScopedToolRetriever, to_tool_schema
from app.services.llm import get_bound_chat_model

logger = logging.getLogger(__name__)
_EMPTY_ANSWER = "Belum ada jawaban yang dapat ditampilkan. Coba tambahkan detail pada pertanyaan Anda."
_PUBLIC_FILTERS = {"company_id", "company_ids", "date_from", "date_to", "as_of_date", "limit", "offset"}


def _merge_metadata(current: dict, update: dict) -> dict:
    merged = {**current, **update}
    if current.get("verification_status") == "VALID" and update.get("verification_status") == "EMPTY":
        merged["verification_status"] = "VALID"
    for name in ("entity_links", "suggested_followups"):
        if name in current and name in update:
            merged[name] = [*current[name], *(item for item in update[name] if item not in current[name])]
    return merged


def _accepts_followup_context(sanitizer) -> bool:
    if getattr(sanitizer, "accepts_followup_context", False):
        return True
    try:
        params = inspect.signature(sanitizer).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = [
        param for param in params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def _invoke_followup_sanitizer(sanitizer, items: list, context: FollowupContext | None, agent_id: str) -> list:
    try:
        result = sanitizer(items, context) if _accepts_followup_context(sanitizer) else sanitizer(items)
        return list(result) if isinstance(result, list) else []
    except Exception:
        logger.warning("Follow-up sanitization failed for agent %s", agent_id, exc_info=True)
        return []


def _finalize(
    message: AIMessage,
    metadata: dict,
    spec: AgentSpec,
    followup_context: FollowupContext | None = None,
    source_candidates: list[tuple[dict, str]] | None = None,
) -> dict:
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
    answer = _SOURCES.sub("", _FOLLOWUPS.sub("", text)).strip() or _EMPTY_ANSWER
    ui = dict(metadata)
    if answer.startswith(_CLARIFICATION):
        answer = answer.removeprefix(_CLARIFICATION).strip() or _EMPTY_ANSWER
        ui.update(needs_clarification=True, query_mode="clarification", verification_status="CLARIFICATION")
    sources = ui.get("sources", []) if source_candidates is None else select_sources(text, source_candidates)
    unique_sources = {}
    for source in sources if answer != _EMPTY_ANSWER else []:
        identity = json.dumps({key: value for key, value in source.items() if key != "from_previous_answer"}, sort_keys=True)
        if identity not in unique_sources or not source.get("from_previous_answer"):
            unique_sources[identity] = source
    sources = list(unique_sources.values())
    if spec.collect_sources:
        ui["sources"] = sources
    ui.update(
        final_answer=answer + render_sources(sources),
        llm_calls=ui.get("llm_calls", 0),
        input_tokens=ui.get("input_tokens", 0),
        output_tokens=ui.get("output_tokens", 0),
        total_tokens=ui.get("total_tokens", 0),
        llm_elapsed_ms=round(float(ui.get("llm_elapsed_ms", 0.0)), 2),
        payload_bytes=ui.get("payload_bytes", 0),
        llm_payload_bytes=ui.get("llm_payload_bytes", 0),
        compacted_tools_count=ui.get("compacted_tools_count", 0),
    )
    if followups and not ui.get("suggested_followups"):
        ui["suggested_followups"] = followups
    if spec.sanitize_followups and ui.get("suggested_followups"):
        ui["suggested_followups"] = _invoke_followup_sanitizer(
            spec.sanitize_followups, ui["suggested_followups"], followup_context, spec.agent_id,
        )
    return {"messages": [AIMessage(
        content=answer, additional_kwargs={"answer_sources": sources} if sources else {},
    )], "ui_metadata": ui}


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


class _GraphRequestRunner:
    def __init__(self, spec: AgentSpec, query: str, context: dict, *, stream_tokens: bool):
        self.spec = spec
        self.query = query
        self.context = context
        self.stream_tokens = stream_tokens
        self.catalog_version, resolved_tools = spec.resolve_tools_snapshot()
        self.retriever = ScopedToolRetriever(spec, tools=resolved_tools)
        self.connectors = AgentConnectorRegistry(spec)
        self.knowledge = KnowledgeSearch(self.connectors, spec.rag_fallback_connector)
        raw_roles = context.get("user_roles")
        self.roles = tuple(raw_roles) if raw_roles is not None else None
        self.seen: dict[tuple[str, str], tuple[dict, str | None, tuple[str, int, int, bool]]] = {}
        self.model = None
        self.previous_sources: list[tuple[dict, str]] = []
        self.tool_sources: dict[str, list[dict]] = {}
        self.usage_steps: list[dict[str, Any]] = []
        self.usage_totals: dict[str, Any] = {
            "primary_provider": "",
            "primary_model": "",
            "fallback_used": False,
            "llm_calls": 0,
            "tool_calls_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "llm_elapsed_ms": 0.0,
            "ttft_ms": None,
            "payload_bytes": 0,
            "llm_payload_bytes": 0,
            "compacted_tools_count": 0,
        }

    def build_usage_details(self, metadata: dict | None = None) -> dict[str, Any]:
        meta = metadata or {}
        totals = dict(self.usage_totals)
        for key in (
            "llm_calls", "input_tokens", "output_tokens", "cached_input_tokens",
            "reasoning_tokens", "total_tokens", "payload_bytes",
            "llm_payload_bytes", "compacted_tools_count",
        ):
            if key in meta and isinstance(meta[key], int):
                totals[key] = meta[key]
        if "llm_elapsed_ms" in meta and isinstance(meta["llm_elapsed_ms"], (int, float)):
            totals["llm_elapsed_ms"] = round(float(meta["llm_elapsed_ms"]), 2)
        if meta.get("ttft_ms") is not None:
            totals["ttft_ms"] = round(float(meta["ttft_ms"]), 2)
        elif totals["ttft_ms"] is not None:
            totals["ttft_ms"] = round(float(totals["ttft_ms"]), 2)
        if not totals["primary_provider"]:
            totals["primary_provider"] = str(meta.get("active_provider") or self.spec.provider or settings.V2_AGENT_PROVIDER or "").strip().lower()
        if not totals["primary_model"]:
            totals["primary_model"] = str(meta.get("active_model") or self.spec.model_name or "").strip()
        return {**totals, "steps": [dict(step) for step in self.usage_steps]}

    def _followup_context(self, metadata: dict, session: dict) -> FollowupContext:
        eligible = frozenset(
            name for name, tool in self.retriever.tools.items() if self.retriever.eligible(tool, self.roles)
        )
        raw_authorized = self.context.get("authorized_company_ids")
        authorized = (
            tuple(cid for cid in raw_authorized if type(cid) is int and cid > 0)
            if isinstance(raw_authorized, (list, tuple, set, frozenset))
            else None
        )
        raw_active = metadata.get("company_ids") or session.get("company_ids")
        if isinstance(raw_active, (list, tuple, set, frozenset)):
            active = tuple(cid for cid in raw_active if type(cid) is int and cid > 0)
        else:
            cid = metadata.get("company_id") if type(metadata.get("company_id")) is int else session.get("company_id")
            active = (cid,) if type(cid) is int and cid > 0 else ()
        runs = []
        for (tool_name, args_json), (result, _err, _payload) in self.seen.items():
            try:
                parsed_args = json.loads(args_json)
            except ValueError:
                parsed_args = {}
            runs.append(ToolRunEvidence(tool_name=tool_name, args=parsed_args, result=result))
        return FollowupContext(
            query=self.query,
            eligible_tools=eligible,
            user_roles=self.roles,
            authorized_company_ids=authorized,
            active_company_ids=active,
            entity_links=tuple(metadata.get("entity_links") or ()),
            tool_runs=tuple(runs),
        )

    async def prepare_context(self, state: CoreAgentState) -> dict:
        spec, query, context = self.spec, self.query, self.context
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
        if spec.collect_sources:
            previous_answer = next((message for message in previous_turn
                                    if isinstance(message, AIMessage) and not message.tool_calls), None)
            grants = context.get("authorized_company_ids") or ()
            if previous_answer is not None:
                for source in previous_answer.additional_kwargs.get("answer_sources", []):
                    tool = self.retriever.tools.get(source["tool_name"])
                    if tool and self.retriever.eligible(tool, self.roles) and set(source["company_ids"]).issubset(grants):
                        self.previous_sources.append(
                            ({**source, "from_previous_answer": True}, "Jawaban asisten sebelumnya")
                        )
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
                answer = _finalize(
                    AIMessage(content=result.short_circuit_answer),
                    metadata,
                    spec,
                    self._followup_context(metadata, session),
                )
                answer["ui_metadata"]["usage_details"] = self.build_usage_details(answer["ui_metadata"])
                answer["messages"] = [*update.get("messages", []), *answer["messages"]]
                return {**answer, "session_context": session}
        session["prompt_context"] = "\n".join(prompt_context)
        return {
            **update, "session_context": session, "ui_metadata": metadata,
            "selected_tools": await self.retriever.select(query, self.roles, tuple(pinned), tuple(excluded)),
        }

    async def _invoke_model(
        self, prompt_messages: list, config: RunnableConfig, *, tools_bound: bool,
    ) -> tuple[AIMessage, float | None]:
        model = self.model
        if not self.stream_tokens or not (
            isinstance(model, Runnable) or inspect.isasyncgenfunction(getattr(model, "astream", None))
        ):
            return await model.ainvoke(prompt_messages), None

        started = time.perf_counter()
        ttft_ms = None
        combined = None
        # A tool-capable turn can emit draft text before declaring a tool call.
        buffer = None if tools_bound else _SafeTokenStreamBuffer()
        async for chunk in model.astream(prompt_messages):
            has_calls = bool(getattr(chunk, "tool_call_chunks", None) or chunk.tool_calls)
            if ttft_ms is None and isinstance(chunk, AIMessageChunk) and (chunk.text or has_calls):
                ttft_ms = (time.perf_counter() - started) * 1000
            combined = chunk if combined is None else combined + chunk
            if has_calls:
                buffer = None
            if buffer is not None:
                content = buffer.consume(chunk.text)
                if content:
                    await adispatch_custom_event("token", {"content": content}, config=config)
        if buffer is not None and (content := buffer.flush()):
            await adispatch_custom_event("token", {"content": content}, config=config)
        if combined is None:
            return AIMessage(content=""), ttft_ms
        return message_chunk_to_message(combined), ttft_ms

    async def agent(self, state: CoreAgentState, config: RunnableConfig) -> dict:
        spec = self.spec
        can_call = state["tool_iterations"] < spec.max_tool_iterations
        schemas = [to_tool_schema(self.retriever.tools[name]) for name in state["selected_tools"]] if can_call else []
        if self.model is None or not can_call:
            self.model = get_bound_chat_model(
                schemas, provider=spec.provider, model_name=spec.model_name,
                reasoning_effort=spec.reasoning_effort,
            )
        guidance_lines = []
        if can_call:
            for name in state["selected_tools"]:
                tool_def = self.retriever.tools.get(name)
                guidance = (getattr(tool_def, "usage_guidance", "") or "").strip()
                if guidance:
                    guidance_lines.append(f"- {name}: {guidance[:400]}")
        guidance_block = (
            "Panduan Penggunaan Tool Terpilih:\n" + "\n".join(guidance_lines)
            if guidance_lines else ""
        )
        messages = _window(state["messages"])
        candidates = [*self.previous_sources]
        for message in messages:
            if isinstance(message, ToolMessage):
                candidates.extend((source, f"Tool {message.name} (call {message.tool_call_id})")
                                  for source in self.tool_sources.get(message.tool_call_id, ()))
        prompt = "\n\n".join(part for part in (
            spec.system_prompt,
            guidance_block,
            state["conversation_summary"],
            state["session_context"].get("prompt_context"),
            source_prompt(candidates),
        ) if part)
        llm_started = time.perf_counter()
        response, ttft_ms = await self._invoke_model(
            [SystemMessage(content=prompt), *messages], config, tools_bound=bool(schemas),
        )
        llm_elapsed_ms = round((time.perf_counter() - llm_started) * 1000, 2)
        metadata = {
            **state["ui_metadata"],
            "llm_calls": state["ui_metadata"].get("llm_calls", 0) + 1,
            "llm_elapsed_ms": round(float(state["ui_metadata"].get("llm_elapsed_ms", 0.0)) + llm_elapsed_ms, 2),
        }
        if ttft_ms is not None and metadata.get("ttft_ms") is None:
            metadata["ttft_ms"] = ttft_ms
        if ttft_ms is not None and self.usage_totals["ttft_ms"] is None:
            self.usage_totals["ttft_ms"] = ttft_ms
        detailed_usage = extract_detailed_token_usage(response)
        in_tok = detailed_usage["input_tokens"] if detailed_usage else 0
        out_tok = detailed_usage["output_tokens"] if detailed_usage else 0
        cached_tok = detailed_usage["cached_input_tokens"] if detailed_usage else 0
        reasoning_tok = detailed_usage["reasoning_tokens"] if detailed_usage else 0
        tot_tok = detailed_usage["total_tokens"] if detailed_usage else 0
        if detailed_usage is not None:
            metadata["input_tokens"] = int(state["ui_metadata"].get("input_tokens", 0)) + in_tok
            metadata["output_tokens"] = int(state["ui_metadata"].get("output_tokens", 0)) + out_tok
            metadata["cached_input_tokens"] = int(state["ui_metadata"].get("cached_input_tokens", 0)) + cached_tok
            metadata["reasoning_tokens"] = int(state["ui_metadata"].get("reasoning_tokens", 0)) + reasoning_tok
            metadata["total_tokens"] = int(state["ui_metadata"].get("total_tokens", 0)) + tot_tok
        resp_meta = response.response_metadata if isinstance(getattr(response, "response_metadata", None), dict) else {}
        configured_provider = (spec.provider or settings.V2_AGENT_PROVIDER or "").strip().lower()
        step_provider = str(resp_meta.get("provider") or configured_provider).strip().lower()
        name = resp_meta.get("model_name") or resp_meta.get("model")
        step_model = str(name or spec.model_name or "").strip()
        is_fallback = bool(configured_provider and step_provider and step_provider != configured_provider)
        finish_reason = str(resp_meta.get("finish_reason") or ("tool_calls" if response.tool_calls else "stop"))
        if not self.usage_totals["primary_provider"] and step_provider:
            self.usage_totals["primary_provider"] = step_provider
        if not self.usage_totals["primary_model"] and step_model:
            self.usage_totals["primary_model"] = step_model
        if is_fallback:
            self.usage_totals["fallback_used"] = True
        self.usage_totals["llm_calls"] += 1
        self.usage_totals["llm_elapsed_ms"] = round(float(self.usage_totals["llm_elapsed_ms"]) + llm_elapsed_ms, 2)
        self.usage_totals["input_tokens"] += in_tok
        self.usage_totals["output_tokens"] += out_tok
        self.usage_totals["cached_input_tokens"] += cached_tok
        self.usage_totals["reasoning_tokens"] += reasoning_tok
        self.usage_totals["total_tokens"] += tot_tok
        self.usage_steps.append({
            "step_index": len(self.usage_steps) + 1,
            "step_type": "llm",
            "provider": step_provider,
            "model_name": step_model,
            "is_fallback": is_fallback,
            "finish_reason": finish_reason,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_input_tokens": cached_tok,
            "reasoning_tokens": reasoning_tok,
            "total_tokens": tot_tok,
            "elapsed_ms": llm_elapsed_ms,
            "ttft_ms": round(float(ttft_ms), 2) if ttft_ms is not None else None,
        })
        if step_provider:
            metadata["active_provider"] = step_provider
        if name:
            metadata["active_model"] = name
        if response.tool_calls and can_call:
            calls = [
                {"name": call["name"], "args": scrub_secrets(call["args"]),
                 "id": call.get("id") or uuid4().hex, "type": "tool_call"}
                for call in response.tool_calls
            ]
            return {"messages": [AIMessage(content="", tool_calls=calls)], "ui_metadata": metadata}
        finalized = _finalize(
            response, metadata, spec, self._followup_context(metadata, state["session_context"]), candidates,
        )
        finalized["ui_metadata"]["usage_details"] = self.build_usage_details(finalized["ui_metadata"])
        return finalized

    async def _dispatch_single_tool(
        self, tool, args: dict, effective: dict, request_id: str | None, config: RunnableConfig,
    ):
        spec = self.spec
        if tool.is_write and (
            spec.approval_hook is None or await spec.approval_hook(tool, deepcopy(args), deepcopy(effective)) is not True
        ):
            result = {"error": "Explicit human approval is required."}
            payload = serialize_tool_payload(result)
            emit_tool_log(
                logger,
                request_id=request_id, agent_id=spec.agent_id, tool_name=tool.name,
                effective_companies=effective_company_ids(effective), elapsed_ms=0.0, payload_bytes=payload[1],
                compacted_bytes=payload[2], compacted=payload[3],
                records_found=None, error_category="permission_denied", status="error",
            )
            self.usage_totals["tool_calls_count"] += 1
            self.usage_steps.append({
                "step_index": len(self.usage_steps) + 1,
                "step_type": "tool",
                "tool_name": tool.name,
                "tool_domain": tool.domain or "",
                "records_found": None,
                "payload_bytes": payload[1],
                "compacted_bytes": payload[2],
                "compacted": payload[3],
                "status": "denied",
                "error_category": "permission_denied",
                "elapsed_ms": 0.0,
            })
            return result, "permission_denied", payload

        filters = {key: value for key, value in args.items() if key in _PUBLIC_FILTERS}
        await adispatch_custom_event("tool_start", {"tool": tool.name, "input": filters}, config=config)
        started = time.perf_counter()
        error_category = None
        is_rag = tool is KNOWLEDGE_TOOL
        try:
            result = await (
                self.knowledge.execute(args, deepcopy(effective)) if is_rag
                else self.connectors.execute_tool(tool, deepcopy(args), deepcopy(effective))
            )
            if not isinstance(result, dict):
                raise InvalidConnectorResponseError("Connector result must be a dictionary")
            error_category = classify_tool_error(result=result, is_rag=is_rag)
        except Exception as exc:
            error_category = classify_tool_error(exc, is_rag=is_rag)
            result = {"error": "The tool could not retrieve data. Check the filters or try again."}
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        count = count_records(result)
        status = "error" if (error_category is not None or result.get("error")) else "success"
        if status == "error" and error_category is None:
            error_category = "connector_exception"
        payload = serialize_tool_payload(result)
        emit_tool_log(
            logger,
            request_id=request_id, agent_id=spec.agent_id, tool_name=tool.name,
            effective_companies=effective_company_ids(effective, result),
            elapsed_ms=elapsed_ms, payload_bytes=payload[1],
            compacted_bytes=payload[2], compacted=payload[3],
            records_found=count, error_category=error_category, status=status,
        )
        self.usage_totals["tool_calls_count"] += 1
        self.usage_steps.append({
            "step_index": len(self.usage_steps) + 1,
            "step_type": "tool",
            "tool_name": tool.name,
            "tool_domain": tool.domain or "",
            "records_found": count,
            "payload_bytes": payload[1],
            "compacted_bytes": payload[2],
            "compacted": payload[3],
            "status": status,
            "error_category": error_category or "",
            "elapsed_ms": elapsed_ms,
        })
        event_payload = {
            "tool": tool.name, "elapsed_ms": elapsed_ms,
            "records_found": count, "status": status,
        }
        if error_category is not None:
            event_payload["error_category"] = error_category
        await adispatch_custom_event("tool_end", event_payload, config=config)
        return result, error_category, payload

    async def execute_tools(self, state: CoreAgentState, config: RunnableConfig) -> dict:
        spec, query, context = self.spec, self.query, self.context
        session = state["session_context"]
        request_context = {key: value for key, value in context.items()
                           if key not in {"history", "attachments", "thread_attachments"}}
        effective = {**session.get("tool_context", {}), **request_context, "query": query, **{
            key: session[key] for key in ("company_id", "company_ids") if key in session
        }}

        request_id = sanitize_request_id(context.get("request_id"))
        base_companies = effective_company_ids(effective)

        tasks = {}
        prepared = []
        for call in state["messages"][-1].tool_calls:
            tool = self.retriever.tools.get(call["name"])
            if tool is None or tool.name not in state["selected_tools"] or not self.retriever.eligible(tool, self.roles):
                err = {"error": "Tool unavailable or requires explicit approval."}
                payload = serialize_tool_payload(err)
                emit_tool_log(
                    logger,
                    request_id=request_id, agent_id=spec.agent_id, tool_name=call["name"], registered_tool=tool is not None,
                    effective_companies=base_companies, elapsed_ms=0.0, payload_bytes=payload[1],
                    compacted_bytes=payload[2], compacted=payload[3],
                    records_found=None, error_category="permission_denied", status="error",
                )
                prepared.append((call, None, {}, None, (err, "permission_denied", payload)))
                continue
            try:
                args = tool.validate_args(call["args"])
            except (ValidationError, JsonSchemaValidationError) as exc:
                if isinstance(exc, ValidationError):
                    fields = sorted({".".join(map(str, error["loc"])) for error in exc.errors()})
                else:
                    fields = sorted(exc.fields)
                err = {"error": "Invalid tool arguments.", "fields": fields}
                payload = serialize_tool_payload(err)
                emit_tool_log(
                    logger,
                    request_id=request_id, agent_id=spec.agent_id, tool_name=call["name"], registered_tool=tool is not None,
                    effective_companies=base_companies, elapsed_ms=0.0, payload_bytes=payload[1],
                    compacted_bytes=payload[2], compacted=payload[3],
                    records_found=None, error_category="validation_error", status="error",
                )
                prepared.append((call, None, {}, None, (err, "validation_error", payload)))
                continue
            key = (tool.name, json.dumps(args, sort_keys=True))
            prepared.append((call, tool, args, key, None))
            if key not in self.seen:
                tasks[key] = (tool, args)
        if tasks:
            results = await asyncio.gather(*(
                self._dispatch_single_tool(tool, args, effective, request_id, config)
                for tool, args in tasks.values()
            ))
            self.seen.update(zip(tasks, results, strict=True))

        messages = []
        metadata = dict(state["ui_metadata"])
        presented = set()
        answers = []
        answer_sources = []
        unresolved = False
        for call, tool, args, key, error in prepared:
            result, error_category, payload = error if error is not None else self.seen[key]
            serialized, raw_bytes, model_bytes, compacted = payload
            if error_category is not None:
                categories = list(metadata.get("error_categories") or [])
                if error_category not in categories:
                    categories.append(error_category)
                metadata["error_categories"] = categories
                metadata["last_error_category"] = error_category
            metadata["payload_bytes"] = int(metadata.get("payload_bytes", 0)) + raw_bytes
            metadata["llm_payload_bytes"] = int(metadata.get("llm_payload_bytes", 0)) + model_bytes
            metadata["compacted_tools_count"] = int(metadata.get("compacted_tools_count", 0)) + int(compacted)
            self.usage_totals["payload_bytes"] = metadata["payload_bytes"]
            self.usage_totals["llm_payload_bytes"] = metadata["llm_payload_bytes"]
            self.usage_totals["compacted_tools_count"] = metadata["compacted_tools_count"]
            messages.append(ToolMessage(name=call["name"], tool_call_id=call["id"], content=serialized))
            if tool is None:
                unresolved = True
                continue
            sources = (
                spec.collect_sources(tool, args, result, effective)
                if spec.collect_sources and error_category is None else []
            )
            if sources:
                self.tool_sources[call["id"]] = sources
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
                answer_sources.extend(sources)
            else:
                unresolved = True
        if answers and (not unresolved or metadata.get("needs_clarification")):
            finished = _finalize(
                AIMessage(content="\n\n".join(answers)),
                {**metadata, "sources": answer_sources} if spec.collect_sources else metadata,
                spec,
                self._followup_context(metadata, session),
            )
            finished["ui_metadata"]["usage_details"] = self.build_usage_details(finished["ui_metadata"])
            messages.extend(finished["messages"])
            metadata = finished["ui_metadata"]
        return {"messages": messages, "ui_metadata": metadata, "tool_iterations": state["tool_iterations"] + 1}

def _build_graph(spec: AgentSpec, saver, query: str, context: dict, *, stream_tokens: bool = False):
    runner = _GraphRequestRunner(spec, query, context, stream_tokens=stream_tokens)

    def after_context(state: CoreAgentState):
        return END if state["ui_metadata"].get("final_answer") else "agent"

    graph = StateGraph(CoreAgentState)
    graph.add_node("prepare_context", runner.prepare_context)
    graph.add_node("agent", runner.agent)
    graph.add_node("execute_tools", runner.execute_tools)
    graph.add_edge(START, "prepare_context")
    graph.add_conditional_edges("prepare_context", after_context, [END, "agent"])
    graph.add_conditional_edges(
        "agent", lambda state: END if state["ui_metadata"].get("final_answer") else "execute_tools",
        [END, "execute_tools"],
    )
    graph.add_conditional_edges("execute_tools", after_context, [END, "agent"])
    return graph.compile(checkpointer=saver), runner


_default_checkpointer = CheckpointerFactory()


@asynccontextmanager
async def _execution(
    spec: AgentSpec, query: str, *, user_context: dict | None = None, session_context: dict | None = None,
    thread_id: str | None = None, history=None, checkpointer: CheckpointerFactory = _default_checkpointer,
    stream_tokens: bool = False,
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
        graph, runner = _build_graph(spec, saver, query, context, stream_tokens=stream_tokens)
        previous = (await graph.aget_state(config)).values if thread else {}
        messages = [] if previous.get("messages") else _history_messages(history)
        messages.append(HumanMessage(content=query))
        state = create_core_initial_state(
            spec.agent_id, messages,
            session_context={**previous.get("session_context", {}), **(session_context or {})},
            conversation_summary=previous.get("conversation_summary", ""),
        )
        yield graph, state, config, runner


def _complete(state: CoreAgentState) -> dict:
    scope = {key: state["session_context"][key] for key in ("company_id", "company_ids")
             if key in state["session_context"]}
    return {**scope, **state["ui_metadata"]}


async def arun_agent(spec: AgentSpec, query: str, **kwargs) -> dict:
    """Run the agent and return the response with plugin UI metadata."""
    async with _execution(spec, query, **kwargs) as (graph, state, config, runner):
        try:
            return _complete(await graph.ainvoke(state, config))
        except Exception as exc:
            try:
                exc._usage_details = runner.build_usage_details()
            except Exception:
                pass
            raise


async def astream_agent_events(spec: AgentSpec, query: str, **kwargs) -> AsyncIterator[tuple[str, dict]]:
    """Stream progress and safe answer tokens, then publish the complete response."""
    async with _execution(spec, query, stream_tokens=True, **kwargs) as (graph, state, config, runner):
        try:
            async with aclosing(graph.astream_events(state, config, version="v2")) as events:
                started = {}
                emitted_live_tokens = False
                async for event in events:
                    kind, name, data = event["event"], event["name"], event["data"]
                    if kind == "on_custom_event" and name in {"tool_start", "tool_end", "token"}:
                        emitted_live_tokens |= name == "token"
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
                        tail = render_sources(final.get("sources", [])) if emitted_live_tokens else answer
                        for offset in range(0, len(tail), 64):
                            yield "token", {"content": tail[offset:offset + 64]}
                        yield "complete", final
        except Exception as exc:
            try:
                exc._usage_details = runner.build_usage_details()
            except Exception:
                pass
            raise
