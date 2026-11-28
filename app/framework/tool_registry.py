"""Filter and rank the tools exposed by an agent."""

import logging
import re

from app.framework.rag import KNOWLEDGE_TOOL
from app.framework.spec import AgentSpec, ToolDefinition
from app.services.llm import sanitize_json_schema_for_tool_calling

logger = logging.getLogger(__name__)


def to_tool_schema(tool: ToolDefinition) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": sanitize_json_schema_for_tool_calling(tool.schema.model_json_schema()),
        },
    }


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


class ScopedToolRetriever:
    def __init__(self, spec: AgentSpec):
        self._spec = spec
        self.tools = {tool.name: tool for tool in spec.tools}
        if spec.enable_rag:
            if KNOWLEDGE_TOOL.name in self.tools:
                raise ValueError(f"Reserved framework tool: {KNOWLEDGE_TOOL.name}")
            self.tools[KNOWLEDGE_TOOL.name] = KNOWLEDGE_TOOL

    def eligible(self, tool: ToolDefinition, roles: tuple[str, ...] | None) -> bool:
        if tool.is_write and self._spec.approval_hook is None:
            return False
        if roles is None:
            return tool.required_permission is None or not tool.is_write
        return tool.required_permission is None or (
            "admin" in roles or tool.required_permission in roles
        )

    async def select(
        self,
        query: str,
        roles: tuple[str, ...] | None = None,
        pinned: tuple[str, ...] = (),
        excluded: tuple[str, ...] = (),
    ) -> list[str]:
        blocked = set(excluded)
        eligible = {
            name: tool for name, tool in self.tools.items()
            if name not in blocked and self.eligible(tool, roles)
        }
        if len(eligible) <= self._spec.dynamic_tool_retrieval_threshold:
            return list(eligible)

        pinned = tuple(name for name in (*self._spec.pinned_tools, *pinned) if name in eligible)
        always = [name for name, tool in eligible.items() if tool.always_include]
        ranked = []
        if self._spec.rank_tools and query.strip():
            try:
                ranked = [name for name in await self._spec.rank_tools(query, tuple(eligible)) if name in eligible]
            except Exception:
                logger.warning("Hybrid tool ranking unavailable for agent %s", self._spec.agent_id)
        words = _tokens(query)
        lexical = sorted(
            eligible.values(),
            key=lambda tool: -len(words & _tokens(" ".join((tool.name, tool.description, *tool.sample_queries)))),
        )
        candidates = list(dict.fromkeys([*ranked, *(tool.name for tool in lexical)]))
        return list(dict.fromkeys([*pinned, *always, *candidates[:self._spec.tool_retrieval_top_k]]))
