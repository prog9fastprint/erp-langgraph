"""Filter and rank the tools exposed by an agent."""

import logging
import math
from collections import Counter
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
            "parameters": sanitize_json_schema_for_tool_calling(tool.to_json_schema()),
        },
    }


_STOP_WORDS = frozenset(
    "di ke dari dan yang untuk berapa apa ada ini itu the of in and for to".split()
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - _STOP_WORDS


def _lexical_rank(query: str, tools: dict[str, ToolDefinition]) -> list[str]:
    words = _tokens(query)
    query_text = " ".join(re.findall(r"[^\W_]+", query.casefold()))
    fields = {
        name: (
            _tokens(name),
            _tokens(" ".join(tool.keywords)),
            _tokens(" ".join((tool.description, *tool.sample_queries))),
        )
        for name, tool in tools.items()
    }
    frequency = Counter(token for groups in fields.values() for token in set.union(*groups))
    idf = {word: math.log((len(tools) + 1) / (frequency[word] + 1)) + 1.0 for word in words}
    scores = {}
    for name, groups in fields.items():
        score = sum(
            boost * sum(idf[word] for word in sorted(words & group))
            for boost, group in zip((3.0, 2.5, 1.0), groups, strict=True)
        )
        for keyword in tools[name].keywords:
            phrase = " ".join(re.findall(r"[^\W_]+", keyword.casefold()))
            if phrase and f" {phrase} " in f" {query_text} ":
                matches = sorted(words & _tokens(keyword))
                if matches:
                    score += 2.0 * sum(idf[word] for word in matches) / len(matches)
        scores[name] = score
    return sorted(tools, key=lambda name: -scores[name])


class ScopedToolRetriever:
    def __init__(self, spec: AgentSpec, *, tools: tuple[ToolDefinition, ...] | None = None):
        self._spec = spec
        resolved = tools if tools is not None else spec.resolve_tools()
        self.tools = {tool.name: tool for tool in resolved}
        if spec.enable_rag:
            if KNOWLEDGE_TOOL.name in self.tools:
                raise ValueError(f"Reserved framework tool: {KNOWLEDGE_TOOL.name}")
            self.tools[KNOWLEDGE_TOOL.name] = KNOWLEDGE_TOOL

    def eligible(self, tool: ToolDefinition, roles: tuple[str, ...] | None) -> bool:
        if tool.is_write and self._spec.approval_hook is None:
            return False
        if tool.required_permission is None:
            return True
        if not roles:
            return False
        return "admin" in roles or tool.required_permission in roles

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
        lexical = _lexical_rank(query, eligible)
        candidates = list(dict.fromkeys([*ranked, *lexical]))
        return list(dict.fromkeys([*pinned, *always, *candidates[:self._spec.tool_retrieval_top_k]]))
