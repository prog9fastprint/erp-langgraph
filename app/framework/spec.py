"""Contracts for tools, hooks and agent plugins."""

from dataclasses import dataclass, field
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel

if TYPE_CHECKING:
    from app.connectors.base import BaseSystemConnector


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    schema: type[BaseModel]
    connector: str | None = None
    required_permission: str | None = None
    is_write: bool = False
    always_include: bool = False
    sample_queries: tuple[str, ...] = ()
    domain: str = ""


@dataclass(frozen=True, slots=True)
class PreflightResult:
    allowed: bool = True
    status_code: int = 200
    detail: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreRunResult:
    session_context: dict[str, Any] = field(default_factory=dict)
    prompt_context: str = ""
    pinned_tools: tuple[str, ...] = ()
    excluded_tools: tuple[str, ...] = ()
    ui_metadata: dict[str, Any] = field(default_factory=dict)
    short_circuit_answer: str | None = None


@dataclass(frozen=True, slots=True)
class PostToolResult:
    ui_metadata: dict[str, Any] = field(default_factory=dict)
    deterministic_answer: str | None = None


class PreflightHook(Protocol):
    async def __call__(self, query: str, user_context: dict[str, Any]) -> PreflightResult:
        """Validate or enrich the request before the HTTP transport starts execution."""
        ...


class PreRunHook(Protocol):
    async def __call__(
        self, query: str, user_context: dict[str, Any], session_context: dict[str, Any],
    ) -> PreRunResult: ...


class PostToolHook(Protocol):
    async def __call__(
        self, query: str, tool: ToolDefinition, args: dict[str, Any], result: dict[str, Any],
        user_context: dict[str, Any], session_context: dict[str, Any],
    ) -> PostToolResult: ...


class ApprovalHook(Protocol):
    async def __call__(
        self, tool: ToolDefinition, args: dict[str, Any], user_context: dict[str, Any],
    ) -> bool:
        """Verify explicit human approval for this exact operation."""
        ...


@dataclass(frozen=True, slots=True)
class AgentSpec:
    agent_id: str
    system_prompt: str
    tools: tuple[ToolDefinition, ...] = ()
    connectors: dict[str, "BaseSystemConnector"] = field(default_factory=dict)
    pre_run_hooks: tuple[PreRunHook, ...] = ()
    post_tool_hooks: tuple[PostToolHook, ...] = ()
    approval_hook: ApprovalHook | None = None
    provider: str | None = None
    model_name: str | None = None
    reasoning_effort: str | None = None
    enable_rag: bool = False
    rag_fallback_connector: str | None = None
    pinned_tools: tuple[str, ...] = ()
    dynamic_tool_retrieval_threshold: int = 15
    tool_retrieval_top_k: int = 10
    max_tool_iterations: int = 3
    rank_tools: Callable[[str, tuple[str, ...]], Awaitable[Sequence[str]]] | None = None
    sanitize_followups: Callable[[list[dict[str, str]]], list[dict[str, str]]] | None = None
    preflight_hooks: tuple[PreflightHook, ...] = ()

    def __post_init__(self):
        if not self.agent_id.strip() or len(self.agent_id) > 64:
            raise ValueError("Agent ID must contain 1 to 64 characters")
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError(f"Duplicate tool names for agent {self.agent_id}")
        if min(self.dynamic_tool_retrieval_threshold, self.max_tool_iterations) < 0 or self.tool_retrieval_top_k < 1:
            raise ValueError("Invalid agent tool limits")
