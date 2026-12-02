"""Contracts for tools, hooks and agent plugins."""

from dataclasses import dataclass, field
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel

from app.framework.context_types import SessionContext, UIMetadata, UserContext

if TYPE_CHECKING:
    from app.connectors.base import BaseSystemConnector


KNOWLEDGE_TOOL_NAME = "search_knowledge_base"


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
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PreflightResult:
    allowed: bool = True
    status_code: int = 200
    detail: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreRunResult:
    session_context: SessionContext = field(default_factory=dict)
    prompt_context: str = ""
    pinned_tools: tuple[str, ...] = ()
    excluded_tools: tuple[str, ...] = ()
    ui_metadata: UIMetadata = field(default_factory=dict)
    short_circuit_answer: str | None = None


@dataclass(frozen=True, slots=True)
class PostToolResult:
    ui_metadata: UIMetadata = field(default_factory=dict)
    deterministic_answer: str | None = None


@dataclass(frozen=True, slots=True)
class ToolRunEvidence:
    """Domain-agnostic record of a tool execution within the current request."""

    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FollowupContext:
    """Runtime scope and evidence passed to plugin follow-up validators."""

    query: str = ""
    eligible_tools: frozenset[str] | None = None
    user_roles: tuple[str, ...] | None = None
    authorized_company_ids: tuple[int, ...] | None = None
    active_company_ids: tuple[int, ...] = ()
    entity_links: tuple[dict[str, Any], ...] = ()
    tool_runs: tuple[ToolRunEvidence, ...] = ()


class PreflightHook(Protocol):
    async def __call__(self, query: str, user_context: UserContext) -> PreflightResult:
        """Validate or enrich the request before the HTTP transport starts execution."""
        ...


class PreRunHook(Protocol):
    async def __call__(
        self, query: str, user_context: UserContext, session_context: SessionContext,
    ) -> PreRunResult: ...


class PostToolHook(Protocol):
    async def __call__(
        self, query: str, tool: ToolDefinition, args: dict[str, Any], result: dict[str, Any],
        user_context: UserContext, session_context: SessionContext,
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
    sanitize_followups: Callable[..., list[dict[str, str]]] | None = None
    preflight_hooks: tuple[PreflightHook, ...] = ()
    required_roles: tuple[str, ...] = ()
    allow_unscoped_access: bool = False

    def __post_init__(self):
        if not self.agent_id.strip() or len(self.agent_id) > 64:
            raise ValueError("Agent ID must contain 1 to 64 characters")
        if not isinstance(self.required_roles, tuple) or any(
            not isinstance(role, str) or not role.strip() for role in self.required_roles
        ):
            raise ValueError("Required roles must be a tuple of non-empty strings")
        if type(self.allow_unscoped_access) is not bool:
            raise ValueError("Unscoped access must be explicitly enabled with a boolean")
        tool_names = {tool.name for tool in self.tools}
        if len(tool_names) != len(self.tools):
            raise ValueError(f"Duplicate tool names for agent {self.agent_id}")
        if min(self.dynamic_tool_retrieval_threshold, self.max_tool_iterations) < 0 or self.tool_retrieval_top_k < 1:
            raise ValueError("Invalid agent tool limits")
        for tool in self.tools:
            if tool.connector is not None and tool.connector not in self.connectors:
                raise ValueError(f"Tool {tool.name} references unknown connector {tool.connector}")
        if self.enable_rag:
            tool_names.add(KNOWLEDGE_TOOL_NAME)
            if self.rag_fallback_connector is not None and self.rag_fallback_connector not in self.connectors:
                raise ValueError(f"Unknown RAG fallback connector {self.rag_fallback_connector}")
        unknown_pins = set(self.pinned_tools) - tool_names
        if unknown_pins:
            raise ValueError(f"Unknown pinned tools for agent {self.agent_id}: {', '.join(sorted(unknown_pins))}")
