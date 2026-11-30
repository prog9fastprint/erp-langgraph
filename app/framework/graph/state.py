"""Checkpointed state for the framework graph."""

from copy import deepcopy
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.framework.context_types import SessionContext, UIMetadata, UserContext


class CoreAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    agent_id: str
    user_context: UserContext
    session_context: SessionContext
    selected_tools: list[str]
    tool_iterations: int
    ui_metadata: UIMetadata
    conversation_summary: str


def create_core_initial_state(
    agent_id: str,
    messages: list[BaseMessage],
    *,
    user_context: dict[str, Any] | None = None,
    session_context: dict[str, Any] | None = None,
    conversation_summary: str = "",
) -> CoreAgentState:
    return CoreAgentState(
        messages=deepcopy(messages),
        agent_id=agent_id,
        user_context=deepcopy(user_context or {}),
        session_context=deepcopy(session_context or {}),
        selected_tools=[],
        tool_iterations=0,
        ui_metadata={},
        conversation_summary=conversation_summary,
    )
