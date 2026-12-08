"""
Chat schemas for FastPrint ERP LangGraph AI Orchestrator API.
Provides request and response validation models for the /api/v1/chat endpoint.
"""
from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_QUERY_LENGTH = 4_000
MAX_HISTORY_ITEMS = 100
MAX_HISTORY_ITEM_CONTENT_LENGTH = 50_000
MAX_THREAD_ID_LENGTH = 128
MAX_USER_ID_LENGTH = 128
MAX_COMPANY_IDS_COUNT = 50
MAX_USER_ROLES_COUNT = 100
MAX_TOKEN_LENGTH = 8_192
MAX_ATTACHMENTS_COUNT = 10
MAX_THREAD_ATTACHMENTS_COUNT = 50


class ChatAttachmentItem(BaseModel):
    """Metadata for a file attached to a user message or persisted in thread history."""
    model_config = ConfigDict(extra="ignore")

    attachment_id: Optional[str] = Field(default=None, max_length=128)
    filename: str = Field(..., min_length=1, max_length=512)
    file_path: str = Field(..., min_length=1, max_length=2048)
    size: Optional[int] = Field(default=0, ge=0)
    mime_type: Optional[str] = Field(default="", max_length=256)
    ext: Optional[str] = Field(default="", max_length=32)


class ChatMessageHistoryItem(BaseModel):
    """
    Representation of an individual conversation message for stateless session recovery.
    """
    model_config = ConfigDict(extra="ignore")

    role: str = Field(..., min_length=1, max_length=32, description="Role of the sender: 'user' or 'assistant'")
    content: str = Field(..., max_length=MAX_HISTORY_ITEM_CONTENT_LENGTH, description="Text content of the message")


class ChatRequest(BaseModel):
    """
    Incoming request model for ERP AI Chat Endpoint.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(default="", max_length=MAX_QUERY_LENGTH, description="Natural language query from user")
    agent_id: Optional[str] = Field(default=None, max_length=64)
    company_id: Optional[int] = Field(default=1, description="Target ERP company ID (defaults to 1)")
    company_ids: Optional[List[int]] = Field(
        default=None,
        max_length=MAX_COMPANY_IDS_COUNT,
        description="Optional list of target company IDs for multi-company inquiries",
    )
    authorized_company_ids: Optional[List[Annotated[int, Field(strict=True, gt=0)]]] = Field(
        default=None,
        max_length=MAX_COMPANY_IDS_COUNT,
        description="Optional list of authorized company IDs selected in ERP session for HQ/cross-branch probing",
    )
    user_token: Optional[str] = Field(default=None, max_length=MAX_TOKEN_LENGTH, description="Optional JWT authentication token")
    auth_token: Optional[str] = Field(default=None, max_length=MAX_TOKEN_LENGTH, description="Optional JWT authentication token (alias for user_token)")
    user_id: Optional[str] = Field(default=None, max_length=MAX_USER_ID_LENGTH, description="Optional authenticated user ID")
    user_roles: Optional[List[str]] = Field(
        default=None,
        max_length=MAX_USER_ROLES_COUNT,
        description="Optional list of user roles or permission codes (e.g. ['accounting.viewer'])",
    )
    thread_id: Optional[str] = Field(default=None, max_length=MAX_THREAD_ID_LENGTH, description="Session thread ID for conversational memory")
    history: Optional[List[ChatMessageHistoryItem]] = Field(
        default=None,
        max_length=MAX_HISTORY_ITEMS,
        description="Optional list of recent conversation messages for stateless memory recovery",
    )
    attachments: Optional[List[ChatAttachmentItem]] = Field(
        default=None,
        max_length=MAX_ATTACHMENTS_COUNT,
        description="Optional list of file attachments uploaded in this turn",
    )
    thread_attachments: Optional[List[ChatAttachmentItem]] = Field(
        default=None,
        max_length=MAX_THREAD_ATTACHMENTS_COUNT,
        description="Optional list of prior file attachments persisted on the thread",
    )

    @field_validator("query")
    @classmethod
    def normalize_query(cls, v: str) -> str:
        """Trim surrounding whitespace."""
        return (v or "").strip()

    @model_validator(mode="after")
    def validate_query_or_attachments(self) -> "ChatRequest":
        """Require non-empty query unless at least one attachment is provided."""
        if not self.query:
            if self.attachments:
                names = ", ".join(a.filename for a in self.attachments)
                self.query = f"[Berkas Dilampirkan: {names}]"
            else:
                raise ValueError("Query string cannot be empty or whitespace only.")
        return self


class FollowupSuggestion(BaseModel):
    """
    Structured recommendation for contextual next-step user prompts.
    """
    model_config = ConfigDict(extra="ignore")

    label: str = Field(..., description="Short button label displayed on chip")
    query: str = Field(..., description="Full executable prompt triggered when clicked")
    icon: Optional[str] = Field(default="fa-arrow-right", description="FontAwesome icon class")


class UsageStepItem(BaseModel):
    """Per-LLM or per-tool execution telemetry step."""
    model_config = ConfigDict(extra="ignore")

    step_index: int = 0
    step_type: str = "llm"
    provider: str = ""
    model_name: str = ""
    is_fallback: bool = False
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    tool_name: str = ""
    tool_domain: str = ""
    records_found: Optional[int] = None
    payload_bytes: int = 0
    compacted_bytes: int = 0
    compacted: bool = False
    status: str = "success"
    error_category: str = ""
    elapsed_ms: Optional[float] = None
    ttft_ms: Optional[float] = None


class ChatUsageDetail(BaseModel):
    """Aggregated turn-level AI usage and ordered step breakdown."""
    model_config = ConfigDict(extra="ignore")

    primary_provider: str = ""
    primary_model: str = ""
    fallback_used: bool = False
    llm_calls: int = 0
    tool_calls_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    llm_elapsed_ms: float = 0.0
    ttft_ms: Optional[float] = None
    payload_bytes: int = 0
    llm_payload_bytes: int = 0
    compacted_tools_count: int = 0
    steps: List[UsageStepItem] = Field(default_factory=list)


class AnswerSource(BaseModel):
    kind: Literal["erp", "knowledge", "attachment"]
    label: str
    company_ids: list[int]
    branches: list[str] = Field(default_factory=list)
    filters: dict[str, str | int | float | bool | list[str | int | float | bool]] = Field(default_factory=dict)
    section: str | None = None
    url: str | None = None
    from_previous_answer: bool = False


class ChatResponse(BaseModel):
    """
    Outgoing response model for ERP AI Chat Endpoint.
    """
    model_config = ConfigDict(extra="ignore")

    final_answer: Optional[str] = Field(default=None, description="Synthesized Markdown answer")
    detected_domain: Optional[str] = Field(default=None, description="Classified intent domain")
    verification_status: Optional[str] = Field(default=None, description="Verification status (VALID, EMPTY, RETRY, ERROR, CLARIFICATION)")
    error_message: Optional[str] = Field(default=None, description="Error message if execution encountered failures")
    suggested_followups: Optional[List[FollowupSuggestion]] = Field(
        default_factory=list,
        description="Context-aware follow-up queries generated directly by AI provider"
    )
    resolved_company_id: Optional[int] = Field(
        default=None,
        description="Effective ERP company ID used for query execution (reflects branch switches)"
    )
    resolved_company_ids: Optional[List[int]] = Field(
        default=None,
        description="Effective ERP company IDs used for multi-company execution"
    )
    execution_time_ms: Optional[float] = Field(
        default=None,
        description="End-to-end workflow execution latency in milliseconds"
    )
    model_used: Optional[str] = Field(
        default=None,
        description="Identifier of the LLM model used for workflow execution and synthesis"
    )
    table_query_meta: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional paginated tool query metadata for remote full-table inspection and export"
    )
    entity_links: list[Dict[str, Any]] = Field(
        default_factory=list,
        description="Validated internal ERP redirect metadata matching presented entity labels"
    )
    sources: list[AnswerSource] = Field(default_factory=list)
    needs_clarification: bool = Field(
        default=False,
        description="True when the orchestrator asks a conservative disambiguation question with clickable chips"
    )
    query_mode: Optional[str] = Field(
        default=None,
        description="Execution mode chosen by router (live_erp, vector_rag, hybrid, general, out_of_scope, contextual_analysis, clarification)"
    )
    usage: Optional[ChatUsageDetail] = Field(
        default=None,
        description="Detailed per-turn and per-step AI usage telemetry"
    )
