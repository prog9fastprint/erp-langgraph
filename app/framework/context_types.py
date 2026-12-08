"""Common optional fields exchanged by transports, graph state, and agent hooks."""

from typing import Any, TypedDict


class UserContext(TypedDict, total=False):
    user_id: str
    user_token: str | None
    user_roles: list[str] | tuple[str, ...] | None
    company_id: int | None
    company_ids: list[int]
    company_id_explicit: bool
    authorized_company_ids: list[int] | None
    service_key_verified: bool
    request_id: str
    attachments_trusted: bool
    attachments: list[dict[str, Any]]
    thread_attachments: list[dict[str, Any]]
    history: list[dict[str, str]]


class SessionContext(TypedDict, total=False):
    company_id: int
    company_ids: list[int]
    payload_company_id: int
    tool_context: dict[str, Any]
    prompt_context: str
    thread_attachments: list[dict[str, Any]]


class UIMetadata(TypedDict, total=False):
    company_id: int
    company_ids: list[int]
    detected_domain: str
    final_answer: str
    verification_status: str
    error_message: str | None
    needs_clarification: bool
    query_mode: str
    llm_calls: int
    llm_elapsed_ms: float
    ttft_ms: float | None
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    reasoning_tokens: int
    total_tokens: int
    payload_bytes: int
    llm_payload_bytes: int
    compacted_tools_count: int
    error_categories: list[str]
    last_error_category: str | None
    active_provider: str
    active_model: str
    usage_details: dict[str, Any]
    suggested_followups: list[dict[str, str]]
    entity_links: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    table_query_meta: dict[str, Any] | None
