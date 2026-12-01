"""Common knowledge search tool with an optional plugin fallback."""

from collections.abc import Collection, Mapping

from pydantic import BaseModel, Field

from app.framework.connectors.registry import AgentConnectorRegistry
from app.framework.spec import KNOWLEDGE_TOOL_NAME, ToolDefinition
from app.services.vector_service import VectorService, vector_service


class KnowledgeSearchSchema(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)
    category: str | None = None


KNOWLEDGE_TOOL = ToolDefinition(
    name=KNOWLEDGE_TOOL_NAME,
    description="Search company knowledge for procedures, documentation, and product specifications.",
    schema=KnowledgeSearchSchema,
    sample_queries=("SOP, prosedur, kebijakan dan spesifikasi produk",),
    domain="knowledge",
)


class KnowledgeSearch:
    def __init__(
        self, connectors: AgentConnectorRegistry, fallback: str | None = None,
        vector: VectorService = vector_service,
    ):
        self._connectors = connectors
        self._fallback = fallback
        self._vector = vector

    async def execute(self, params: dict, context: dict) -> dict:
        arguments = KnowledgeSearchSchema.model_validate(params)
        company_id = context.get("company_id")
        allowed = context.get("authorized_company_ids")
        if (
            type(company_id) is not int
            or company_id < 1
            or not isinstance(allowed, Collection)
            or isinstance(allowed, (str, bytes, bytearray, Mapping))
            or any(type(value) is not int or value < 1 for value in allowed)
            or company_id not in allowed
        ):
            return {"error": "A valid authorized company is required for knowledge search."}
        results = await self._vector.search_knowledge(company_id=company_id, **arguments.model_dump())
        if not results and self._fallback:
            return await self._connectors.execute_on(
                self._fallback, KNOWLEDGE_TOOL.name, arguments.model_dump(exclude_none=True), context,
            )
        return {"results": results}
