"""Adapter from the existing FastPrint catalog to framework tool definitions."""

from app.agents.fastprint_erp.catalog import CORE_TOOL_DEFINITIONS
from app.framework.spec import ToolDefinition
from app.services.tool_registry_service import get_tool_registry_service


FASTPRINT_TOOLS = tuple(
    ToolDefinition(
        name=item["tool_name"], domain=item["domain"], description=item["description"],
        schema=item["schema_cls"], connector="fastprint_erp",
        required_permission=item.get("required_permission"), is_write=item.get("is_write", False),
        always_include=item.get("always_include", False),
        keywords=tuple(item.get("keywords", ())),
        sample_queries=tuple(item.get("sample_queries", ())),
    )
    for item in CORE_TOOL_DEFINITIONS
    if item["tool_name"] != "search_knowledge_base"
)


async def rank_fastprint_tools(query: str, eligible: tuple[str, ...]) -> list[str]:
    registry = get_tool_registry_service(tool_definitions=CORE_TOOL_DEFINITIONS)
    results = await registry.search_tools_hybrid(query, top_k=max(len(eligible), len(FASTPRINT_TOOLS), 1))
    allowed = set(eligible)
    return [row["tool_name"] for row in results if row.get("tool_name") in allowed]
