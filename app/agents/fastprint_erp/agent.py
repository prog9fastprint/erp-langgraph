"""Composition root for the FastPrint ERP agent."""

from app.agents.fastprint_erp.catalog_provider import DynamicToolCatalogProvider
from app.agents.fastprint_erp.connector import FastPrintConnectorV2
from app.agents.fastprint_erp.hooks import (
    attachment_hook_for,
    fastprint_branch_scope_pre_hook,
    fastprint_erp_preflight_hook,
    fastprint_post_tool_hook,
    fastprint_production_pre_hook,
    sanitize_fastprint_followups,
)
from app.agents.fastprint_erp.prompts import FASTPRINT_SYSTEM_PROMPT
from app.agents.fastprint_erp.sources import collect_fastprint_sources
from app.agents.fastprint_erp.tools import FASTPRINT_TOOLS, rank_fastprint_tools
from app.core.config import settings
from app.framework.spec import AgentSpec


def build_fastprint_agent(
    *,
    enable_rag: bool | None = None,
    tool_provider: DynamicToolCatalogProvider | None = None,
) -> AgentSpec:
    resolved_provider = tool_provider
    if resolved_provider is None and settings.TOOL_CATALOG_DISCOVERY_ENABLED:
        resolved_provider = DynamicToolCatalogProvider()
    connector = FastPrintConnectorV2(tool_provider=resolved_provider)
    return AgentSpec(
        agent_id="fastprint_erp",
        system_prompt=FASTPRINT_SYSTEM_PROMPT,
        tools=FASTPRINT_TOOLS,
        tool_provider=resolved_provider,
        connectors={"fastprint_erp": connector},
        preflight_hooks=(fastprint_erp_preflight_hook,),
        pre_run_hooks=(fastprint_branch_scope_pre_hook, fastprint_production_pre_hook, attachment_hook_for(connector)),
        post_tool_hooks=(fastprint_post_tool_hook,),
        enable_rag=bool(settings.ENABLE_RAG) if enable_rag is None else enable_rag,
        rag_fallback_connector="fastprint_erp",
        dynamic_tool_retrieval_threshold=15,
        tool_retrieval_top_k=10,
        max_tool_iterations=3,
        rank_tools=rank_fastprint_tools,
        sanitize_followups=sanitize_fastprint_followups,
        collect_sources=collect_fastprint_sources,
    )
