"""Wire production plugins into the gateway."""

from app.agents import register_default_agents
from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
from app.services.tool_registry_service import get_tool_registry_service

__all__ = ["register_default_agents", "initialize_default_tool_catalog"]


async def initialize_default_tool_catalog() -> None:
    registry = get_tool_registry_service(tool_definitions=BUNDLED_TOOL_DEFINITIONS)
    await registry.initialize_catalog(force_update=False)
