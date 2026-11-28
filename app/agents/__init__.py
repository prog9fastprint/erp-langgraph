"""Production agent plugins."""

from app.agents.fastprint_erp.agent import build_fastprint_agent
from app.framework.registry import AgentRegistry, get_agent_registry


def register_default_agents(registry: AgentRegistry | None = None) -> AgentRegistry:
    registry = registry if registry is not None else get_agent_registry()
    if "fastprint_erp" not in registry.list_agents():
        registry.register(build_fastprint_agent())
    return registry
