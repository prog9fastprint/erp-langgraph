"""Registry for independently configured agent plugins."""

from app.framework.spec import AgentSpec


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    def register(self, spec: AgentSpec) -> None:
        if spec.agent_id in self._agents:
            raise ValueError(f"Agent already registered: {spec.agent_id}")
        tools = spec.resolve_tools()
        connector_names = {tool.connector for tool in tools if tool.connector is not None}
        supported = {name: set(spec.connectors[name].get_supported_tools()) for name in connector_names}
        for tool in tools:
            advertised = supported.get(tool.connector)
            if advertised and spec.tool_provider is None and tool.name not in advertised:
                raise ValueError(f"Connector {tool.connector} does not support tool {tool.name}")
        self._agents[spec.agent_id] = spec

    def get(self, agent_id: str) -> AgentSpec:
        return self._agents[agent_id]

    def list_agents(self) -> tuple[str, ...]:
        return tuple(self._agents)

    def clear(self) -> None:
        self._agents.clear()


_registry = AgentRegistry()


def get_agent_registry() -> AgentRegistry:
    return _registry
