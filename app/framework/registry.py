"""Registry for independently configured agent plugins."""

from app.framework.spec import AgentSpec


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    def register(self, spec: AgentSpec) -> None:
        if spec.agent_id in self._agents:
            raise ValueError(f"Agent already registered: {spec.agent_id}")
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
