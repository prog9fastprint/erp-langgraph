"""Connector dispatch using an agent's allowlist."""

from app.framework.spec import AgentSpec, ToolDefinition


class AgentConnectorRegistry:
    def __init__(self, spec: AgentSpec):
        self._connectors = dict(spec.connectors)

    async def execute_tool(self, tool: ToolDefinition, params: dict, context: dict) -> dict:
        if not tool.connector:
            raise ValueError(f"No connector assigned to {tool.name}")
        return await self.execute_on(tool.connector, tool.name, params, context)

    async def execute_on(self, connector: str, name: str, params: dict, context: dict) -> dict:
        return await self._connectors[connector].execute_tool(name, params, context)
