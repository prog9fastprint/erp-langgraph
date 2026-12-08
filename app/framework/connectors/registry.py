"""Connector dispatch using an agent's allowlist."""

from app.framework.spec import AgentSpec, ToolDefinition


class AgentConnectorRegistry:
    def __init__(self, spec: AgentSpec):
        self._connectors = dict(spec.connectors)

    async def execute_tool(self, tool: ToolDefinition, params: dict, context: dict) -> dict:
        if not tool.connector:
            raise ValueError(f"No connector assigned to {tool.name}")
        exec_context = dict(context)
        if tool.domain and "_tool_domain" not in exec_context:
            exec_context["_tool_domain"] = tool.domain
        if tool.capabilities and "_tool_capabilities" not in exec_context:
            exec_context["_tool_capabilities"] = tool.capabilities
        return await self.execute_on(tool.connector, tool.name, params, exec_context)

    async def execute_on(self, connector: str, name: str, params: dict, context: dict) -> dict:
        return await self._connectors[connector].execute_tool(name, params, context)
