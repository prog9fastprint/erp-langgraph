import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.connectors.base import BaseSystemConnector
from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.spec import AgentSpec, PostToolResult, PreRunResult, ToolDefinition


class SearchParams(BaseModel):
    key: str


class HelpdeskConnector(BaseSystemConnector):
    def __init__(self):
        super().__init__("helpdesk", "demo")
        self.calls = []
        self.parallel = asyncio.Event()
        self.wait_for_parallel = False

    async def execute_tool(self, tool_name, params, context=None):
        self.calls.append((tool_name, params))
        if len(self.calls) == 2:
            self.parallel.set()
        if self.wait_for_parallel:
            await asyncio.wait_for(self.parallel.wait(), timeout=1)
        return {"rows": [{"key": params["key"], "status": "open"}]}

    async def discover_tools(self, context=None):
        return [{"name": name} for name in self.get_supported_tools()]

    def get_supported_tools(self):
        return ["lookup_ticket", "lookup_asset", "close_ticket"]


async def pre_hook(query, user_context, session_context):
    return PreRunResult(prompt_context="Demo IT helpdesk", ui_metadata={"workspace": "demo"})


async def post_hook(query, tool, args, result, user_context, session_context):
    return PostToolResult(ui_metadata={"entity_links": [{"kind": tool.name, "key": args["key"]}]})


def _call(name, key):
    return {"name": name, "id": f"call_{name}", "args": {"key": key}}


class ReferenceAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.connector = HelpdeskConnector()
        self.spec = AgentSpec(
            "it_helpdesk_demo", "Answer IT helpdesk questions.",
            (
                ToolDefinition("lookup_ticket", "Read a ticket", SearchParams, "helpdesk"),
                ToolDefinition("lookup_asset", "Read an asset", SearchParams, "helpdesk"),
                ToolDefinition("close_ticket", "Close a ticket", SearchParams, "helpdesk", is_write=True),
            ),
            {"helpdesk": self.connector},
            pre_run_hooks=(pre_hook,), post_tool_hooks=(post_hook,),
        )
        self.model = Mock(ainvoke=AsyncMock())
        self.factory = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))

    async def test_single_tool_and_blocked_write(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_call("lookup_ticket", "IT-10"), _call("close_ticket", "IT-10")]),
            AIMessage(content="Ticket IT-10 is open."),
        ]
        response = await arun_agent(self.spec, "Read ticket")
        self.assertEqual(self.connector.calls, [("lookup_ticket", {"key": "IT-10"})])
        self.assertEqual(response["workspace"], "demo")
        self.assertEqual(response["entity_links"], [{"kind": "lookup_ticket", "key": "IT-10"}])

    async def test_parallel_tools_and_sse(self):
        self.connector.wait_for_parallel = True
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_call("lookup_ticket", "IT-10"), _call("lookup_asset", "PC-1")]),
            AIMessage(content="I found both records."),
        ]
        events = [event async for event in astream_agent_events(self.spec, "Read ticket and asset")]
        self.assertTrue(self.connector.parallel.is_set())
        self.assertEqual([name for name, _ in events if name.startswith("tool_")].count("tool_end"), 2)
        self.assertEqual(events[-1][0], "complete")
        self.assertEqual(len(events[-1][1]["entity_links"]), 2)
