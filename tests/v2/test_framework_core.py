import ast
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.spec import AgentSpec, PostToolResult, PreRunResult, ToolDefinition


class Lookup(BaseModel):
    value: int = 1


def call(name, call_id="one", **args):
    return {"name": name, "id": call_id, "args": args}


class FrameworkCoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.connector = Mock(execute_tool=AsyncMock(return_value={"rows": [{"value": 12}], "user_token": "secret"}))
        self.tools = (
            ToolDefinition("lookup", "Read a value", Lookup, "demo"),
            ToolDefinition("change", "Write a value", Lookup, "demo", is_write=True),
        )
        self.model = Mock(ainvoke=AsyncMock())
        self.factory = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))

    def spec(self, **kwargs):
        return AgentSpec("demo", "Help with reports", self.tools, {"demo": self.connector}, **kwargs)

    async def test_deduplication_loop_guard_and_sse(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("lookup", value=1), call("lookup", "two"), call("change", "three")]),
            AIMessage(content="Done!\n```json:followups\n[{\"label\":\"More\",\"query\":\"More details\"}]\n```"),
        ]
        events = [item async for item in astream_agent_events(self.spec(max_tool_iterations=1), "Read")]
        self.connector.execute_tool.assert_awaited_once_with("lookup", {"value": 1}, {"query": "Read"})
        self.assertEqual(self.factory.call_args.args[0], [])
        names = [name for name, _ in events]
        self.assertEqual(names.count("tool_start"), 1)
        self.assertEqual(names.count("tool_end"), 1)
        self.assertIn("step", names)
        self.assertEqual("".join(data["content"] for name, data in events if name == "token"), "Done!")
        self.assertEqual(events[-1][1]["suggested_followups"][0]["label"], "More")
        tool_messages = self.model.ainvoke.await_args.args[0][3:]
        self.assertEqual(len(tool_messages), 3)
        self.assertNotIn("secret", str(tool_messages))

    async def test_pre_hook_short_circuit(self):
        pre = AsyncMock(return_value=PreRunResult(
            short_circuit_answer="Ready", ui_metadata={"needs_clarification": True},
        ))
        result = await arun_agent(self.spec(pre_run_hooks=(pre,)), "Inspect")
        self.assertEqual(result["final_answer"], "Ready")
        self.assertTrue(result["needs_clarification"])
        self.factory.assert_not_called()

    async def test_hybrid_tool_answer(self):
        self.model.ainvoke.return_value = AIMessage(content="", tool_calls=[call("lookup")])
        hook = AsyncMock(return_value=PostToolResult(deterministic_answer="Value is 12"))
        result = await arun_agent(self.spec(post_tool_hooks=(hook,)), "Value")
        self.assertEqual(result["final_answer"], "Value is 12")
        self.model.ainvoke.assert_awaited_once()

    async def test_failed_approval_prevents_dispatch(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("change")]), AIMessage(content=" "),
        ]
        approval = AsyncMock(return_value=False)
        result = await arun_agent(self.spec(approval_hook=approval), "Change")
        self.assertTrue(result["final_answer"].strip())
        approval.assert_awaited_once()
        self.connector.execute_tool.assert_not_awaited()

    async def test_hydration_and_thread_isolation(self):
        self.model.ainvoke.return_value = AIMessage(content="Response")
        spec = self.spec()
        await arun_agent(spec, "First", thread_id="core-test", user_context={"user_token": "one"},
                         history=[{"role": "user", "content": "Earlier"}])
        await arun_agent(spec, "Follow up", thread_id="core-test", user_context={"user_token": "one"})
        first = self.model.ainvoke.await_args.args[0]
        self.assertEqual([msg.content for msg in first[1:]], ["Earlier", "First", "Response", "Follow up"])
        await arun_agent(spec, "Second user", thread_id="core-test", user_context={"user_token": "two"})
        second = self.model.ainvoke.await_args.args[0]
        self.assertEqual([msg.content for msg in second[1:]], ["Second user"])

    async def test_excluded_tools_and_parallel_valid_beats_empty(self):
        pre = AsyncMock(return_value=PreRunResult(excluded_tools=("lookup",)))
        self.model.ainvoke.return_value = AIMessage(content="Only text")
        await arun_agent(self.spec(pre_run_hooks=(pre,)), "Check")
        self.assertEqual(self.factory.call_args.args[0], [])

        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("lookup", "a", value=1), call("lookup", "b", value=2)]),
            AIMessage(content="Combined"),
        ]
        post = AsyncMock(side_effect=[
            PostToolResult(ui_metadata={"verification_status": "VALID"}),
            PostToolResult(ui_metadata={"verification_status": "EMPTY"}),
        ])
        result = await arun_agent(self.spec(post_tool_hooks=(post,)), "Both")
        self.assertEqual(result["verification_status"], "VALID")

    def test_framework_does_not_import_fastprint(self):
        forbidden = ("app.agents", "app.core.branches", "app.services.django_client", "app.schemas.tools", "app.graph")
        root = Path(__file__).resolve().parents[2] / "app" / "framework"
        for path in root.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in imports:
                    self.assertFalse(any(name == item or name.startswith(f"{item}.") for item in forbidden),
                                     f"{path}:{node.lineno}: {name}")

    def test_fastprint_plugin_does_not_import_legacy_graph(self):
        root = Path(__file__).resolve().parents[2] / "app" / "agents" / "fastprint_erp"
        for path in root.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in imports:
                    self.assertFalse(name == "app.graph" or name.startswith("app.graph."),
                                     f"{path}:{node.lineno}: {name}")
