"""Tests for framework JSON-Schema tools, tool_provider snapshots, and scoped usage_guidance."""

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, SystemMessage

from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import arun_agent
from app.framework.json_schema_validator import JsonSchemaValidationError
from app.framework.registry import AgentRegistry
from app.framework.spec import AgentSpec, ToolDefinition
from app.framework.tool_registry import to_tool_schema


class _FakeProvider:
    def __init__(self, version: str, tools: tuple[ToolDefinition, ...]):
        self.version = version
        self.tools = tools

    def get_tools(self) -> tuple[ToolDefinition, ...]:
        return self.tools

    def get_tools_snapshot(self) -> tuple[str, tuple[ToolDefinition, ...]]:
        return (self.version, self.tools)


class _RecordingConnector:
    def __init__(self):
        self.calls = []

    def get_supported_tools(self):
        return []

    async def execute_tool(self, tool_name: str, params: dict, context: dict | None = None) -> dict:
        self.calls.append((tool_name, params, context or {}))
        return {"rows": [{"id": 1}], "total_count": 1}


class _BoundFakeModel:
    def __init__(self, parent, schemas):
        self.parent = parent
        self.schemas = schemas

    async def ainvoke(self, messages):
        self.parent.prompts.append(messages[0].content if isinstance(messages[0], SystemMessage) else "")
        self.parent.bound_schemas.append([s["function"]["name"] for s in self.schemas])
        if self.parent.on_invoke:
            self.parent.on_invoke()
        idx = self.parent.calls
        self.parent.calls += 1
        return self.parent.responses[idx]


class _FakeModelFactory:
    def __init__(self, responses, on_invoke=None):
        self.responses = list(responses)
        self.calls = 0
        self.prompts = []
        self.bound_schemas = []
        self.on_invoke = on_invoke

    def __call__(self, schemas, **_kwargs):
        return _BoundFakeModel(self, schemas)


class FrameworkDynamicToolsTests(unittest.IsolatedAsyncioTestCase):
    def test_tool_definition_supports_json_schema_and_requires_one_schema(self):
        with self.assertRaises(ValueError):
            ToolDefinition(name="bad", description="Missing schema")

        tool = ToolDefinition(
            name="get_po_three_way_match",
            description="3-way PO check",
            connector="erp",
            domain="purchase",
            json_schema={
                "type": "object",
                "properties": {
                    "order_ref": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "default": 20},
                },
                "required": ["order_ref"],
            },
            usage_guidance="Set discrepancy_only=true when asked for mismatches.",
            capabilities={"paginated_list_key": "orders"},
        )
        schema = to_tool_schema(tool)
        self.assertEqual(schema["function"]["name"], "get_po_three_way_match")
        self.assertEqual(schema["function"]["parameters"]["required"], ["order_ref"])
        self.assertEqual(
            tool.validate_args({"order_ref": "PO/1", "limit": None}),
            {"order_ref": "PO/1", "limit": 20},
        )
        with self.assertRaises(JsonSchemaValidationError) as exc:
            tool.validate_args({"limit": 0})
        self.assertEqual(exc.exception.fields, ("limit", "order_ref"))

    async def test_runner_captures_immutable_snapshot_injects_scoped_guidance_and_validates_json_args(self):
        schema_a = {
            "type": "object",
            "properties": {"order_ref": {"type": "string"}},
            "required": ["order_ref"],
        }
        schema_b = {
            "type": "object",
            "properties": {"sku": {"type": "string"}},
            "required": ["sku"],
        }
        tool_a = ToolDefinition(
            name="tool_a",
            description="Purchase order tool",
            connector="erp",
            domain="purchase",
            json_schema=schema_a,
            keywords=("purchase", "po"),
            usage_guidance="Use order_ref for tool_a." + ("x" * 450),
            capabilities={"paginated_list_key": "orders"},
        )
        tool_b = ToolDefinition(
            name="tool_b",
            description="Unrelated inventory tool",
            connector="erp",
            domain="inventory",
            json_schema=schema_b,
            keywords=("stok",),
            usage_guidance="SECRET_UNSELECTED_GUIDANCE",
        )
        provider = _FakeProvider("v1", (tool_a, tool_b))
        connector = _RecordingConnector()
        spec = AgentSpec(
            agent_id="dyn_agent",
            system_prompt="Base prompt.",
            connectors={"erp": connector},
            tool_provider=provider,
            dynamic_tool_retrieval_threshold=1,
            tool_retrieval_top_k=1,
            allow_unscoped_access=True,
        )
        registry = AgentRegistry()
        registry.register(spec)
        self.assertIs(registry.get("dyn_agent"), spec)

        # Swap provider mid-turn right when LLM runs: execute_tools must still see v1's tool_a!
        def swap_mid_turn():
            provider.version = "v2"
            provider.tools = (tool_b,)

        responses = [
            AIMessage(content="", tool_calls=[{"name": "tool_a", "args": {}, "id": "c1", "type": "tool_call"}]),
            AIMessage(content="", tool_calls=[{"name": "tool_a", "args": {"order_ref": "PO/99"}, "id": "c2", "type": "tool_call"}]),
            AIMessage(content="Done PO/99"),
        ]
        factory = _FakeModelFactory(responses, on_invoke=swap_mid_turn)
        checkpointer = CheckpointerFactory("unused", test_runtime=True)
        await checkpointer.startup()
        self.addAsyncCleanup(checkpointer.shutdown)
        with patch("app.framework.graph.engine.get_bound_chat_model", factory):
            result = await arun_agent(
                spec=spec,
                query="cek purchase po",
                user_context={"company_id": 1},
                checkpointer=checkpointer,
            )

        self.assertEqual(result["final_answer"], "Done PO/99")
        # Only tool_a was selected (top_k=1), so only tool_a guidance appears and is capped at 400 chars
        self.assertIn("tool_a: Use order_ref for tool_a.", factory.prompts[0])
        self.assertNotIn("SECRET_UNSELECTED_GUIDANCE", factory.prompts[0])
        guided_line = next(line for line in factory.prompts[0].splitlines() if line.startswith("- tool_a: "))
        self.assertLessEqual(len(guided_line.removeprefix("- tool_a: ")), 400)
        # First invalid call failed validation; second call executed despite mid-turn provider swap
        self.assertEqual(len(connector.calls), 1)
        self.assertEqual(connector.calls[0][0], "tool_a")
        self.assertEqual(connector.calls[0][1], {"order_ref": "PO/99"})
        self.assertEqual(connector.calls[0][2].get("_tool_domain"), "purchase")
        self.assertEqual(connector.calls[0][2].get("_tool_capabilities"), {"paginated_list_key": "orders"})
