import unittest
from unittest.mock import Mock

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.state import create_core_initial_state
from app.framework.registry import AgentRegistry
from app.framework.spec import AgentSpec, ToolDefinition


class FrameworkContractsTests(unittest.IsolatedAsyncioTestCase):
    def test_spec_validates_connector_and_pinned_tool_references(self):
        lookup = ToolDefinition("lookup", "Lookup", BaseModel, connector="records")
        with self.assertRaisesRegex(ValueError, "lookup.*records"):
            AgentSpec("demo", "Demo", (lookup,))
        with self.assertRaisesRegex(ValueError, "missing_docs"):
            AgentSpec("demo", "Demo", enable_rag=True, rag_fallback_connector="missing_docs")
        with self.assertRaisesRegex(ValueError, "search_knowledge_base"):
            AgentSpec("demo", "Demo", pinned_tools=("search_knowledge_base",))
        with self.assertRaisesRegex(ValueError, "unknown"):
            AgentSpec("demo", "Demo", enable_rag=True, pinned_tools=("unknown",))

        connector = Mock(get_supported_tools=Mock(return_value=["lookup"]))
        spec = AgentSpec(
            "demo", "Demo", (lookup,), {"records": connector},
            enable_rag=True, pinned_tools=("lookup", "search_knowledge_base"),
        )
        registry = AgentRegistry()
        registry.register(spec)
        self.assertIs(registry.get("demo"), spec)

    def test_registry_checks_advertised_tool_support(self):
        lookup = ToolDefinition("lookup", "Lookup", BaseModel, connector="records")
        registry = AgentRegistry()
        connector = Mock(get_supported_tools=Mock(return_value=["other"]))
        spec = AgentSpec("demo", "Demo", (lookup,), {"records": connector})
        with self.assertRaisesRegex(ValueError, "records.*lookup"):
            registry.register(spec)
        self.assertEqual(registry.list_agents(), ())

        connector.get_supported_tools.return_value = []
        registry.register(spec)
        self.assertIs(registry.get("demo"), spec)

    def test_agent_registry(self):
        registry = AgentRegistry()
        spec = AgentSpec("example", "Help with example tasks")
        registry.register(spec)
        self.assertIs(registry.get("example"), spec)
        self.assertEqual(registry.list_agents(), ("example",))
        with self.assertRaises(ValueError):
            registry.register(spec)
        registry.clear()
        with self.assertRaises(KeyError):
            registry.get("example")

    def test_state_owns_its_inputs(self):
        session = {"company_ids": [1]}
        state = create_core_initial_state("example", [HumanMessage("Hi")], session_context=session)
        session["company_ids"].append(2)
        self.assertEqual(state["session_context"], {"company_ids": [1]})
        self.assertEqual(len(state), 8)

    async def test_memory_saver_cleans_ephemeral_and_old_threads(self):
        factory = CheckpointerFactory("unused", test_runtime=True, max_threads=1)
        saver = await factory.startup()
        self.assertIsInstance(saver, MemorySaver)
        for name in ("old", "latest", "temporary"):
            async with factory.thread(name, ephemeral=name == "temporary") as active:
                self.assertIs(active, saver)
                saver.storage[name][""]
        self.assertEqual(set(saver.storage), {"latest"})
        await factory.shutdown()
        self.assertIsNot(await factory.startup(), saver)
        await factory.shutdown()
