import unittest
from unittest.mock import AsyncMock, Mock

from pydantic import BaseModel

from app.framework.connectors.registry import AgentConnectorRegistry
from app.framework.rag import KnowledgeSearch
from app.framework.spec import AgentSpec, ToolDefinition
from app.framework.tool_registry import ScopedToolRetriever, to_tool_schema


class Params(BaseModel):
    value: str | None = None


class FrameworkToolsTests(unittest.IsolatedAsyncioTestCase):
    def test_protected_read_requires_matching_role(self):
        public = ToolDefinition("stock", "Inventory", Params)
        protected = ToolDefinition("bank", "Bank", Params, required_permission="accounting.view_bank")
        write = ToolDefinition("write", "Create order", Params, is_write=True)
        retriever = ScopedToolRetriever(AgentSpec("demo", "Demo", (public, protected, write)))

        for roles, can_read_bank in (
            (None, False),
            ((), False),
            (("sales.view_orders",), False),
            (("accounting.view_bank",), True),
            (("admin",), True),
        ):
            with self.subTest(roles=roles):
                self.assertTrue(retriever.eligible(public, roles))
                self.assertEqual(retriever.eligible(protected, roles), can_read_bank)
                self.assertFalse(retriever.eligible(write, roles))

    async def test_scoped_ranker_cannot_add_restricted_or_write_tools(self):
        ranker = AsyncMock(return_value=["admin_only", "write", "orders"])
        tools = (
            ToolDefinition("stock", "Inventory", Params, always_include=True),
            ToolDefinition("orders", "Sales orders", Params),
            ToolDefinition("admin_only", "Admin", Params, required_permission="admin"),
            ToolDefinition("write", "Create order", Params, is_write=True),
        )
        spec = AgentSpec("demo", "Demo", tools, rank_tools=ranker,
                         dynamic_tool_retrieval_threshold=1, tool_retrieval_top_k=1)
        retriever = ScopedToolRetriever(spec)
        self.assertEqual(await retriever.select("orders", ()), ["stock", "orders"])
        ranker.assert_awaited_once_with("orders", ("stock", "orders"))
        self.assertEqual(to_tool_schema(tools[0])["function"]["parameters"]["properties"]["value"]["type"], "string")

    async def test_keyword_fallback_and_pins(self):
        tools = (
            ToolDefinition("stock", "Inventory", Params),
            ToolDefinition("orders", "Sales orders", Params, sample_queries=("penjualan",)),
        )
        small = ScopedToolRetriever(AgentSpec("demo", "Demo", tools))
        self.assertEqual(await small.select("penjualan"), ["stock", "orders"])
        large = ScopedToolRetriever(AgentSpec("demo", "Demo", tools, pinned_tools=("stock",),
                                             dynamic_tool_retrieval_threshold=1, tool_retrieval_top_k=1))
        self.assertEqual(await large.select("penjualan"), ["stock", "orders"])

    async def test_knowledge_search_rejects_invalid_company_grants_before_reading(self):
        connector = Mock(execute_tool=AsyncMock(return_value={"results": []}))
        registry = AgentConnectorRegistry(AgentSpec("demo", "Demo", connectors={"docs": connector}))
        vector = Mock(search_knowledge=AsyncMock(return_value=[]))
        search = KnowledgeSearch(registry, "docs", vector)

        for context in (
            {"company_id": 1},
            {"company_id": 1, "authorized_company_ids": None},
            {"company_id": 1, "authorized_company_ids": []},
            {"company_id": 1, "authorized_company_ids": [2]},
            {"company_id": 1, "authorized_company_ids": 1},
            {"company_id": 1, "authorized_company_ids": [True]},
            {"company_id": 1, "authorized_company_ids": [1, "2"]},
            {"company_id": 1, "authorized_company_ids": [1, 0]},
            {"company_id": 1, "authorized_company_ids": {1: True}},
            {"company_id": 1, "authorized_company_ids": bytes([1])},
            {"company_id": 0, "authorized_company_ids": [1]},
            {"company_id": -1, "authorized_company_ids": [1]},
            {"company_id": True, "authorized_company_ids": [1]},
        ):
            with self.subTest(context=context):
                self.assertIn("error", await search.execute({"query": "manual"}, context))

        vector.search_knowledge.assert_not_awaited()
        connector.execute_tool.assert_not_awaited()

    async def test_connector_dispatch_and_scoped_rag_fallback(self):
        connector = Mock(execute_tool=AsyncMock(return_value={"results": ["document"]}))
        registry = AgentConnectorRegistry(AgentSpec("demo", "Demo", connectors={"docs": connector}))
        vector = Mock(search_knowledge=AsyncMock(return_value=[]))
        search = KnowledgeSearch(registry, "docs", vector)
        rejected = await search.execute({"query": "manual"}, {"company_id": 2, "authorized_company_ids": [1]})
        self.assertIn("error", rejected)
        vector.search_knowledge.assert_not_awaited()
        context = {"company_id": 1, "authorized_company_ids": [1]}
        self.assertEqual(await search.execute({"query": "manual"}, context), {"results": ["document"]})
        vector.search_knowledge.assert_awaited_once_with(query="manual", top_k=3, category=None, company_id=1)
        connector.execute_tool.assert_awaited_once_with("search_knowledge_base", {"query": "manual", "top_k": 3}, context)
