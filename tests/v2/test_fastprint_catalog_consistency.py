"""Guard the declarations used by FastPrint tool selection and dispatch."""

import unittest
from dataclasses import replace

from app.agents.fastprint_erp.agent import build_fastprint_agent
from app.agents.fastprint_erp.catalog import CORE_TOOL_DEFINITIONS
from app.agents.fastprint_erp.catalog import TOOL_DOMAIN_MAP
from app.agents.fastprint_erp.tools import FASTPRINT_TOOLS
from app.framework.registry import AgentRegistry
from app.framework.spec import KNOWLEDGE_TOOL_NAME
from app.framework.tool_registry import ScopedToolRetriever, to_tool_schema
from app.services.tool_registry_service import ToolRegistryService


class FastPrintCatalogTests(unittest.IsolatedAsyncioTestCase):
    async def test_inventory_velocity_and_transfer_terms_retrieve_in_lexical_top_ten(self):
        spec = build_fastprint_agent(enable_rag=False)
        self.addAsyncCleanup(spec.connectors["fastprint_erp"].aclose)
        retriever = ScopedToolRetriever(replace(
            spec,
            rank_tools=None,
            dynamic_tool_retrieval_threshold=0,
            tool_retrieval_top_k=10,
        ))
        cases = (
            ("stok kritis", "get_inventory_velocity_forecast"),
            ("pengisian stok", "get_inventory_velocity_forecast"),
            ("penjualan turun", "get_inventory_velocity_forecast"),
            ("stok tinggi", "get_inventory_velocity_forecast"),
            ("tidak bergerak", "get_inventory_velocity_forecast"),
            ("promo", "get_inventory_velocity_forecast"),
            ("selisih qty", "get_transfers"),
            ("kirim dan terima", "get_transfers"),
            ("antarcabang", "get_transfers"),
            ("belum diterima", "get_transfers"),
        )

        for query, expected in cases:
            with self.subTest(query=query):
                selected = await retriever.select(query, roles=("admin",))
                self.assertIn(expected, selected[:10], f"{query!r} ranked {selected[:10]}")

    async def test_catalog_matches_agent_domain_map_and_connector(self):
        spec = build_fastprint_agent()
        connector = spec.connectors["fastprint_erp"]
        self.addAsyncCleanup(connector.aclose)
        registry = AgentRegistry()
        registry.register(spec)

        catalog = {definition["tool_name"]: definition for definition in CORE_TOOL_DEFINITIONS}
        self.assertGreater(len(CORE_TOOL_DEFINITIONS), 0)
        self.assertEqual(len(catalog), len(CORE_TOOL_DEFINITIONS))
        self.assertNotIn("fetch_vendor_invoices", catalog)
        self.assertEqual(set(catalog), {tool.name for tool in FASTPRINT_TOOLS})
        domains = {
            name: domain for name, domain in TOOL_DOMAIN_MAP.items()
            if domain in {"accounting", "inventory", "sales", "purchase", "fastpos", "marketplace"}
            and not name.startswith(("odoo_", "talenta_"))
        }
        self.assertEqual(domains, {name: definition["domain"] for name, definition in catalog.items()})
        self.assertEqual(set(connector.get_supported_tools()), {*catalog, KNOWLEDGE_TOOL_NAME})
        for tool in FASTPRINT_TOOLS:
            with self.subTest(tool=tool.name):
                definition = catalog[tool.name]
                self.assertIs(tool.schema, definition["schema_cls"])
                self.assertEqual(tool.domain, definition["domain"])
                self.assertEqual(tool.required_permission, definition["required_permission"])
                self.assertEqual(tool.is_write, definition["is_write"])
                function = to_tool_schema(tool)["function"]
                self.assertEqual(function["name"], tool.name)
                self.assertEqual(function["parameters"]["type"], "object")

    def test_registry_uses_injected_definitions_including_an_empty_catalog(self):
        self.assertIsNone(ToolRegistryService(tool_definitions=[]).get_tool_by_name("get_stock_level"))
        definition = {"tool_name": "lookup", "domain": "demo", "description": "Lookup"}
        service = ToolRegistryService(tool_definitions=[definition])
        self.assertEqual(service.get_tool_by_name("lookup")["domain"], "demo")
        self.assertIsNone(service.get_tool_by_name("get_stock_level"))
