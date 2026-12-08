"""Phase 4 parity tests: bundled ERP manifest snapshot, capability parity, and ranking gates."""

import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.agents.fastprint_erp.branches import get_tool_erp_menu
from app.agents.fastprint_erp.catalog_provider import DynamicToolCatalogProvider
from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
from app.services.tool_registry_service import ToolRegistryService
from scripts.eval_tool_ranking import _load_manifest_eval_inputs, evaluate_ranker

_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "data" / "fallback_tool_manifest.json"
_EXPECTED_PROTECTED_PERMISSIONS = {
    "get_balance_sheet": "accounting.view_financial_reports",
    "get_bank_reconciliation_summary": "accounting.view_bank",
    "get_general_ledger": "accounting.view_ledger",
    "get_journal_entries": "accounting.view_ledger",
    "get_profit_and_loss": "accounting.view_financial_reports",
    "get_vendor_bills": "accounting.view_bills",
    "reconcile_bank_statement": "accounting.view_bank",
    "get_scrap_records": "inventory.manage_scrap",
    "get_stock_adjustments": "inventory.manage_adjustments",
    "get_stock_history": "inventory.view_moves",
    "get_transfers": "inventory.view_transfers",
}


class Phase4ManifestParityTests(unittest.IsolatedAsyncioTestCase):
    async def test_bundled_manifest_has_zero_quarantine_and_complete_contracts(self):
        payload = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        provider = DynamicToolCatalogProvider(
            tool_registry_service=ToolRegistryService(tool_definitions=[]),
        )
        summary = await provider._apply_manifest_data(
            payload, sync_db=False, persist_lkg=False, state_label="synced",
        )
        self.assertEqual(summary["tools_count"], len(BUNDLED_TOOL_DEFINITIONS))
        self.assertEqual(summary["quarantined_count"], 0)
        self.assertEqual(provider.status()["quarantined_tools"], {})

        manifest_tools = {tool.name: tool for tool in provider.get_tools()}
        self.assertGreaterEqual(len(manifest_tools), 46)
        for name, tool in manifest_tools.items():
            caps = tool.capabilities
            with self.subTest(tool=name):
                self.assertEqual(tool.required_permission, _EXPECTED_PROTECTED_PERMISSIONS.get(name))
                self.assertFalse(tool.is_write)
                self.assertTrue(tool.keywords, f"{name} missing keywords")
                self.assertTrue(tool.sample_queries, f"{name} missing sample_queries")
                self.assertTrue(tool.negative_hints, f"{name} missing negative_hints")
                self.assertTrue(tool.usage_guidance, f"{name} missing usage_guidance")
                self.assertLessEqual(len(tool.usage_guidance), 400)
                if caps.get("erp_menu"):
                    self.assertEqual(get_tool_erp_menu(name, {}), caps["erp_menu"])
                if tool.domain == "marketplace":
                    self.assertEqual(caps.get("multi_company_mode"), "native")

    async def test_cold_start_outage_falls_back_to_bundled_manifest(self):
        async def failing_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("ERP unreachable")

        mock_vec = MagicMock()
        mock_vec.get_pool = AsyncMock(return_value=None)
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
        self.addAsyncCleanup(http_client.aclose)

        provider = DynamicToolCatalogProvider(
            erp_base_url="http://erp.local",
            service_key="svc-secret",
            tool_registry_service=ToolRegistryService(vector_service=mock_vec, tool_definitions=[]),
            http_client=http_client,
        )
        res = await provider.sync_once()
        self.assertEqual(res["status"], "stale")
        self.assertEqual(res["tools_count"], len(BUNDLED_TOOL_DEFINITIONS))
        self.assertIsNotNone(provider.get_tool("get_sales_summary"))

    async def test_manifest_ranking_parity_meets_phase4_gate(self):
        manifest_tools, rank_manifest = await _load_manifest_eval_inputs(str(_MANIFEST_PATH))
        lexical = await evaluate_ranker("lexical", tools=manifest_tools)
        hybrid = await evaluate_ranker("hybrid", tools=manifest_tools, rank_tools=rank_manifest)

        self.assertEqual(lexical["catalog_size"], len(BUNDLED_TOOL_DEFINITIONS))
        self.assertEqual(lexical["recall_at_k"], 1.0)
        self.assertGreaterEqual(lexical["mrr"], 0.90)
        self.assertEqual(lexical["misses"], [])

        self.assertEqual(hybrid["catalog_size"], len(BUNDLED_TOOL_DEFINITIONS))
        self.assertEqual(hybrid["recall_at_k"], 1.0)
        self.assertGreaterEqual(hybrid["mrr"], 0.90)
        self.assertEqual(hybrid["misses"], [])
