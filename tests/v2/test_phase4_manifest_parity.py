"""Phase 4 parity tests: bundled ERP manifest snapshot, capability parity, and ranking gates."""

import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.agents.fastprint_erp.branches import TOOL_MENU_MAP
from app.agents.fastprint_erp.catalog import CORE_TOOL_DEFINITIONS
from app.agents.fastprint_erp.catalog_provider import DynamicToolCatalogProvider
from app.agents.fastprint_erp.connector import (
    NATIVE_MULTI_TOOLS,
    SALES_PROBE_TOOLS,
    _DOCUMENT_PROBE_TOOLS,
    _PRODUCT_TOOLS,
    _RELATIVE_DATE_TOOLS,
)
from app.agents.fastprint_erp.helpers import _PAGINATED_TABLE_TOOLS_META
from app.services.tool_registry_service import ToolRegistryService
from scripts.eval_tool_ranking import _load_manifest_eval_inputs, evaluate_ranker

_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "data" / "fallback_tool_manifest.json"


class Phase4ManifestParityTests(unittest.IsolatedAsyncioTestCase):
    async def test_bundled_manifest_has_zero_quarantine_and_matches_legacy_capabilities(self):
        payload = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        provider = DynamicToolCatalogProvider(
            overlay_legacy=False,
            tool_registry_service=ToolRegistryService(tool_definitions=[]),
        )
        summary = await provider._apply_manifest_data(
            payload, sync_db=False, persist_lkg=False, state_label="synced",
        )
        self.assertEqual(summary["tools_count"], len(CORE_TOOL_DEFINITIONS))
        self.assertEqual(summary["quarantined_count"], 0)
        self.assertEqual(provider.status()["quarantined_tools"], {})

        legacy_by_name = {item["tool_name"]: item for item in CORE_TOOL_DEFINITIONS}
        manifest_tools = {tool.name: tool for tool in provider.get_tools()}
        self.assertEqual(set(manifest_tools), set(legacy_by_name))

        for name, legacy in legacy_by_name.items():
            tool = manifest_tools[name]
            caps = tool.capabilities
            with self.subTest(tool=name):
                self.assertEqual(tool.domain, legacy["domain"])
                self.assertEqual(tool.required_permission, legacy.get("required_permission"))
                self.assertEqual(tool.is_write, bool(legacy.get("is_write", False)))
                self.assertTrue(tool.keywords, f"{name} missing keywords")
                self.assertTrue(tool.sample_queries, f"{name} missing sample_queries")
                self.assertTrue(tool.negative_hints, f"{name} missing negative_hints")
                self.assertTrue(tool.usage_guidance, f"{name} missing usage_guidance")
                self.assertLessEqual(len(tool.usage_guidance), 400)
                if name in TOOL_MENU_MAP:
                    self.assertEqual(caps.get("erp_menu"), TOOL_MENU_MAP[name])
                if name in _PAGINATED_TABLE_TOOLS_META:
                    self.assertEqual(caps.get("paginated_list_key"), _PAGINATED_TABLE_TOOLS_META[name])
                if name in NATIVE_MULTI_TOOLS or tool.domain == "marketplace":
                    self.assertEqual(caps.get("multi_company_mode"), "native")
                if name in _RELATIVE_DATE_TOOLS:
                    self.assertTrue(caps.get("supports_relative_dates"))
                if name in _DOCUMENT_PROBE_TOOLS:
                    self.assertTrue(caps.get("document_probe"))
                if name in SALES_PROBE_TOOLS:
                    self.assertTrue(caps.get("sales_hq_probe"))
                if name in _PRODUCT_TOOLS:
                    self.assertTrue(caps.get("product_identifier_fields"))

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
            overlay_legacy=False,
            tool_registry_service=ToolRegistryService(vector_service=mock_vec, tool_definitions=[]),
            http_client=http_client,
        )
        res = await provider.sync_once()
        self.assertEqual(res["status"], "stale")
        self.assertEqual(res["tools_count"], len(CORE_TOOL_DEFINITIONS))
        self.assertIsNotNone(provider.get_tool("get_sales_summary"))

    async def test_manifest_ranking_parity_meets_phase4_gate(self):
        manifest_tools, rank_manifest = await _load_manifest_eval_inputs(str(_MANIFEST_PATH))
        lexical = await evaluate_ranker("lexical", tools=manifest_tools)
        hybrid = await evaluate_ranker("hybrid", tools=manifest_tools, rank_tools=rank_manifest)

        self.assertEqual(lexical["catalog_size"], len(CORE_TOOL_DEFINITIONS))
        self.assertEqual(lexical["recall_at_k"], 1.0)
        self.assertGreaterEqual(lexical["mrr"], 0.90)
        self.assertEqual(lexical["misses"], [])

        self.assertEqual(hybrid["catalog_size"], len(CORE_TOOL_DEFINITIONS))
        self.assertEqual(hybrid["recall_at_k"], 1.0)
        self.assertGreaterEqual(hybrid["mrr"], 0.90)
        self.assertEqual(hybrid["misses"], [])
