"""Phase 2 PoC tests: DynamicToolCatalogProvider, Hybrid Overlay, quarantine, LKG, and E2E execution."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.fastprint_erp.agent import build_fastprint_agent
from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, resolve_branch_company_id
from app.agents.fastprint_erp.catalog_provider import DynamicToolCatalogProvider
from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
from app.core.config import settings
from app.core.metrics import MetricsRegistry
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import arun_agent
from app.framework.registry import AgentRegistry
from app.framework.tool_registry import ScopedToolRetriever
from app.main import app
from app.services.tool_registry_service import ToolRegistryService


def _pilot_manifest_entries():
    return [
        {
            "name": "get_purchase_orders",
            "domain": "purchase",
            "version": "1.0.0",
            "description": "Daftar purchase order dari manifest ERP.",
            "params_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["open", "all"], "default": "open"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                "required": [],
            },
            "is_write": False,
            "required_permission": None,
            "retrieval": {
                "keywords": ["purchase order", "po", "pembelian"],
                "sample_queries": ["PO apa saja yang belum selesai diterima?"],
                "negative_hints": "Untuk rincian satu PO gunakan get_purchase_order_detail.",
            },
            "usage_guidance": "Default status='open' menampilkan PO yang belum selesai diterima.",
            "capabilities": {
                "multi_company_mode": "fan_out",
                "supports_relative_dates": True,
                "date_fields": ["date_from", "date_to"],
                "document_probe": True,
                "paginated_list_key": "orders",
                "erp_menu": "Purchase > Purchase Orders",
            },
        },
        {
            "name": "get_purchase_order_detail",
            "domain": "purchase",
            "version": "1.0.0",
            "description": "Rincian satu purchase order.",
            "params_schema": {
                "type": "object",
                "properties": {"order_ref": {"type": "string"}},
                "required": ["order_ref"],
            },
            "is_write": False,
            "required_permission": None,
            "retrieval": {
                "keywords": ["detail po"],
                "sample_queries": ["lihat rincian PO/2026/001"],
                "negative_hints": "",
            },
            "usage_guidance": "",
            "capabilities": {"multi_company_mode": "fan_out", "document_probe": True},
        },
        {
            "name": "get_po_three_way_match",
            "domain": "purchase",
            "version": "1.0.0",
            "description": "Rekonsiliasi 3-way PO.",
            "params_schema": {
                "type": "object",
                "properties": {
                    "discrepancy_only": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                },
                "required": [],
            },
            "is_write": False,
            "required_permission": None,
            "retrieval": {
                "keywords": ["three way match", "selisih po"],
                "sample_queries": ["apakah invoice supplier sesuai dengan PO?"],
                "negative_hints": "",
            },
            "usage_guidance": "Set discrepancy_only=true jika hanya diminta PO bermasalah.",
            "capabilities": {"multi_company_mode": "fan_out", "paginated_list_key": "orders"},
        },
        {
            "name": "get_mth_history",
            "domain": "fastpos",
            "version": "1.0.0",
            "description": "Riwayat order impor FastPOS MTH.",
            "params_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["all", "process", "arrived", "indent"], "default": "all"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                },
                "required": [],
            },
            "is_write": False,
            "required_permission": None,
            "retrieval": {
                "keywords": ["mth", "fastpos", "barang datang"],
                "sample_queries": ["kapan estimasi produk MTH datang?"],
                "negative_hints": "",
            },
            "usage_guidance": "",
            "capabilities": {"multi_company_mode": "fan_out", "paginated_list_key": "items"},
        },
    ]


class _BoundLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self._idx = 0

    async def ainvoke(self, _messages):
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


class DynamicCatalogProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_pilot_tools_and_brand_new_erp_tool_discover_validate_and_execute(self):
        manifest_state = {
            "hash": "sha256:manifest-v1",
            "tools": [
                *_pilot_manifest_entries(),
                {
                    "name": "get_account_balance",
                    "domain": "accounting",
                    "version": "1.0.0",
                    "description": "ERP short desc",
                    "params_schema": {"type": "object", "properties": {"search": {"type": "string"}}, "required": []},
                    "is_write": False,
                    "required_permission": None,
                    "retrieval": {"keywords": [], "sample_queries": [], "negative_hints": ""},
                    "usage_guidance": "",
                    "capabilities": {"multi_company_mode": "fan_out"},
                },
                {
                    "name": "get_supplier_lead_time",
                    "domain": "purchase",
                    "version": "1.0.0",
                    "description": "Analisis lead time pengiriman supplier.",
                    "params_schema": {
                        "type": "object",
                        "properties": {
                            "supplier_name": {"type": "string"},
                            "date_from": {"type": "string", "format": "date"},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                        },
                        "required": [],
                    },
                    "is_write": False,
                    "required_permission": None,
                    "retrieval": {
                        "keywords": ["lead time supplier", "telat kirim po"],
                        "sample_queries": ["supplier mana paling telat kirim po?"],
                        "negative_hints": "",
                    },
                    "usage_guidance": "Isi supplier_name hanya jika user menyebut pemasok.",
                    "capabilities": {
                        "multi_company_mode": "fan_out",
                        "supports_relative_dates": True,
                        "date_fields": ["date_from", "date_to"],
                        "paginated_list_key": "suppliers",
                        "erp_menu": "Purchase > Lead Time Supplier",
                    },
                },
            ],
        }

        async def manifest_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("X-Internal-Service-Key"), "svc-secret")
            if request.headers.get("If-None-Match") == f'"{manifest_state["hash"]}"':
                return httpx.Response(304, headers={"ETag": f'"{manifest_state["hash"]}"'})
            return httpx.Response(
                200,
                headers={"ETag": f'"{manifest_state["hash"]}"'},
                json={
                    "success": True,
                    "data": {
                        "manifest_version": "1.0",
                        "catalog_hash": manifest_state["hash"],
                        "total_tools": len(manifest_state["tools"]),
                        "companies": [
                            {"id": 7, "name": "Surabaya"},
                            {"id": 99, "name": "Semarang"},
                        ],
                        "tools": manifest_state["tools"],
                    },
                },
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(manifest_handler))
        self.addAsyncCleanup(http_client.aclose)

        registry_service = ToolRegistryService(tool_definitions=BUNDLED_TOOL_DEFINITIONS)
        metrics = MetricsRegistry()
        provider = DynamicToolCatalogProvider(
            erp_base_url="http://erp.local",
            service_key="svc-secret",
            tool_registry_service=registry_service,
            http_client=http_client,
            metrics_registry=metrics,
        )

        with patch.dict(COMPANY_NAME_MAP, {}, clear=False):
            sync_res = await provider.sync_once()
            self.assertEqual(sync_res["status"], "synced")
            self.assertEqual(sync_res["catalog_hash"], "sha256:manifest-v1")
            self.assertEqual(COMPANY_NAME_MAP[99], "Semarang")
            self.assertEqual(resolve_branch_company_id("sby"), 7)
            self.assertEqual(resolve_branch_company_id("semarang"), 99)

        # Pilot tool uses manifest JSON Schema (schema=None)
        po_tool = provider.get_tool("get_purchase_orders")
        self.assertIsNotNone(po_tool)
        self.assertIsNone(po_tool.schema)
        self.assertIsNotNone(po_tool.json_schema)
        self.assertEqual(po_tool.description, "Daftar purchase order dari manifest ERP.")

        # All tools come 100% from ERP manifest (no legacy overlay)
        acct_tool = provider.get_tool("get_account_balance")
        self.assertIsNotNone(acct_tool)
        self.assertEqual(acct_tool.description, "ERP short desc")
        self.assertIsNone(acct_tool.schema)
        self.assertIsNotNone(acct_tool.json_schema)

        # Brand-new dynamic tool works end-to-end through FastPrint agent + FastPrintConnectorV2
        spec = build_fastprint_agent(enable_rag=False, tool_provider=provider)
        connector = spec.connectors["fastprint_erp"]
        self.addAsyncCleanup(connector.aclose)
        self.assertIn("get_supplier_lead_time", connector.get_supported_tools())
        self.assertTrue(
            {"get_purchase_orders", "get_purchase_order_detail", "get_po_three_way_match", "get_mth_history"}
            .issubset(set(connector.get_supported_tools()))
        )

        # 304 Not Modified on ETag match
        not_mod = await provider.sync_once()
        self.assertEqual(not_mod["status"], "not_modified")

        # Execute brand-new ERP tool via arun_agent without restarting or editing connector
        executed_calls = []

        async def fake_execute_tool(*, domain, tool_name, params, company_id, user_token, **_kwargs):
            executed_calls.append((domain, tool_name, params, company_id))
            return {
                "suppliers": [{"supplier_name": "PT Sinar", "avg_days": 4.2}],
                "total_count": 5,
            }

        checkpointer = CheckpointerFactory("unused", test_runtime=True)
        await checkpointer.startup()
        self.addAsyncCleanup(checkpointer.shutdown)

        model = _BoundLLM([
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "get_supplier_lead_time",
                    "args": {"supplier_name": "PT Sinar"},
                    "id": "call-1",
                    "type": "tool_call",
                }],
            ),
            AIMessage(content="Lead time PT Sinar rata-rata 4.2 hari."),
        ])
        with (
            patch.object(connector.client, "execute_tool", side_effect=fake_execute_tool),
            patch("app.framework.graph.engine.get_bound_chat_model", return_value=model),
        ):
            result = await arun_agent(
                spec=spec,
                query="supplier mana yang telat kirim po?",
                user_context={"company_id": 1, "authorized_company_ids": [1]},
                checkpointer=checkpointer,
            )

        self.assertEqual(
            executed_calls,
            [("purchase", "get_supplier_lead_time", {"supplier_name": "PT Sinar", "limit": 20, "company_id": 1}, 1)],
        )
        self.assertEqual(result["table_query_meta"]["tool"], "get_supplier_lead_time")
        self.assertEqual(result["table_query_meta"]["domain"], "purchase")
        self.assertEqual(result["table_query_meta"]["total_count"], 5)

        # Pilot tool (get_po_three_way_match) executes 100% from ERP manifest & returns table_query_meta
        pilot_calls = []

        async def fake_pilot_execute(*, domain, tool_name, params, company_id, user_token, **_kwargs):
            pilot_calls.append((domain, tool_name, params, company_id))
            return {"orders": [{"po_number": "PO/2026/01"}], "total_count": 4}

        pilot_model = _BoundLLM([
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "get_po_three_way_match",
                    "args": {"discrepancy_only": True},
                    "id": "call-pilot",
                    "type": "tool_call",
                }],
            ),
            AIMessage(content="Ada 4 PO dengan selisih 3-way match."),
        ])
        with (
            patch.object(connector.client, "execute_tool", side_effect=fake_pilot_execute),
            patch("app.framework.graph.engine.get_bound_chat_model", return_value=pilot_model),
        ):
            pilot_res = await arun_agent(
                spec=spec,
                query="cek selisih three way match po",
                user_context={"company_id": 1, "authorized_company_ids": [1]},
                checkpointer=checkpointer,
            )

        self.assertEqual(
            pilot_calls,
            [("purchase", "get_po_three_way_match", {"discrepancy_only": True, "limit": 20, "company_id": 1}, 1)],
        )
        self.assertEqual(pilot_res["table_query_meta"]["tool"], "get_po_three_way_match")
        self.assertEqual(pilot_res["table_query_meta"]["total_count"], 4)

        # Removal pruning: drop get_supplier_lead_time from manifest and re-sync
        manifest_state["hash"] = "sha256:manifest-v2"
        manifest_state["tools"] = [t for t in manifest_state["tools"] if t["name"] != "get_supplier_lead_time"]
        await provider.sync_once()
        self.assertIsNone(provider.get_tool("get_supplier_lead_time"))
        self.assertIsNone(registry_service.get_tool_by_name("get_supplier_lead_time"))

    async def test_quarantines_malformed_tools_without_breaking_healthy_siblings(self):
        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "manifest_version": "1.0",
                        "catalog_hash": "sha256:mixed",
                        "companies": [],
                        "tools": [
                            *_pilot_manifest_entries()[:1],
                            {
                                "name": "Bad-Name!",
                                "domain": "purchase",
                                "description": "Invalid name",
                                "params_schema": {"type": "object", "properties": {}},
                            },
                            {
                                "name": "bad_guidance_tool",
                                "domain": "purchase",
                                "description": "Too long guidance",
                                "params_schema": {"type": "object", "properties": {}},
                                "usage_guidance": "x" * 401,
                            },
                            {
                                "name": "bad_schema_tool",
                                "domain": "purchase",
                                "description": "Broken schema",
                                "params_schema": {"type": "string"},
                            },
                        ],
                    },
                },
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http_client.aclose)
        metrics = MetricsRegistry()
        provider = DynamicToolCatalogProvider(
            erp_base_url="http://erp.local",
            service_key="svc-secret",
            tool_registry_service=ToolRegistryService(tool_definitions=BUNDLED_TOOL_DEFINITIONS),
            http_client=http_client,
            metrics_registry=metrics,
        )
        res = await provider.sync_once()
        self.assertEqual(res["status"], "synced")
        self.assertIsNotNone(provider.get_tool("get_purchase_orders"))
        self.assertIsNone(provider.get_tool("Bad-Name!"))
        self.assertIsNone(provider.get_tool("bad_guidance_tool"))
        self.assertIsNone(provider.get_tool("bad_schema_tool"))
        self.assertEqual(
            set(provider.status()["quarantined_tools"]),
            {"Bad-Name!", "bad_guidance_tool", "bad_schema_tool"},
        )
        self.assertIn("erp_orchestrator_catalog_quarantined_tools_total", metrics.render())

    async def test_erp_outage_falls_back_to_lkg_and_marks_stale(self):
        async def failing_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("ERP unreachable")

        with tempfile.TemporaryDirectory() as tmpdir:
            lkg_file = Path(tmpdir) / "lkg_manifest.json"
            lkg_file.write_text(
                json.dumps({
                    "manifest_version": "1.0",
                    "catalog_hash": "sha256:lkg-1",
                    "companies": [],
                    "tools": _pilot_manifest_entries(),
                }),
                encoding="utf-8",
            )
            http_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
            self.addAsyncCleanup(http_client.aclose)

            mock_vec = MagicMock()
            mock_vec.get_pool = AsyncMock(return_value=None)
            provider = DynamicToolCatalogProvider(
                erp_base_url="http://erp.local",
                service_key="svc-secret",
                tool_registry_service=ToolRegistryService(vector_service=mock_vec, tool_definitions=[]),
                http_client=http_client,
                lkg_path=lkg_file,
            )
            res = await provider.sync_once()
            self.assertEqual(res["status"], "stale")
            self.assertEqual(provider.status()["sync_state"], "stale")
            self.assertEqual(provider.status()["catalog_hash"], "sha256:lkg-1")
            self.assertIsNotNone(provider.get_tool("get_purchase_orders"))

    async def test_pilot_tools_rbac_and_lexical_top10(self):
        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "manifest_version": "1.0",
                        "catalog_hash": "sha256:pilot-rbac",
                        "companies": [],
                        "tools": [
                            *_pilot_manifest_entries(),
                            {
                                "name": "get_purchase_audit_secret",
                                "domain": "purchase",
                                "description": "Laporan rahasia audit purchase",
                                "params_schema": {"type": "object", "properties": {}},
                                "is_write": False,
                                "required_permission": "purchase.view_audit",
                                "retrieval": {"keywords": ["audit purchase"], "sample_queries": [], "negative_hints": ""},
                            },
                            {
                                "name": "create_purchase_order",
                                "domain": "purchase",
                                "description": "Buat PO baru",
                                "params_schema": {"type": "object", "properties": {}},
                                "is_write": True,
                                "required_permission": None,
                                "retrieval": {"keywords": ["buat po"], "sample_queries": [], "negative_hints": ""},
                            },
                        ],
                    },
                },
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http_client.aclose)
        provider = DynamicToolCatalogProvider(
            erp_base_url="http://erp.local",
            service_key="svc-secret",
            tool_registry_service=ToolRegistryService(tool_definitions=BUNDLED_TOOL_DEFINITIONS),
            http_client=http_client,
        )
        await provider.sync_once()
        spec = build_fastprint_agent(enable_rag=False, tool_provider=provider)
        self.addAsyncCleanup(spec.connectors["fastprint_erp"].aclose)
        retriever = ScopedToolRetriever(spec)
        # Write tool stays hidden when approval_hook is None; protected tool hidden without role
        selected_unauth = await retriever.select("audit purchase order", roles=())
        self.assertNotIn("get_purchase_audit_secret", selected_unauth)
        self.assertNotIn("create_purchase_order", selected_unauth)
        selected_auth = await retriever.select("audit purchase order", roles=("purchase.view_audit",))
        self.assertIn("get_purchase_audit_secret", selected_auth)

    def test_refresh_endpoint_and_health_ready_catalog_status(self):
        mock_provider = MagicMock()
        mock_provider.sync_once = AsyncMock(return_value={"status": "synced", "catalog_hash": "sha256:abc", "tools_count": 46})
        mock_provider.status.return_value = {
            "sync_state": "synced",
            "catalog_hash": "sha256:abc",
            "tools_count": 46,
            "quarantined_tools": {},
        }
        spec = build_fastprint_agent(enable_rag=False, tool_provider=mock_provider)
        agents = AgentRegistry()
        agents.register(spec)

        with (
            patch.object(app.state, "agent_registry", agents, create=True),
            patch.multiple(
                settings,
                REQUIRE_SERVICE_KEY=True,
                INTERNAL_SERVICE_KEY="fixture-secret-key",
                TOOL_CATALOG_DISCOVERY_ENABLED=True,
                OPENAI_API_KEY="test-key",
                V2_AGENT_PROVIDER="openai",
            ),
        ):
            client = TestClient(app)
            self.assertEqual(client.post("/api/v1/internal/catalog/refresh").status_code, 403)
            resp = client.post(
                "/api/v1/internal/catalog/refresh",
                headers={"X-Internal-Service-Key": "fixture-secret-key"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["catalog_hash"], "sha256:abc")

            ready = client.get("/health/ready")
            self.assertEqual(ready.status_code, 200)
            checks = ready.json()["checks"]
            self.assertEqual(checks["catalog_sync_state"], "synced")
            self.assertEqual(checks["catalog_hash"], "sha256:abc")
            self.assertEqual(checks["catalog_tools_count"], 46)
            self.assertEqual(checks["catalog_quarantined_count"], 0)

    async def test_postgres_lkg_fallback_and_feature_flag_wiring(self):
        self.assertTrue(settings.TOOL_CATALOG_DISCOVERY_ENABLED)
        default_spec = build_fastprint_agent(enable_rag=False)
        self.addAsyncCleanup(default_spec.connectors["fastprint_erp"].aclose)
        self.assertIsInstance(default_spec.tool_provider, DynamicToolCatalogProvider)

        async def failing_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("ERP down")

        mock_vec = MagicMock()
        mock_pool = MagicMock()
        mock_conn = MagicMock()
        mock_conn.fetch = AsyncMock(return_value=[
            {
                "tool_name": "get_purchase_orders",
                "domain": "purchase",
                "description": "Persisted PO tool",
                "params_schema": {"type": "object", "properties": {"status": {"type": "string"}}},
                "required_permission": None,
                "is_write": False,
            },
        ])
        mock_acquire = MagicMock()
        mock_acquire.__aenter__ = AsyncMock(return_value=mock_conn)
        mock_acquire.__aexit__ = AsyncMock(return_value=None)
        mock_pool.acquire.return_value = mock_acquire
        mock_vec.get_pool = AsyncMock(return_value=mock_pool)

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
        self.assertEqual(res["catalog_hash"], "lkg:postgres")
        self.assertIsNotNone(provider.get_tool("get_purchase_orders"))

        with patch.object(settings, "TOOL_CATALOG_DISCOVERY_ENABLED", True):
            spec = build_fastprint_agent(enable_rag=False)
            self.addAsyncCleanup(spec.connectors["fastprint_erp"].aclose)
            self.assertIsInstance(spec.tool_provider, DynamicToolCatalogProvider)
