"""Phase 3 tests: data-driven connector capabilities, _meta.record_count, _meta.entity_links, and E2E flow."""

import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage

from app.agents.fastprint_erp.agent import build_fastprint_agent
from app.agents.fastprint_erp.branches import get_tool_erp_menu
from app.agents.fastprint_erp.catalog_provider import DynamicToolCatalogProvider
from app.agents.fastprint_erp.connector import FastPrintConnectorV2
from app.agents.fastprint_erp.entity_links import build_entity_links, build_entity_links_for_tool
from app.agents.fastprint_erp.hooks import fastprint_post_tool_hook
from app.agents.fastprint_erp.text_utils import resolve_tool_record_count
from app.framework.graph.checkpointer import CheckpointerFactory
from app.framework.graph.engine import arun_agent
from app.framework.spec import ToolDefinition
from app.services.tool_registry_service import ToolRegistryService


def _new_supplier_tool_manifest_entry(**capability_overrides) -> dict:
    capabilities = {
        "multi_company_mode": "fan_out",
        "supports_relative_dates": True,
        "date_fields": ["date_from", "date_to"],
        "document_probe": False,
        "sales_hq_probe": False,
        "product_identifier_fields": ["sku_filter"],
        "paginated_list_key": "suppliers",
        "erp_menu": "Purchase > Analisis Lead Time Supplier",
        "emits_entity_links": True,
        **capability_overrides,
    }
    return {
        "name": "get_supplier_lead_time",
        "domain": "purchase",
        "version": "1.0.0",
        "description": "Analisis lead time pengiriman supplier.",
        "params_schema": {
            "type": "object",
            "properties": {
                "supplier_name": {"type": "string"},
                "sku_filter": {"type": "string"},
                "order_ref": {"type": "string"},
                "date_from": {"type": "string", "format": "date"},
                "date_to": {"type": "string", "format": "date"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": [],
        },
        "is_write": False,
        "required_permission": None,
        "retrieval": {
            "keywords": ["lead time supplier", "terlambat po"],
            "sample_queries": ["supplier mana yang paling sering terlambat?"],
            "negative_hints": "",
        },
        "usage_guidance": "Gunakan date_from/date_to berdasarkan tanggal PO.",
        "capabilities": capabilities,
    }


class Phase3DataDrivenHelpersTests(unittest.TestCase):
    def test_resolve_tool_record_count_prefers_meta_and_paginated_list_key(self):
        self.assertEqual(
            resolve_tool_record_count({"_meta": {"record_count": 7}, "suppliers": [{"id": 1}]}),
            7,
        )
        self.assertEqual(
            resolve_tool_record_count({"_meta": {"record_count": 0}, "total_count": 5}),
            0,
        )
        self.assertEqual(
            resolve_tool_record_count(
                {"suppliers": [{"id": 1}, {"id": 2}]},
                capabilities={"paginated_list_key": "suppliers"},
            ),
            2,
        )
        self.assertEqual(
            resolve_tool_record_count(
                {"suppliers": []},
                capabilities={"paginated_list_key": "suppliers"},
            ),
            0,
        )

    def test_get_tool_erp_menu_prefers_capabilities_and_falls_back(self):
        self.assertEqual(
            get_tool_erp_menu("get_supplier_lead_time", {"erp_menu": "Purchase > Lead Time"}),
            "Purchase > Lead Time",
        )
        self.assertEqual(
            get_tool_erp_menu("get_journal_entries", {}),
            "Accounting > Jurnal Transaksi",
        )
        self.assertEqual(
            get_tool_erp_menu("unknown_tool", None),
            "Menu Transaksi Terkait",
        )

    def test_meta_entity_links_validated_filtered_and_fallback_preserved(self):
        payload = {
            "suppliers": [{"supplier_id": 55, "supplier_name": "PT Maju Jaya"}],
            "_meta": {
                "record_count": 1,
                "entity_links": [
                    {
                        "label": "PT Maju Jaya",
                        "type": "contact",
                        "id": 55,
                        "url": "/contact/contact/55/update/",
                        "company_id": 4,
                    },
                    {
                        "label": "Phish",
                        "type": "contact",
                        "id": 56,
                        "url": "https://evil.example/phish",
                        "company_id": 4,
                    },
                    {
                        "label": "XSS",
                        "type": "contact",
                        "id": 57,
                        "url": "javascript:alert(1)",
                        "company_id": 4,
                    },
                    {
                        "label": "Other Branch",
                        "type": "contact",
                        "id": 58,
                        "url": "/contact/contact/58/update/",
                        "company_id": 9,
                    },
                ],
            },
        }
        direct = build_entity_links_for_tool("get_supplier_lead_time", payload, company_id=4)
        self.assertEqual([item["label"] for item in direct], ["PT Maju Jaya", "Other Branch"])

        scoped = build_entity_links(
            {
                "detected_domain": "purchase",
                "detected_tool": "get_supplier_lead_time",
                "verification_status": "VALID",
                "company_id": 4,
                "authorized_company_ids": [4],
                "tool_result": payload,
            }
        )
        self.assertEqual([item["label"] for item in scoped], ["PT Maju Jaya"])

        # Empty authorized_company_ids must fail closed for company-scoped links
        self.assertEqual(
            build_entity_links(
                {
                    "detected_domain": "purchase",
                    "detected_tool": "get_supplier_lead_time",
                    "verification_status": "VALID",
                    "company_id": 4,
                    "authorized_company_ids": [],
                    "tool_result": payload,
                }
            ),
            [],
        )

        # multi_tool_results with dynamic tool key works
        multi = build_entity_links(
            {
                "detected_domain": "purchase",
                "detected_tool": "get_supplier_lead_time",
                "verification_status": "VALID",
                "company_id": 4,
                "authorized_company_ids": [4],
                "multi_tool_results": {"get_supplier_lead_time_0": payload},
            }
        )
        self.assertEqual(len(multi), 1)
        self.assertEqual(multi[0]["url"], "/contact/contact/55/update/")

        # Legacy tool without _meta.entity_links still falls back to _TOOL_LINK_EXTRACTORS
        legacy = build_entity_links_for_tool(
            "get_vendor_bills",
            {"bills": [{"id": 25, "number": "BILL/2026/025", "vendor_id": 88, "vendor_name": "PT Kertas"}]},
        )
        self.assertEqual({item["url"] for item in legacy}, {"/accounting/vendors/bill/edit/25", "/contact/contact/88/update/"})


class Phase3ConnectorAndHookTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = Mock(execute_tool=AsyncMock(return_value={"suppliers": [], "_meta": {"record_count": 0}}))

    async def test_connector_uses_capabilities_without_legacy_maps(self):
        entry = _new_supplier_tool_manifest_entry(document_probe=True, sales_hq_probe=False)
        provider = DynamicToolCatalogProvider(
            http_client=AsyncMock(),
            tool_registry_service=ToolRegistryService(),
            lkg_path="",
        )
        await provider._apply_manifest_data(
            {"manifest_version": "1.0", "catalog_hash": "h-p3", "tools": [entry]},
            sync_db=False,
            persist_lkg=False,
            state_label="ok",
        )
        connector = FastPrintConnectorV2(self.client, tool_provider=provider)
        self.assertIn("get_supplier_lead_time", connector.get_supported_tools())
        self.assertEqual(connector._resolve_tool_domain("get_supplier_lead_time"), "purchase")

        # 1. Relative dates + product_identifier_fields + single-company dispatch
        self.client.execute_tool.return_value = {
            "suppliers": [{"supplier_id": 1, "supplier_name": "PT Satu"}],
            "_meta": {"record_count": 1},
        }
        await connector.execute_tool(
            "get_supplier_lead_time",
            {"sku_filter": "SKU: INK-01"},
            {"company_id": 4, "authorized_company_ids": [4], "user_token": "tok", "query": "lead time bulan ini"},
        )
        call_kwargs = self.client.execute_tool.await_args.kwargs
        self.assertEqual(call_kwargs["domain"], "purchase")
        self.assertEqual(call_kwargs["params"]["sku_filter"], "INK-01")
        self.assertIn("date_from", call_kwargs["params"])
        self.assertIn("date_to", call_kwargs["params"])

        # 2. document_probe capability triggers restricted-branch erp_menu from capabilities
        async def probe_exec(**kwargs):
            if kwargs["company_id"] == 4:
                return {"suppliers": [], "_meta": {"record_count": 0}}
            if kwargs["company_id"] == 5:
                return {"suppliers": [{"supplier_id": 2}], "_meta": {"record_count": 1}}
            return {"suppliers": [], "_meta": {"record_count": 0}}

        self.client.execute_tool.side_effect = probe_exec
        restricted = await connector.execute_tool(
            "get_supplier_lead_time",
            {"order_ref": "PO/2026/999"},
            {"company_id": 4, "authorized_company_ids": [4], "user_token": "tok", "query": "cek PO/2026/999"},
        )
        self.assertTrue(restricted.get("cross_company_restricted"))
        self.assertEqual(restricted.get("erp_menu"), "Purchase > Analisis Lead Time Supplier")

    async def test_connector_native_and_single_multi_company_modes(self):
        provider = DynamicToolCatalogProvider(
            http_client=AsyncMock(),
            tool_registry_service=ToolRegistryService(),
            lkg_path="",
        )
        native_entry = _new_supplier_tool_manifest_entry(multi_company_mode="native")
        native_entry["name"] = "get_native_custom_report"
        single_entry = _new_supplier_tool_manifest_entry(multi_company_mode="single")
        single_entry["name"] = "get_single_custom_report"
        await provider._apply_manifest_data(
            {"manifest_version": "1.0", "catalog_hash": "h-modes", "tools": [native_entry, single_entry]},
            sync_db=False,
            persist_lkg=False,
            state_label="ok",
        )
        connector = FastPrintConnectorV2(self.client, tool_provider=provider)

        self.client.execute_tool.return_value = {"suppliers": [{"id": 1}], "_meta": {"record_count": 1}}
        await connector.execute_tool(
            "get_native_custom_report",
            {},
            {"company_id": 3, "company_ids": [3, 4], "authorized_company_ids": [3, 4], "user_token": "tok"},
        )
        self.assertEqual(self.client.execute_tool.await_count, 1)
        self.assertEqual(self.client.execute_tool.await_args.kwargs["params"]["company_ids"], [3, 4])

        self.client.execute_tool.reset_mock()
        await connector.execute_tool(
            "get_single_custom_report",
            {},
            {"company_id": 4, "company_ids": [3, 4], "authorized_company_ids": [3, 4], "user_token": "tok"},
        )
        self.assertEqual(self.client.execute_tool.await_count, 1)
        self.assertEqual(self.client.execute_tool.await_args.kwargs["company_id"], 4)

    async def test_connector_sales_hq_probe_capability(self):
        provider = DynamicToolCatalogProvider(
            http_client=AsyncMock(),
            tool_registry_service=ToolRegistryService(),
            lkg_path="",
        )
        probe_entry = _new_supplier_tool_manifest_entry(sales_hq_probe=True)
        await provider._apply_manifest_data(
            {"manifest_version": "1.0", "catalog_hash": "h-hq", "tools": [probe_entry]},
            sync_db=False,
            persist_lkg=False,
            state_label="ok",
        )
        connector = FastPrintConnectorV2(self.client, tool_provider=provider)
        self.client.execute_tool.side_effect = [
            {"suppliers": [], "_meta": {"record_count": 0}},
            {"suppliers": [{"id": 1}], "_meta": {"record_count": 1}},
        ]
        res = await connector.execute_tool(
            "get_supplier_lead_time",
            {},
            {"company_id": 1, "authorized_company_ids": [1, 4], "user_token": "tok"},
        )
        self.assertEqual(res["company_ids"], [4])

    async def test_post_hook_enforces_authorized_company_ids_on_meta_entity_links(self):
        tool = ToolDefinition(
            name="get_supplier_lead_time",
            domain="purchase",
            description="Lead time",
            json_schema={"type": "object", "properties": {}},
            connector="fastprint_erp",
            capabilities={"paginated_list_key": "suppliers", "emits_entity_links": True},
        )
        result = {
            "company_id": 4,
            "total_count": 25,
            "suppliers": [{"supplier_id": 55, "supplier_name": "PT Maju"}],
            "_meta": {
                "record_count": 1,
                "entity_links": [
                    {"label": "PT Maju", "type": "contact", "id": 55, "url": "/contact/contact/55/update/", "company_id": 4},
                    {"label": "Secret Branch", "type": "contact", "id": 99, "url": "/contact/contact/99/update/", "company_id": 8},
                    {"label": "Unsafe", "type": "contact", "id": 100, "url": "javascript:alert(1)", "company_id": 4},
                ],
            },
        }
        post = await fastprint_post_tool_hook(
            "cek lead time",
            tool,
            {},
            result,
            {"authorized_company_ids": [4]},
            {"company_id": 4},
        )
        self.assertEqual(post.ui_metadata["verification_status"], "VALID")
        self.assertEqual([lnk["label"] for lnk in post.ui_metadata["entity_links"]], ["PT Maju"])
        self.assertEqual(post.ui_metadata["table_query_meta"]["domain"], "purchase")
        self.assertEqual(post.ui_metadata["table_query_meta"]["tool"], "get_supplier_lead_time")
        self.assertEqual(post.ui_metadata["table_query_meta"]["total_count"], 25)

    async def test_e2e_brand_new_erp_tool_with_meta_and_table_pagination(self):
        manifest_payload = {
            "manifest_version": "1.0",
            "catalog_hash": "hash-e2e-p3",
            "tools": [_new_supplier_tool_manifest_entry()],
        }
        mock_http = AsyncMock()
        mock_http.is_closed = False
        mock_http.get = AsyncMock(
            return_value=Mock(
                status_code=200,
                json=lambda: {"success": True, "data": manifest_payload},
            )
        )
        provider = DynamicToolCatalogProvider(
            erp_base_url="http://erp.local",
            service_key="svc-secret",
            http_client=mock_http,
            tool_registry_service=ToolRegistryService(),
            lkg_path="",
        )
        with patch.object(provider._registry_service, "sync_definitions", AsyncMock()):
            await provider.sync_once()

        erp_client = Mock(
            execute_tool=AsyncMock(
                return_value={
                    "total_count": 25,
                    "suppliers": [
                        {"supplier_id": 55, "supplier_name": "PT Maju", "avg_days": 3.2},
                        {"supplier_id": 56, "supplier_name": "PT Karya", "avg_days": 5.0},
                    ],
                    "_meta": {
                        "record_count": 2,
                        "entity_links": [
                            {"label": "PT Maju", "type": "contact", "id": 55, "url": "/contact/contact/55/update/", "company_id": 4},
                            {"label": "PT Karya", "type": "contact", "id": 56, "url": "/contact/contact/56/update/", "company_id": 4},
                        ],
                    },
                }
            ),
            fetch_knowledge=AsyncMock(),
        )
        spec = build_fastprint_agent(tool_provider=provider)
        spec.connectors["fastprint_erp"].client = erp_client

        responses = iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "get_supplier_lead_time", "args": {}}],
                ),
                AIMessage(content="PT Maju rata-rata 3.2 hari dan PT Karya 5.0 hari."),
            ]
        )

        class _FakeModel:
            def bind_tools(self, _tools):
                return self

            async def ainvoke(self, _messages):
                return next(responses)

        checkpointer = CheckpointerFactory("unused", test_runtime=True)
        await checkpointer.startup()
        self.addAsyncCleanup(checkpointer.shutdown)

        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=_FakeModel()):
            out = await arun_agent(
                spec=spec,
                query="cek lead time supplier bulan ini",
                user_context={
                    "company_id": 4,
                    "authorized_company_ids": [4],
                    "user_token": "tok",
                    "thread_id": json.dumps({"t": "p3-e2e"}),
                },
                checkpointer=checkpointer,
            )

        self.assertEqual(out["verification_status"], "VALID")
        self.assertEqual([lnk["label"] for lnk in out["entity_links"]], ["PT Maju", "PT Karya"])
        self.assertEqual(out["table_query_meta"]["tool"], "get_supplier_lead_time")
        self.assertEqual(out["table_query_meta"]["domain"], "purchase")
        self.assertEqual(out["table_query_meta"]["total_count"], 25)
        self.assertEqual(out["table_query_meta"]["displayed_count"], 2)


if __name__ == "__main__":
    unittest.main()
