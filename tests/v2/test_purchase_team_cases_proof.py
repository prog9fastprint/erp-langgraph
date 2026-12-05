"""CI proof for the 30 Purchase Team audit cases."""

import os
import unittest
from urllib.parse import urlsplit
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.fastprint_erp.catalog import CORE_TOOL_DEFINITIONS
from app.agents.fastprint_erp.schemas import (
    InventoryVelocityForecastFilterSchema,
    TransferItem,
    TransfersFilterSchema,
)
from app.core.config import settings
from app.core.rate_limit import chat_rate_limiter
from app.main import app


CASES = (
    (1, "PURCHASE", "Apakah ada barang datang produk [ ] ?", "Cannot"),
    (2, "PURCHASE", "Kapan estimasi produk [ ] datang ?", "Cannot"),
    (3, "PURCHASE", "Barang apa yang seharusnya datang minggu ini tetapi belum diterima?", "Cannot"),
    (4, "PURCHASE", "Berapa lama proses produk [ ] sampai ?", "Cannot"),
    (5, "PURCHASE", "Produk apa yang penjualannya naik drastis dan perlu ditambah stok?", "Partial"),
    (6, "PURCHASE", "Produk apa yang perlu dibeli hari ini?", "Partial"),
    (7, "PURCHASE", "Pembelian mana yang harus didahulukan jika anggaran terbatas?", "Cannot"),
    (8, "PURCHASE", "PO apa saja yang belum selesai diterima?", "Cannot"),
    (9, "PURCHASE", "Berapa lead time aktual tiap supplier?", "Cannot"),
    (10, "PURCHASE", "Berapa tingkat retur masing-masing supplier? supplier mana yang returnya paling banyak", "Cannot"),
    (11, "PURCHASE", "Apa penyebab retur terbesar pada supplier tertentu?", "Cannot"),
    (12, "PURCHASE", "Rekap pembelian kurs RMB", "Cannot"),
    (13, "PURCHASE", "Apakah invoice supplier sesuai dengan PO dan penerimaan? perbedaan antara qty list order, PO dan barang diterima/checklist?", "Cannot"),
    (14, "PPIC", "Pesanan customer mana yang membutuhkan produksi?", "Cannot"),
    (15, "PPIC", "Berapa banyak barang dalam proses yang belum selesai?", "Cannot"),
    (16, "PPIC", "Apakah waktu standar produksi masih realistis?", "Cannot"),
    (17, "Branch Inventory", "Produk apa yang stoknya kritis di setiap cabang?", "Partial"),
    (18, "Branch Inventory", "Berapa qty pengisian stok yang dibutuhkan setiap cabang?", "Partial"),
    (19, "Branch Inventory", "Apakah ada cabang kelebihan stok sementara cabang lain kekurangan?", "Cannot"),
    (20, "Branch Inventory", "Apakah stok cukup untuk pesanan grosir ini?", "Partial"),
    (21, "Branch Inventory", "Bagaimana stok cabang jika promo dijalankan?", "Cannot"),
    (22, "Branch Inventory", "Produk apa yang penjualannya naik tajam di cabang tertentu?", "Cannot"),
    (23, "Branch Inventory", "Produk apa yang penjualannya turun tetapi stoknya masih tinggi?", "Cannot"),
    (24, "Branch Inventory", "Produk apa yang sering kosong berulang di cabang yang sama?", "Cannot"),
    (25, "Branch Inventory", "Transfer antarcabang mana yang belum diterima?", "Partial"),
    (26, "Branch Inventory", "Transfer mana yang melewati estimasi waktu tiba?", "Cannot"),
    (27, "Branch Inventory", "Apakah ada selisih qty kirim dan terima antarcabang?", "Partial"),
    (28, "Branch Inventory", "Adjustment stok apa yang tidak biasa dan perlu ditinjau?", "Partial"),
    (29, "Branch Inventory", "Produk apa yang tidak bergerak selama 30, 60, atau 90 hari?", "Partial"),
    (30, "Branch Inventory", "Produk apa yang layak diusulkan untuk promo pengurangan stok?", "Cannot"),
)
CASE_BY_ID = {case_id: (category, query, baseline) for case_id, category, query, baseline in CASES}

PARTIAL_CASES = {
    5: (
        "get_inventory_velocity_forecast", {"search": "SKU-5"},
        {"fast_moving": [{"code": "SKU-5", "name": "Fixture product"}]},
    ),
    6: (
        "get_inventory_velocity_forecast", {"search": "SKU-6"},
        {"restock_recommendations": [{"code": "SKU-6", "name": "Fixture product"}]},
    ),
    17: (
        "get_low_stock_alerts", {},
        {"alerts": [{"code": "SKU-17", "name": "Fixture product", "qty_on_hand": 1}]},
    ),
    18: (
        "get_inventory_velocity_forecast", {"search": "SKU-18"},
        {"restock_recommendations": [{"code": "SKU-18", "name": "Fixture product"}]},
    ),
    20: (
        "get_stock_level", {"code": "SKU-20"},
        {"code": "SKU-20", "name": "Fixture product", "product_id": 20, "qty_on_hand": 25},
    ),
    25: (
        "get_transfers", {"status": "Waiting"},
        {"transfers": [{"id": 25, "ref": "WH/OUT/25", "lines": [{"product_code": "SKU-25", "quantity": 1}]}]},
    ),
    27: (
        "get_transfers", {"include_lines": True},
        {"transfers": [{"id": 27, "ref": "WH/OUT/27", "lines": [{"product_code": "SKU-27", "quantity": 2}]}]},
    ),
    28: (
        "get_stock_adjustments", {},
        {"adjustments": [{"id": 28, "reference": "ADJ/28", "difference": -1}]},
    ),
    29: (
        "get_inventory_velocity_forecast", {"search": "SKU-29"},
        {"slow_moving": [{"code": "SKU-29", "name": "Fixture product"}]},
    ),
}

# These cases stay explicitly marked as gaps until the roadmap tools or fields exist.
GAP_TOOL_CASES = {
    1: ("get_mth_history",),
    2: ("get_mth_history", "get_purchase_orders"),
    3: ("get_mth_history",),
    4: ("get_mth_history",),
    7: ("get_purchase_budget_priority",),
    8: ("get_purchase_orders",),
    9: ("get_supplier_lead_time",),
    10: ("get_supplier_returns",),
    11: ("get_supplier_returns",),
    12: ("get_china_rmb_purchases",),
    13: ("get_po_three_way_match",),
    14: ("get_orders_needing_production",),
    15: ("get_wip_orders",),
    16: ("get_production_time_variance",),
    19: ("get_branch_rebalancing_suggestions",),
    21: ("simulate_promo_stock",),
    24: ("get_stockout_recurrence",),
    30: ("simulate_promo_stock",),
}
GAP_SCHEMA_CASES = {
    3: ((TransferItem, ("is_arrived", "validate_at")),),
    22: ((InventoryVelocityForecastFilterSchema, ("compare_date_from", "compare_date_to")),),
    23: ((InventoryVelocityForecastFilterSchema, ("compare_date_from", "compare_date_to")),),
    26: (
        (TransfersFilterSchema, ("only_discrepancies",)),
        (TransferItem, ("is_arrived", "validate_at")),
    ),
}
MULTI_BRANCH_CASES = {17, 18, 25, 27}
LIVE_SMOKE_TOOL_ALTERNATIVES = {
    6: {"get_inventory_velocity_forecast", "get_low_stock_alerts"},
}
# Case 20 has no product or quantity, so the safe live result is clarification.
LIVE_SMOKE_CLARIFICATION_CASES = {20}
LIVE_STAGING_CASES_ENABLED = os.getenv("RUN_PURCHASE_TEAM_STAGING_SMOKE") == "1"


def _has_required_smoke_roles(roles):
    role_set = set(roles)
    return "admin" in role_set or {
        "inventory.view_transfers",
        "inventory.manage_adjustments",
    }.issubset(role_set)


def _tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": f"purchase-case-{name}", "args": args}])


class PurchaseTeamCaseProofTests(unittest.TestCase):
    def setUp(self):
        chat_rate_limiter.reset()
        self.addCleanup(chat_rate_limiter.reset)
        self.enterContext(patch.multiple(
            settings,
            ORCHESTRATOR_ENGINE="v2",
            INTERNAL_SERVICE_KEY="purchase-proof-key",
            REQUIRE_SERVICE_KEY=True,
            REQUIRE_USER_TOKEN=True,
            RATE_LIMIT_ENABLED=False,
            DYNAMIC_TOOL_RETRIEVAL_ENABLED=False,
        ))
        self.model = Mock(ainvoke=AsyncMock())
        self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))
        self.erp = self.enterContext(patch(
            "app.agents.fastprint_erp.django_client.DjangoCoreClient.execute_tool", new_callable=AsyncMock,
        ))
        self.client = self.enterContext(TestClient(app))

    def chat(self, query):
        return self.client.post(
            "/api/v1/chat",
            headers={"X-Internal-Service-Key": "purchase-proof-key", "Authorization": "Bearer test-jwt"},
            json={
                "query": query,
                "company_id": 3,
                "authorized_company_ids": [3, 4],
                "user_roles": ["admin", "inventory.view_transfers", "inventory.manage_adjustments"],
            },
        )

    def test_case_matrix_covers_all_30_with_the_audited_baseline(self):
        self.assertEqual([case[0] for case in CASES], list(range(1, 31)))
        self.assertEqual({case_id for case_id, _, _, baseline in CASES if baseline == "Partial"}, set(PARTIAL_CASES))
        self.assertEqual(
            {case_id for case_id, _, _, baseline in CASES if baseline == "Cannot"},
            set(GAP_TOOL_CASES) | set(GAP_SCHEMA_CASES),
        )

    def test_nine_partial_cases_dispatch_scoped_erp_reads_through_testclient(self):
        self.assertEqual(len(PARTIAL_CASES), 9)
        for case_id, (tool_name, args, fixture) in PARTIAL_CASES.items():
            with self.subTest(case_id=case_id):
                self.erp.reset_mock()

                async def erp_response(**kwargs):
                    return {"total_count": 1, **fixture, "company_id": kwargs["company_id"]}

                self.erp.side_effect = erp_response
                self.model.ainvoke.side_effect = [
                    _tool_call(tool_name, **args),
                    AIMessage(content="Jawaban berdasarkan hasil ERP."),
                ]
                _, query, _ = CASE_BY_ID[case_id]
                response = self.chat(query)

                self.assertEqual(response.status_code, 200, f"Case #{case_id} returned HTTP {response.status_code}")
                body = response.json()
                self.assertEqual(body["verification_status"], "VALID", f"Case #{case_id} did not verify its fixture data")
                self.assertTrue(body["final_answer"], f"Case #{case_id} returned no answer")
                self.assertEqual(body["query_mode"], "live_erp", f"Case #{case_id} did not use live ERP mode")
                self.assertIn(
                    tool_name,
                    {step["tool_name"] for step in body["usage"]["steps"] if step["step_type"] == "tool"},
                    f"Case #{case_id} did not dispatch its expected tool",
                )
                self.assertTrue(self.erp.await_args_list, f"Case #{case_id} made no ERP request")
                requested_companies = set()
                for call in self.erp.await_args_list:
                    requested_companies.add(call.kwargs["company_id"])
                    requested_companies.update(call.kwargs["params"].get("company_ids") or [])
                self.assertTrue(requested_companies <= {3, 4}, f"Case #{case_id} exceeded authorized company scope")
                self.assertTrue(all(call.kwargs["user_token"] == "test-jwt" for call in self.erp.await_args_list))
                if case_id in MULTI_BRANCH_CASES:
                    self.assertEqual(requested_companies, {3, 4}, f"Case #{case_id} missed an authorized branch")

    def test_21_gap_cases_assert_the_missing_tool_or_schema_capability(self):
        tool_names = {definition["tool_name"] for definition in CORE_TOOL_DEFINITIONS}
        self.assertEqual(len(set(GAP_TOOL_CASES) | set(GAP_SCHEMA_CASES)), 21)
        for case_id, missing_tools in GAP_TOOL_CASES.items():
            with self.subTest(case_id=case_id, missing_tools=missing_tools):
                self.assertTrue(set(missing_tools).isdisjoint(tool_names))
        for case_id, missing_schemas in GAP_SCHEMA_CASES.items():
            with self.subTest(case_id=case_id, missing_schemas=missing_schemas):
                for schema, fields in missing_schemas:
                    self.assertTrue(set(fields).isdisjoint(schema.model_fields))

    def test_live_smoke_role_gate_accepts_superuser_or_required_grants(self):
        self.assertTrue(_has_required_smoke_roles(("admin",)))
        self.assertTrue(_has_required_smoke_roles(("inventory.view_transfers", "inventory.manage_adjustments")))
        self.assertFalse(_has_required_smoke_roles(("inventory.view_transfers",)))

    @unittest.skipUnless(LIVE_STAGING_CASES_ENABLED, "Set RUN_PURCHASE_TEAM_STAGING_SMOKE=1 to contact staging")
    def test_live_staging_smoke_covers_partial_and_missing_context_cases(self):
        base_url = os.getenv("STAGING_URL", "")
        service_key = os.getenv("SMOKE_SERVICE_KEY", "")
        user_token = os.getenv("SMOKE_USER_TOKEN", "")
        raw_company_id = os.getenv("SMOKE_COMPANY_ID", "")
        raw_company_ids = os.getenv("SMOKE_AUTHORIZED_COMPANY_IDS", "")
        roles = tuple(os.getenv("SMOKE_USER_ROLES", "").split())
        required = {
            "STAGING_URL": base_url,
            "SMOKE_SERVICE_KEY": service_key,
            "SMOKE_USER_TOKEN": user_token,
            "SMOKE_COMPANY_ID": raw_company_id,
            "SMOKE_AUTHORIZED_COMPANY_IDS": raw_company_ids,
            "SMOKE_USER_ROLES": " ".join(roles),
        }
        missing = [name for name, value in required.items() if not value]
        self.assertFalse(missing, f"Missing staging configuration: {', '.join(missing)}")
        url = urlsplit(base_url)
        self.assertIn(url.scheme, {"http", "https"}, "STAGING_URL must use http or https")
        self.assertTrue(url.hostname and not url.username and not url.password and not url.query and not url.fragment)
        company_id = int(raw_company_id)
        company_ids = [int(value) for value in raw_company_ids.split(",")]
        self.assertGreater(company_id, 0)
        self.assertTrue(company_ids and all(value > 0 for value in company_ids))
        self.assertEqual(len(company_ids), len(set(company_ids)))
        self.assertIn(company_id, company_ids)
        self.assertGreaterEqual(len(company_ids), 2, "Authorized company IDs must include multiple branches")
        self.assertLessEqual(len(company_ids), 50)
        self.assertTrue(
            _has_required_smoke_roles(roles),
            "SMOKE_USER_ROLES must contain admin or both transfer and adjustment roles",
        )

        headers = {
            "X-Internal-Service-Key": service_key,
            "Authorization": f"Bearer {user_token}",
        }
        with httpx.Client(base_url=base_url, timeout=60, follow_redirects=False) as client:
            for case_id, (tool_name, _, _) in PARTIAL_CASES.items():
                with self.subTest(case_id=case_id):
                    _, query, _ = CASE_BY_ID[case_id]
                    response = client.post("/api/v1/chat", headers=headers, json={
                        "query": query,
                        "company_id": company_id,
                        "authorized_company_ids": company_ids,
                        "user_roles": list(roles),
                    })
                    self.assertEqual(response.status_code, 200, f"Case #{case_id} returned HTTP {response.status_code}")
                    body = response.json()
                    usage = body.get("usage") or {}
                    steps = usage.get("steps") or []
                    called_tools = {step.get("tool_name") for step in steps if step.get("step_type") == "tool"}
                    if case_id in LIVE_SMOKE_CLARIFICATION_CASES:
                        self.assertEqual(
                            body.get("verification_status"), "CLARIFICATION",
                            f"Case #{case_id} should ask for the missing wholesale order details",
                        )
                        self.assertEqual(body.get("query_mode"), "clarification")
                        self.assertTrue(body.get("needs_clarification"))
                        self.assertFalse(called_tools, f"Case #{case_id} queried ERP without product and quantity")
                        continue
                    self.assertIn(body.get("verification_status"), {"VALID", "EMPTY"}, f"Case #{case_id} was not verified")
                    self.assertEqual(body.get("query_mode"), "live_erp", f"Case #{case_id} did not use live ERP mode")
                    expected_tools = LIVE_SMOKE_TOOL_ALTERNATIVES.get(case_id, {tool_name})
                    self.assertTrue(
                        expected_tools & called_tools,
                        f"Case #{case_id} did not select an expected tool: {sorted(expected_tools)}",
                    )
                    resolved = body.get("resolved_company_ids") or [body.get("resolved_company_id")]
                    self.assertTrue(resolved and set(resolved) <= set(company_ids), f"Case #{case_id} exceeded authorized company scope")
                    if case_id in MULTI_BRANCH_CASES:
                        self.assertEqual(set(resolved), set(company_ids), f"Case #{case_id} missed an authorized branch")
