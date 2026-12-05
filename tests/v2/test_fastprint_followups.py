import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.agents.fastprint_erp.followups import (
    build_fastprint_followups,
    make_followup_chip,
    sanitize_fastprint_followups,
)
from app.agents.fastprint_erp.hooks import fastprint_post_tool_hook
from app.core.config import settings
from app.core.rate_limit import chat_rate_limiter
from app.framework.spec import FollowupContext, ToolDefinition, ToolRunEvidence
from app.main import app


def _tool(name: str, domain: str = "inventory", perm: str | None = None) -> ToolDefinition:
    return ToolDefinition(name, name, BaseModel, domain=domain, required_permission=perm)


def _call(tool: str, **args):
    return AIMessage(content="", tool_calls=[{"name": tool, "id": f"call_{tool}", "args": args}])


def _parse_sse(text: str):
    events = []
    for frame in text.split("\n\n"):
        lines = frame.splitlines()
        if len(lines) == 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "):
            events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


class FastPrintFollowupUnitTests(unittest.IsolatedAsyncioTestCase):
    async def test_reconciliation_followups_are_grounded_and_suppressed_for_restricted_scope(self):
        payload = {"mode": "reconcile", "company_id": 3, "statement_meta": {"total_rows": 5},
                   "erp_accounts_used": [{"account_code": "11208SBY"}],
                   "unmatched_erp_entries": [{"journal_entry_id": 7, "number": "JE/2026/7"}]}
        ctx = {"user_roles": ["admin"], "authorized_company_ids": [3]}
        post = await fastprint_post_tool_hook("Tampilkan rekonsiliasi", _tool("reconcile_bank_statement", "accounting"),
                                              {}, payload, ctx, {"company_id": 3})
        queries = [chip["query"] for chip in post.ui_metadata.get("suggested_followups", [])]
        self.assertTrue(any("JE/2026/7" in query for query in queries))
        self.assertTrue(any("11208SBY" in query for query in queries))
        restricted = build_fastprint_followups("Tampilkan", "reconcile_bank_statement", {},
                                                {**payload, "status": "ACCOUNT_OUTSIDE_SCOPE"}, ctx, {"company_id": 3})
        self.assertEqual(restricted, [])

    async def test_poc_tools_generate_grounded_followups_and_empty_on_no_data_or_error(self):
        cases = [
            (
                "Tampilkan laporan laba rugi",
                _tool("get_profit_and_loss", "accounting", "accounting.view_financial_reports"),
                {"date_to": "2026-11-30"},
                {"company_id": 3, "summary": {"net_profit": 1500000}},
                "Cek Neraca",
            ),
            (
                "Tampilkan jurnal",
                _tool("get_journal_entries", "accounting", "accounting.view_ledger"),
                {},
                {"company_id": 3, "total_count": 2, "entries": [{"id": 10, "number": "BSH/2026/02010"}]},
                "BSH/2026/02010",
            ),
            (
                "Cek stok menipis",
                _tool("get_low_stock_alerts", "inventory"),
                {},
                {"company_id": 3, "alerts": [{"product_id": 1, "sku": "PCLS-001", "name": "Tinta DTF"}]},
                "PCLS-001",
            ),
            (
                "Analisis fast moving dan restock",
                _tool("get_inventory_velocity_forecast", "inventory"),
                {},
                {"company_id": 3, "restock_recommendations": [{"product_id": 2, "code": "2610128", "name": "HEAD"}]},
                "2610128",
            ),
            (
                "Produk terlaris bulan ini",
                _tool("get_top_selling_products", "sales"),
                {},
                {"company_id": 3, "products": [{"product_id": 3, "code": "2610128", "name": "HEAD L210"}]},
                "2610128",
            ),
        ]
        user_ctx = {"user_roles": ["admin"], "authorized_company_ids": [3, 4]}
        session_ctx = {"company_id": 3}

        for query, tool, args, result, expected_token in cases:
            with self.subTest(tool=tool.name):
                post = await fastprint_post_tool_hook(query, tool, args, result, user_ctx, session_ctx)
                chips = post.ui_metadata.get("suggested_followups") or []
                self.assertTrue(1 <= len(chips) <= 4)
                self.assertTrue(any(expected_token in chip["label"] or expected_token in chip["query"] for chip in chips))
                for chip in chips:
                    self.assertEqual(set(chip), {"label", "query", "icon"})

                empty_post = await fastprint_post_tool_hook(
                    query, tool, args, {"company_id": 3, "entries": [], "alerts": [], "products": []}, user_ctx, session_ctx
                )
                self.assertEqual(empty_post.ui_metadata.get("suggested_followups", []), [])

                err_post = await fastprint_post_tool_hook(
                    query, tool, args, {"error": "ERP unreachable"}, user_ctx, session_ctx
                )
                self.assertEqual(err_post.ui_metadata.get("suggested_followups", []), [])

        # Multi-company top selling products also yields follow-ups without "Semua cabang" expansion
        mc_post = await fastprint_post_tool_hook(
            "Produk terlaris semua cabang",
            _tool("get_top_selling_products", "sales"),
            {},
            {
                "is_multi_company": True,
                "company_ids": [3, 4],
                "products": [{"product_id": 3, "code": "2610128", "name": "HEAD L210", "total_qty": 10, "total_revenue": 1000}],
            },
            user_ctx,
            {"company_id": 3, "company_ids": [3, 4]},
        )
        mc_chips = mc_post.ui_metadata.get("suggested_followups") or []
        self.assertTrue(mc_chips)
        self.assertFalse(any("semua cabang" in chip["query"].lower() for chip in mc_chips))

    def test_shared_validator_enforces_rbac_company_grounding_and_schema(self):
        ctx = FollowupContext(
            query="Cek stok menipis",
            eligible_tools=frozenset({"get_low_stock_alerts", "get_inventory_velocity_forecast", "get_stock_level", "get_top_selling_products"}),
            user_roles=("inventory.viewer",),
            authorized_company_ids=(3,),
            active_company_ids=(3,),
            tool_runs=(
                ToolRunEvidence(
                    "get_low_stock_alerts",
                    {},
                    {"alerts": [{"sku": "PCLS-001", "name": "Tinta DTF"}], "entries": [{"number": "BSH/2026/02010"}]},
                ),
            ),
        )
        raw_items = [
            # Unauthorized by RBAC (deterministic target_tool and LLM natural-language/raw tool)
            make_followup_chip("Laba Rugi", "Tampilkan laba rugi", target_tool="get_profit_and_loss"),
            {"label": "Neraca", "query": "Tampilkan neraca keuangan"},
            {"label": "Raw PnL", "query": "get_profit_and_loss"},
            # Unauthorized branch scope (Surabaya=7 and all branches when authorized=(3,))
            {"label": "Surabaya", "query": "Cek stok menipis di cabang Surabaya"},
            {"label": "Semua", "query": "Cek forecast restock semua cabang"},
            # Raw eligible tool chooses safe sample query (skips Surabaya sample!)
            {"label": "Low stock", "query": "get_low_stock_alerts"},
            # Ungrounded document number, fake SKU code, and template placeholders
            {"label": "Fake Doc", "query": "Cek jurnal INV/2026/9999"},
            {"label": "Fake SKU", "query": "Cek stok produk SKU-999"},
            {"label": "Fake Code", "query": "Cek stok SKU 999999"},
            {"label": "Template", "query": "Cek stok [Nama Produk]"},
            {"label": "Placeholder", "query": "account_id=BCA_ID"},
            # Grounded valid chips + duplicate query + 5th overflow check
            {"label": "Grounded SKU", "query": "Cek detail stok produk PCLS-001"},
            {"label": "Grounded SKU dup", "query": "cek detail stok produk pcls-001"},
            {"label": "Forecast", "query": "Cek analisis fast moving dan rekomendasi restock"},
            {"label": "Top", "query": "Tampilkan 10 produk terlaris bulan ini"},
            {"label": "Extra", "query": "Tampilkan ringkasan total omzet penjualan"},
        ]
        cleaned = sanitize_fastprint_followups(raw_items, ctx)
        queries = [item["query"] for item in cleaned]
        self.assertEqual(len(cleaned), 4)
        self.assertNotIn("Tampilkan laba rugi", queries)
        self.assertNotIn("Tampilkan neraca keuangan", queries)
        self.assertFalse(any("surabaya" in q.lower() for q in queries))
        self.assertFalse(any("semua cabang" in q.lower() for q in queries))
        self.assertFalse(any("INV/2026/9999" in q for q in queries))
        self.assertFalse(any("SKU-999" in q for q in queries))
        self.assertFalse(any("999999" in q for q in queries))
        self.assertIn("cek alert low stock di bawah batas minimum reorder point", queries)
        self.assertIn("Cek detail stok produk PCLS-001", queries)

    def test_followup_builder_exception_does_not_break_primary_result(self):
        with patch("app.agents.fastprint_erp.followups.POC_FOLLOWUP_BUILDERS", {"get_profit_and_loss": Mock(side_effect=RuntimeError("boom"))}):
            chips = build_fastprint_followups(
                "Laba rugi",
                "get_profit_and_loss",
                {},
                {"company_id": 3, "summary": {"net_profit": 100}},
                {"user_roles": ["admin"], "authorized_company_ids": [3]},
                {"company_id": 3},
            )
        self.assertEqual(chips, [])


class FastPrintFollowupIntegrationTests(unittest.TestCase):
    def setUp(self):
        chat_rate_limiter.reset()
        self.addCleanup(chat_rate_limiter.reset)
        self.enterContext(
            patch.multiple(
                settings,
                ORCHESTRATOR_ENGINE="v2",
                REQUIRE_SERVICE_KEY=True,
                INTERNAL_SERVICE_KEY="contract-key",
                REQUIRE_USER_TOKEN=True,
                RATE_LIMIT_ENABLED=False,
                DYNAMIC_TOOL_RETRIEVAL_ENABLED=False,
            )
        )
        self.model = Mock(ainvoke=AsyncMock())
        self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))
        self.erp = self.enterContext(
            patch("app.agents.fastprint_erp.django_client.DjangoCoreClient.execute_tool", new_callable=AsyncMock)
        )
        self.client = self.enterContext(TestClient(app))
        self.headers = {"X-Internal-Service-Key": "contract-key", "Authorization": "Bearer jwt-user"}

    def _chat(self, query: str, *, stream: bool = False, **kwargs):
        payload = {"query": query, "user_roles": ["admin"], "authorized_company_ids": [3, 4], "company_id": 3, **kwargs}
        return self.client.post("/api/v1/chat" + ("/stream" if stream else ""), headers=self.headers, json=payload)

    def test_deterministic_report_returns_followups_with_one_llm_call_and_sse_parity(self):
        self.erp.return_value = {"company_id": 3, "summary": {"net_profit": 2500000}}
        self.model.ainvoke.side_effect = [_call("get_profit_and_loss"), _call("get_profit_and_loss")]

        plain = self._chat("Tampilkan laporan laba rugi")
        self.assertEqual(plain.status_code, 200)
        self.assertEqual(plain.headers["X-Orchestrator-LLM-Calls"], "1")
        body = plain.json()
        self.assertIn("Rp 2.500.000,00", body["final_answer"])
        self.assertGreaterEqual(len(body["suggested_followups"]), 2)
        self.assertTrue(any(chip["label"] == "Cek Neraca" for chip in body["suggested_followups"]))

        stream = self._chat("Tampilkan laporan laba rugi", stream=True)
        self.assertEqual(stream.status_code, 200)
        events = _parse_sse(stream.text)
        complete = [payload for name, payload in events if name == "complete"][0]
        self.assertEqual(complete["suggested_followups"], body["suggested_followups"])

    def test_empty_fast_moving_with_restock_data_stays_valid_and_returns_followups(self):
        self.erp.return_value = {
            "company_id": 3,
            "fast_moving": [],
            "slow_moving": [],
            "restock_recommendations": [{"product_id": 2, "code": "2610128", "name": "HEAD"}],
        }
        self.model.ainvoke.side_effect = [
            _call("get_inventory_velocity_forecast"),
            AIMessage(content="Ada rekomendasi restock untuk produk 2610128."),
        ]

        response = self._chat("Analisis fast moving dan rekomendasi restock")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["verification_status"], "VALID")
        self.assertTrue(body["suggested_followups"])
        self.assertTrue(any("2610128" in chip["label"] or "2610128" in chip["query"]
                            for chip in body["suggested_followups"]))

    def test_llm_clarification_respects_rbac_and_company_scope(self):
        self.model.ainvoke.return_value = AIMessage(
            content=(
                "[[CLARIFICATION]] Laporan atau stok apa yang ingin Anda cek?\n"
                "```json:followups\n"
                '[{"label":"Laba Rugi","query":"Tampilkan laporan laba rugi bulan ini"},'
                '{"label":"Surabaya","query":"Cek stok menipis di cabang Surabaya"},'
                '{"label":"Stok menipis","query":"Daftar produk stok menipis bulan ini"}]\n'
                "```"
            )
        )
        res = self._chat(
            "Cek data",
            user_roles=["inventory.viewer"],
            authorized_company_ids=[3],
            company_id=3,
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["needs_clarification"])
        self.assertEqual(
            body["suggested_followups"],
            [{"label": "Stok menipis", "query": "Daftar produk stok menipis bulan ini", "icon": "fa-arrow-right"}],
        )
