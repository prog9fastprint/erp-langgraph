import unittest
from unittest.mock import AsyncMock, Mock

from pydantic import BaseModel

from app.agents.fastprint_erp.formatters import format_report
from app.agents.fastprint_erp.hooks import (
    fastprint_attachment_pre_hook,
    fastprint_branch_scope_pre_hook,
    fastprint_post_tool_hook,
    sanitize_fastprint_followups,
)
from app.framework.spec import ToolDefinition


def tool(name):
    return ToolDefinition(name, name, BaseModel, domain="accounting")


class FastPrintHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_sticky_scope_and_exact_journal_reset(self):
        ctx = {"company_id": 3, "authorized_company_ids": [3, 4]}
        initial = await fastprint_branch_scope_pre_hook("Saldo di mainstore", ctx, {})
        self.assertEqual(initial.session_context["company_id"], 4)
        self.assertIn("WIB", initial.prompt_context)
        sticky = await fastprint_branch_scope_pre_hook("Coba rincikan", ctx, initial.session_context)
        self.assertEqual(sticky.session_context["company_id"], 4)
        hq = await fastprint_branch_scope_pre_hook("Cek BSH/2026/02010", ctx, sticky.session_context)
        self.assertEqual(hq.session_context["company_id"], 3)
        denied = await fastprint_branch_scope_pre_hook("Saldo di mainstore", {"authorized_company_ids": [3]}, {})
        self.assertEqual(denied.ui_metadata["verification_status"], "ERROR")

    async def test_company_scope_is_independent_of_warehouse_scope(self):
        ctx = {"company_id": 4, "authorized_company_ids": [3, 4, 5]}
        for phrase in ("semua cabang", "semua company", "disemua company"):
            scope = await fastprint_branch_scope_pre_hook(f"Cek stok SKU 2610128 {phrase}", ctx, {})
            self.assertEqual(scope.session_context["company_ids"], [3, 4, 5])
        for phrase, expected in (
            ("di Head Office, semua gudang dan lokasi", [3]),
            ("di Head Office dan Main Store", [3, 4]),
            ("bukan semua company, hanya Head Office", [3]),
            ("semua gudang", [4]),
        ):
            scope = await fastprint_branch_scope_pre_hook(f"Cek stok SKU 2610128 {phrase}", ctx, {})
            self.assertEqual(scope.session_context["company_ids"], expected)
        no_grants = await fastprint_branch_scope_pre_hook("Stok SKU 2610128 semua cabang", {"company_id": 4}, {})
        self.assertEqual(no_grants.ui_metadata["verification_status"], "CLARIFICATION")

    async def test_pdf_inspection_and_followup(self):
        connector = Mock(execute_tool=AsyncMock(return_value={
            "mode": "inspect", "statement_meta": {"bank_code": "BCA", "saldo_akhir": 5000},
            "suggested_clarifications": [{"label": "Bad", "query": "account_id=BCA_ID"}],
        }))
        attachment = {"filename": "bank.pdf", "file_path": "aiassistant_uploads/t1/bank.pdf"}
        context = {"attachments": [attachment], "authorized_company_ids": [3, 4], "user_token": "user"}
        result = await fastprint_attachment_pre_hook("", context, {"company_id": 3}, connector=connector)
        self.assertIn("Rp 5.000,00", result.short_circuit_answer)
        self.assertTrue(result.ui_metadata["needs_clarification"])
        self.assertEqual(result.ui_metadata["suggested_followups"][-1]["label"], "Semua cabang")
        call = connector.execute_tool.await_args.args
        self.assertEqual(call[1], {"mode": "inspect"})
        self.assertEqual(call[2]["user_token"], "user")
        follow = await fastprint_attachment_pre_hook(
            "Rekonsiliasi rekening koran", {}, result.session_context, connector=connector,
        )
        self.assertEqual(follow.pinned_tools, ("reconcile_bank_statement",))
        self.assertEqual(follow.session_context["tool_context"]["bank_statement_attachment"], attachment)

    async def test_duplicate_document_chips_and_raw_tool_sanitizer(self):
        post = await fastprint_post_tool_hook("Cek jurnal", tool("get_journal_entries"), {}, {
            "error": "DUPLICATE_DOCUMENT_BRANCHES", "entry_number": "BSH/2026/02010", "matching_company_ids": [3, 4],
        }, {}, {})
        self.assertTrue(post.ui_metadata["needs_clarification"])
        self.assertEqual(len(post.ui_metadata["suggested_followups"]), 2)
        chips = sanitize_fastprint_followups([
            {"label": "Kesehatan", "query": "get_account_health"},
            {"label": "BCA", "query": "account_id=BCA_ID"},
        ])
        self.assertEqual(len(chips), 1)
        self.assertNotIn("get_account_health", chips[0]["query"])

    async def test_links_and_pagination_use_resolved_scope(self):
        result = {
            "company_id": 4, "total_count": 20,
            "entries": [{"id": 10, "number": "BSH/2026/02010"}],
        }
        post = await fastprint_post_tool_hook(
            "Tampilkan jurnal", tool("get_journal_entries"), {"company_id": 99, "limit": 1, "status": "posted"},
            result, {}, {},
        )
        self.assertEqual(post.ui_metadata["entity_links"][0]["company_id"], 4)
        table = post.ui_metadata["table_query_meta"]
        self.assertEqual(table["company_id"], 4)
        self.assertEqual(table["params"], {"status": "posted"})

    async def test_analytical_followup_defers_to_model(self):
        post = await fastprint_post_tool_hook(
            "Kenapa laba bersih turun?", tool("get_profit_and_loss"), {},
            {"company_id": 4, "summary": {"net_profit": 1234}}, {}, {},
        )
        self.assertIsNone(post.deterministic_answer)

    def test_financial_reports_do_not_fill_missing_numbers(self):
        data = {
            "summary": {"net_profit": 2000},
            "breakdown": [{"group_name": "Other", "types": [
                {"type_name": "Expense", "accounts": [{"account_code": "5550", "balance": 100}]},
            ]}],
        }
        pnl = format_report("get_profit_and_loss", data)
        self.assertIn("Beban Lain-Lain", pnl)
        self.assertIn("Rp 2.000,00", pnl)
        self.assertNotIn("Rp 0,00", pnl)
        balance = format_report("get_balance_sheet", {
            "summary": {"net_balance_check": {"is_balanced": False}},
            "unbalanced_entries": [{"number": "BSH/2026/02010", "difference": 91}],
        })
        self.assertIn("Jurnal tidak seimbang", balance)
        self.assertIn("BSH/2026/02010", balance)
        self.assertIn("Rp 91,00", balance)

    def test_multi_bank_and_sales_render_real_branch_data(self):
        report = format_report("get_bank_reconciliation_summary", {
            "is_multi_company": True, "company_ids": [3, 4, 5, 6],
            "multi_company_results": {
                3: {"summary": {"bank_statement_balance": 1200}},
                4: {"summary": {"difference": 0}},
            },
        })
        self.assertIn("Semua Cabang", report)
        self.assertIn("Rp 1.200,00", report)
        self.assertIn("Rp 0,00", report)
        sales = format_report("get_sales_summary", {
            "is_multi_company": True, "company_ids": [3, 4],
            "confirmed_metrics": {"realized_revenue": 9000},
            "by_branch": [{"company_id": 4, "order_count": 2, "total_revenue": 3000}],
        })
        self.assertIn("Rp 9.000,00", sales)
        self.assertIn("Rp 3.000,00", sales)

    async def test_attachment_hook_excludes_reconcile_without_pdf(self):
        connector = Mock(execute_tool=AsyncMock())
        no_pdf = await fastprint_attachment_pre_hook(
            "tolong rekonsil bank bca LIM A TJUA 5120627653", {}, {"company_id": 3}, connector=connector,
        )
        self.assertEqual(no_pdf.excluded_tools, ("reconcile_bank_statement",))
        with_pdf = await fastprint_attachment_pre_hook(
            "cek saldo kas", {}, {"company_id": 3, "thread_attachments": [{"filename": "bca.pdf", "file_path": "u/bca.pdf"}]},
            connector=connector,
        )
        self.assertEqual(with_pdf.excluded_tools, ())
