import unittest
from unittest.mock import AsyncMock, Mock

from pydantic import BaseModel

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, resolve_all_branch_company_ids
from app.agents.fastprint_erp.formatters import format_report
from app.agents.fastprint_erp.hooks import (
    fastprint_attachment_pre_hook,
    fastprint_branch_scope_pre_hook,
    fastprint_post_tool_hook,
    resolve_requested_scope,
    sanitize_fastprint_followups,
)
from app.framework.spec import ToolDefinition


def tool(name):
    return ToolDefinition(name, name, BaseModel, domain="accounting")


class FastPrintHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_company_and_comparative_branch_phrases_resolve_all_when_unqualified(self):
        for query in (
            "Cek omzet all company bulan ini",
            "Cek omzet seluruh company bulan ini",
            "Cek penjualan lintas cabang",
            "Cek penjualan antar company",
            "Cek transfer antarcabang yang belum diterima",
            "Cek penjualan semua outlet",
            "Cabang mana yang memiliki customer aktif terbanyak?",
            "Bandingkan cabang berdasarkan omzet",
            "Analisis penjualan antar cabang",
            "Tren penjualan lintas company",
        ):
            with self.subTest(query=query):
                ids, all_branches = resolve_all_branch_company_ids(query)
                self.assertTrue(all_branches)
                self.assertEqual(set(ids), set(COMPANY_NAME_MAP))

    async def test_comparative_branch_phrase_keeps_explicit_named_branches(self):
        ids, pinned = resolve_requested_scope(
            "Dari Bandung dan Surabaya, cabang mana yang omzetnya lebih tinggi?",
            {"company_id": 4, "authorized_company_ids": [3, 4, 5, 6, 7]},
            {},
        )
        self.assertEqual(ids, [6, 7])
        self.assertTrue(pinned)

        for query in (
            "Bandingkan antar cabang Bandung dan Surabaya",
            "Bandingkan antarcabang Bandung dan Surabaya",
            "Analisis penjualan lintas cabang Bandung dan Surabaya",
        ):
            with self.subTest(query=query):
                ids, all_branches = resolve_all_branch_company_ids(query)
                self.assertEqual(ids, [6, 7])
                self.assertFalse(all_branches)

        ids, all_branches = resolve_all_branch_company_ids(
            "Bandingkan antar cabang Bandung dan Surabaya dengan seluruh cabang lainnya"
        )
        self.assertTrue(all_branches)
        self.assertEqual(set(ids), set(COMPANY_NAME_MAP))

    async def test_cross_company_restriction_explains_erp_permission_boundary(self):
        result = await fastprint_post_tool_hook(
            "Cek dokumen SO/2026/00123", tool("get_sales_orders"), {},
            {
                "cross_company_restricted": True,
                "found_company_name": "Surabaya",
                "original_company_name": "Main Store",
                "original_company_id": 4,
                "found_company_id": 7,
            }, {}, {},
        )
        self.assertIn(
            "Akun ERP Anda belum memiliki hak akses untuk cabang Surabaya. "
            "Hubungi administrator ERP bila memerlukan akses cabang ini.",
            result.deterministic_answer,
        )
        self.assertNotIn("navbar", result.deterministic_answer.lower())
        self.assertNotIn("centang", result.deterministic_answer.lower())

    async def test_payload_selection_and_sticky_scope_follow_navbar_changes(self):
        context = {
            "company_id": 4,
            "company_ids": [3, 4, 5],
            "authorized_company_ids": [3, 4, 5, 6, 7],
        }
        initial = await fastprint_branch_scope_pre_hook("Ringkas penjualan", context, {})
        self.assertEqual(initial.session_context["company_ids"], [3, 4, 5])
        self.assertEqual(initial.session_context["payload_company_ids"], [3, 4, 5])
        self.assertEqual(initial.session_context["payload_company_id"], 4)
        self.assertFalse(initial.session_context["branch_pinned"])

        narrowed = await fastprint_branch_scope_pre_hook(
            "Cek penjualan di Surabaya", context, initial.session_context,
        )
        self.assertEqual(narrowed.session_context["company_ids"], [7])
        self.assertTrue(narrowed.session_context["branch_pinned"])

        followup = await fastprint_branch_scope_pre_hook(
            "Berapa jumlah ordernya?", context, narrowed.session_context,
        )
        self.assertEqual(followup.session_context["company_ids"], [7])
        self.assertTrue(followup.session_context["branch_pinned"])

        changed = await fastprint_branch_scope_pre_hook(
            "Lanjutkan ringkasan", {**context, "company_ids": [3, 4]}, followup.session_context,
        )
        self.assertEqual(changed.session_context["company_ids"], [3, 4])
        self.assertFalse(changed.session_context["branch_pinned"])

    async def test_empty_navbar_selection_change_replaces_previous_default_scope(self):
        context = {"company_id": 4, "company_ids": [], "authorized_company_ids": [3, 4]}
        initial = await fastprint_branch_scope_pre_hook("Ringkas penjualan", context, {})
        self.assertEqual(initial.session_context["company_ids"], [4])
        self.assertEqual(initial.session_context["payload_company_ids"], [])

        changed = await fastprint_branch_scope_pre_hook(
            "Lanjutkan ringkasan",
            {**context, "company_ids": [3, 4]},
            initial.session_context,
        )
        self.assertEqual(changed.session_context["company_ids"], [3, 4])
        self.assertFalse(changed.session_context["branch_pinned"])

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

    async def test_pdf_inspection_requires_trust_bank_role_and_company_grant(self):
        connector = Mock(execute_tool=AsyncMock(return_value={"mode": "inspect"}))
        attachment = {"filename": "bank.pdf", "attachment_id": "bank"}
        trusted_context = {
            "attachments": [attachment],
            "attachments_trusted": True,
            "user_roles": ["accounting.view_bank"],
            "authorized_company_ids": [3],
        }
        for overrides, session in (
            ({"user_roles": None}, {"company_id": 3}),
            ({"user_roles": []}, {"company_id": 3}),
            ({"user_roles": ["sales.view_orders"]}, {"company_id": 3}),
            ({"attachments_trusted": False}, {"company_id": 3}),
            ({"attachments_trusted": None}, {"company_id": 3}),
            ({"attachments_trusted": 1}, {"company_id": 3}),
            ({"authorized_company_ids": None}, {"company_id": 3}),
            ({"authorized_company_ids": []}, {"company_id": 3}),
            ({"authorized_company_ids": [4]}, {"company_id": 3}),
            ({"authorized_company_ids": [3, True]}, {"company_id": 3}),
            ({}, {}),
            ({"authorized_company_ids": [1]}, {"company_id": True}),
        ):
            with self.subTest(overrides=overrides, session=session):
                result = await fastprint_attachment_pre_hook(
                    "", {**trusted_context, **overrides}, session, connector=connector,
                )
                self.assertEqual(result.ui_metadata.get("verification_status"), "ERROR")
                self.assertTrue(result.short_circuit_answer)
                self.assertIn("reconcile_bank_statement", result.excluded_tools)

        connector.execute_tool.assert_not_awaited()

    async def test_pdf_inspection_and_followup(self):
        connector = Mock(execute_tool=AsyncMock(return_value={
            "mode": "inspect", "statement_meta": {"bank_code": "BCA", "saldo_akhir": 5000},
            "suggested_clarifications": [{"label": "Bad", "query": "account_id=BCA_ID"}],
        }))
        attachment = {"filename": "bank.pdf", "file_path": "aiassistant_uploads/t1/bank.pdf"}
        context = {
            "attachments": [attachment], "attachments_trusted": True,
            "authorized_company_ids": [3, 4], "user_roles": ["accounting.view_bank"], "user_token": "user",
        }
        result = await fastprint_attachment_pre_hook(
            "[Berkas Dilampirkan: bank.pdf] Mohon periksa dan bantu analisis berkas ini.",
            context, {"company_id": 3}, connector=connector,
        )
        self.assertIn("Rp 5.000,00", result.short_circuit_answer)
        self.assertTrue(result.ui_metadata["needs_clarification"])
        self.assertEqual(result.ui_metadata["suggested_followups"][-1]["label"], "Semua cabang")
        call = connector.execute_tool.await_args.args
        self.assertEqual(call[1], {"mode": "inspect"})
        self.assertEqual(call[2]["user_token"], "user")
        follow = await fastprint_attachment_pre_hook(
            "Rekonsiliasi rekening koran", {**context, "attachments": []},
            {"company_id": 3, **result.session_context}, connector=connector,
        )
        self.assertEqual(follow.pinned_tools, ("reconcile_bank_statement",))
        summary = await fastprint_attachment_pre_hook(
            "Ringkasan rekonsiliasi bank", {**context, "attachments": []},
            {"company_id": 3, **result.session_context}, connector=connector,
        )
        self.assertEqual(summary.pinned_tools, ("reconcile_bank_statement",))
        database_only = await fastprint_attachment_pre_hook(
            "Ringkasan rekonsiliasi bank dari database saja", {**context, "attachments": []},
            {"company_id": 3, **result.session_context}, connector=connector,
        )
        self.assertIn("reconcile_bank_statement", database_only.excluded_tools)
        self.assertNotIn("get_bank_reconciliation_summary", database_only.excluded_tools)
        for query in ("apa datanya sudah cocok", "coba di semua company yang cocok", "bagaimana hasilnya"):
            follow = await fastprint_attachment_pre_hook(
                query, {**context, "attachments": [], "history": [
                    {"role": "assistant", "content": "### Rekening Koran BCA"},
                ]}, {"company_id": 3, **result.session_context}, connector=connector,
            )
            self.assertEqual(follow.pinned_tools, ("reconcile_bank_statement",))
            self.assertEqual(follow.excluded_tools, ("get_bank_reconciliation_summary",))
        manual = await fastprint_attachment_pre_hook(
            "MUTASI CR 150000 dan MUTASI DB 50000", {**context, "attachments": []},
            {"company_id": 3, **result.session_context}, connector=connector,
        )
        self.assertEqual(manual.excluded_tools, ("reconcile_bank_statement",))
        self.assertEqual(follow.session_context["tool_context"]["bank_statement_attachment"], attachment)

    async def test_pdf_outside_scope_is_rendered_without_ledger_metrics(self):
        result = await fastprint_post_tool_hook("coba rekonsil", tool("reconcile_bank_statement"), {}, {
            "status": "ACCOUNT_OUTSIDE_SCOPE",
            "cross_company_restricted": True,
            "statement_meta": {"bank_code": "BCA", "account_number": "5122602222"},
            "detected_branches": [{"company_id": 5, "company_name": "Makassar"}],
        }, {}, {})
        self.assertEqual(result.ui_metadata["verification_status"], "EMPTY")
        self.assertEqual(result.ui_metadata["entity_links"], [])
        self.assertIn("Makassar", result.deterministic_answer)
        self.assertIn("Select Company", result.deterministic_answer)
        self.assertNotIn("Buku Besar ERP", result.deterministic_answer)

    def test_pdf_report_renders_structured_findings_and_adjustments(self):
        answer = format_report("reconcile_bank_statement", {
            "statement_meta": {"bank_code": "BCA"},
            "summary": {"matched_count": 4, "bank_total_cr": 125000},
            "root_cause_findings": [{
                "type": "SAME_ACCOUNT_CONTRA", "title": "Kesalahan Input Jurnal",
                "total_amount": 25000, "total_credit": 25000,
                "items": [{"date": "2026-10-05", "debit": 25000, "credit": 25000,
                           "number": "JE/123", "account_code": "11201MDN", "clean_label": "PURBA"}],
            }],
            "recommended_adjustments": [{"tanggal": "2026-10-05", "nominal": 25000}],
        })
        for text in ("Temuan Akar Masalah (Penyebab Selisih)", "1. **Kesalahan Input Jurnal**",
                     "05/10", "JE/123", "11201MDN", "PURBA", "Cocok 4", "Rekomendasi Jurnal Penyesuaian"):
            self.assertIn(text, answer)

    async def test_multi_branch_inventory_reports_keep_branch_records_and_partial_scope(self):
        cases = (
            ("get_low_stock_alerts", {"alerts": [{"code": "SKU-1", "qty_on_hand": 2}]}, "SKU-1"),
            ("get_transfers", {"transfers": [{
                "ref": "WH/OUT/1", "lines": [{"product_code": "SKU-1", "quantity": 4}],
            }]}, "SKU-1"),
            ("get_stock_adjustments", {"adjustments": [{"reference": "ADJ/1", "difference": -2}]}, "ADJ/1"),
            ("get_inventory_velocity_forecast", {
                "restock_recommendations": [{"code": "SKU-1", "name": "Kertas", "days_of_cover": 1}],
            }, "SKU-1"),
        )
        for tool_name, branch_data, marker in cases:
            with self.subTest(tool=tool_name):
                result = {
                    "is_multi_company": True,
                    "company_ids": [3, 7],
                    "unauthorized_companies": [7],
                    "multi_company_results": {
                        3: {"company_id": 3, "company_name": "Bandung", **branch_data},
                        7: {"company_id": 7, "company_name": "Restricted", **branch_data},
                    },
                }
                answer = format_report(tool_name, result)
                self.assertIsNotNone(answer)
                self.assertIn("Bandung", answer)
                self.assertIn(marker, answer)
                self.assertIn("Akses ke cabang ini tidak tersedia.", answer)
                self.assertIn("total lintas cabang tidak dihitung", answer)
                self.assertNotIn("Restricted", answer)

        result = {
            "is_multi_company": True,
            "company_ids": [3],
            "multi_company_results": {
                3: {"company_id": 3, "company_name": "Bandung", "restock_recommendations": [
                    {"code": "SKU-1", "auth_token": "secret-value"},
                ]},
            },
        }
        post = await fastprint_post_tool_hook(
            "Analisis stok antar cabang", tool("get_inventory_velocity_forecast"), {}, result, {}, {},
        )
        self.assertIsNotNone(post.deterministic_answer)
        self.assertIn("SKU-1", post.deterministic_answer)
        self.assertNotIn("secret-value", post.deterministic_answer)

    async def test_native_consolidated_velocity_report_renders_without_branch_error(self):
        result = {
            "is_multi_company": True,
            "company_ids": [3, 4],
            "multi_company_results": {},
            "group_by": "consolidated",
            "fast_moving": [{"code": "SKU-FAST", "total_qty_sold": 50}],
            "slow_moving": [],
            "restock_recommendations": [{"code": "SKU-LOW", "days_of_cover": 2}],
        }
        post = await fastprint_post_tool_hook(
            "Analisis perputaran stok semua cabang", tool("get_inventory_velocity_forecast"), {}, result, {}, {},
        )
        self.assertIsNotNone(post.deterministic_answer)
        self.assertIn("SKU-FAST", post.deterministic_answer)
        self.assertIn("SKU-LOW", post.deterministic_answer)
        self.assertNotIn("Data cabang gagal diambil.", post.deterministic_answer)

    def test_format_stock_by_company_renders_p2a01_availability_columns(self):
        from app.agents.fastprint_erp.formatters import format_stock_by_company
        answer, status = format_stock_by_company({
            "company_ids": [3],
            "unauthorized_companies": [],
            "requested_stock_codes": ["SKU-1"],
            "multi_company_results": {
                3: {
                    "company_id": 3,
                    "company_name": "Head Office",
                    "products": [{
                        "code": "SKU-1",
                        "qty_on_hand": 20,
                        "reserved_qty": 5,
                        "free_qty": 15,
                        "incoming_qty": 10,
                        "days_of_cover": 7.5,
                        "priority": "MEDIUM",
                        "breakdown": [{"warehouse_name": "WH Pusat", "location_name": "Stock"}],
                    }],
                },
            },
        })
        self.assertEqual(status, "VALID")
        for col in ("Reserved", "Bebas", "Incoming", "Cover (hari)", "Prioritas", "MEDIUM", "7,5"):
            self.assertIn(col, answer)

    def test_p2a_medium_text_utils_entity_links_and_schema_guards(self):
        from pydantic import ValidationError
        from app.agents.fastprint_erp.entity_links import build_entity_links_for_tool
        from app.agents.fastprint_erp.schemas import (
            BranchRebalancingSuggestionsFilterSchema,
            InventoryVelocityForecastFilterSchema,
        )
        from app.agents.fastprint_erp.text_utils import resolve_tool_record_count

        self.assertEqual(
            resolve_tool_record_count({
                "total_suggestions": 0,
                "summary": {"total_transfer_units": 0, "total_estimated_po_savings": 0.0},
                "suggestions": [],
            }),
            0,
        )
        for tool_name, payload in (
            ("get_branch_rebalancing_suggestions", {"suggestions": [{"product_id": 10, "code": "SKU-10"}]}),
            ("get_stockout_recurrence", {"items": [{"product_id": 11, "code": "SKU-11", "company_id": 4}]}),
            ("simulate_promo_stock", {"items": [{"product_id": 12, "code": "SKU-12", "company_id": 4}]}),
        ):
            links = build_entity_links_for_tool(tool_name, payload, company_id=3)
            self.assertEqual(len(links), 1)
            self.assertIn("/inventory/product-variants/", links[0]["url"])

        with self.assertRaises(ValidationError):
            InventoryVelocityForecastFilterSchema(compare_date_from="bad-date")
        with self.assertRaises(ValidationError):
            BranchRebalancingSuggestionsFilterSchema(deficit_cover_days=30, surplus_cover_days=20)

    def test_summary_without_bank_statement_does_not_present_statement_balance_as_zero(self):
        answer = format_report("get_bank_reconciliation_summary", {
            "statement_found": False,
            "summary": {"bank_statement_balance": 0, "erp_book_balance": 125000, "difference": -125000},
        })
        self.assertIn("Data BankStatement belum tersedia", answer)
        self.assertNotIn("Rp 0,00", answer)
        self.assertIn("Rp 125.000,00", answer)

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

    async def test_analytical_reconciliation_respects_scope_and_inspection(self):
        query = "Kenapa selisih terjadi?"
        for name in ("reconcile_bank_statement", "get_bank_reconciliation_summary"):
            with self.subTest(tool=name):
                complete = await fastprint_post_tool_hook(
                    query, tool(name), {}, {"mode": "reconcile", "summary": {"difference": 10},
                                           "llm_digest": {"summary": {"difference": 10}},
                                           "checksum_gate": {"passed": True}}, {}, {},
                )
                self.assertIsNone(complete.deterministic_answer)
                if name == "reconcile_bank_statement":
                    without_digest = await fastprint_post_tool_hook(
                        query, tool(name), {}, {"mode": "reconcile", "summary": {"difference": 10}}, {}, {},
                    )
                    self.assertIsNotNone(without_digest.deterministic_answer)
                for guard in ({"mode": "inspect"}, {"status": "ACCOUNT_OUTSIDE_SCOPE"},
                              {"cross_company_restricted": True, "found_company_name": "Cabang",
                               "original_company_name": "Cabang aktif", "original_company_id": 3,
                               "found_company_id": 4}, {"unauthorized_companies": [4]}):
                    post = await fastprint_post_tool_hook(query, tool(name), {}, {
                        "mode": "reconcile", "summary": {"difference": 10}, "llm_digest": {"summary": {}},
                        "checksum_gate": {"passed": True}, **guard,
                    }, {}, {})
                    self.assertIsNotNone(post.deterministic_answer)
                if name == "reconcile_bank_statement":
                    failed = await fastprint_post_tool_hook(query, tool(name), {}, {
                        "mode": "reconcile", "summary": {"difference": 10}, "llm_digest": {"summary": {}},
                        "checksum_gate": {"passed": False}, "status": "KLOP_100",
                    }, {}, {})
                    self.assertIn("belum terverifikasi", failed.deterministic_answer.lower())
                    self.assertNotIn("KLOP 100%", failed.deterministic_answer)

    async def test_reconciliation_export_metadata_uses_thread_attachment_and_safe_params(self):
        post = await fastprint_post_tool_hook(
            "Rekonsiliasi", tool("reconcile_bank_statement"),
            {"pdf_path": "secret.pdf", "window_days": 4},
            {"company_id": 3, "mode": "reconcile", "statement_meta": {"total_rows": 2},
             "recommended_adjustments": [{"nominal": 10}]}, {},
            {"company_id": 3, "tool_context": {"bank_statement_attachment": {"attachment_id": "abcdef123456"}}},
        )
        meta = post.ui_metadata["table_query_meta"]
        self.assertEqual(meta["attachment_id"], "abcdef123456")
        self.assertEqual(meta["params"], {"window_days": 4})
        self.assertEqual(meta["create_journal_url"], "/accounting/journal_entries_add")

    async def test_analytical_followup_keeps_partial_financial_report_deterministic(self):
        post = await fastprint_post_tool_hook(
            "Kenapa laba bersih turun?", tool("get_profit_and_loss"), {}, {
                "company_id": 3, "company_ids": [3, 4], "is_multi_company": True,
                "multi_company_results": {3: {"summary": {"net_profit": 1234}}},
                "unauthorized_companies": [4],
            }, {}, {},
        )
        self.assertIn("Rp 1.234,00", post.deterministic_answer)
        self.assertIn("Total tidak dapat dihitung", post.deterministic_answer)
        self.assertNotIn("| Total |", post.deterministic_answer)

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
        self.assertIn("Sebagian Cabang (2/4 berhasil)", report)
        self.assertIn("Rp 1.200,00", report)
        self.assertIn("Rp 0,00", report)
        sales = format_report("get_sales_summary", {
            "is_multi_company": True, "company_ids": [3, 4],
            "confirmed_metrics": {"orders_count": 2, "realized_revenue": 9000},
            "by_branch": [{"company_id": 4, "order_count": 2, "total_revenue": 3000}],
        })
        self.assertIn("Rp 9.000,00", sales)
        self.assertIn("Rp 3.000,00", sales)

    def test_sales_summary_renders_customer_metrics_by_branch(self):
        report = format_report("get_sales_summary", {
            "is_multi_company": True,
            "company_ids": [4],
            "confirmed_metrics": {"orders_count": 2, "realized_revenue": 9000},
            "by_branch": [{"company_id": 4, "order_count": 2, "total_revenue": 3000,
                           "active_customers_count": 2, "new_customers_count": 1, "repeat_customers_count": 1}],
        })
        self.assertIn("Customer Aktif", report)
        self.assertIn("Customer Baru (CB)", report)
        self.assertIn("Customer Lama (CL)", report)

    async def test_attachment_hook_excludes_reconcile_without_pdf(self):
        connector = Mock(execute_tool=AsyncMock())
        no_pdf = await fastprint_attachment_pre_hook(
            "tolong rekonsil bank bca LIM A TJUA 5120627653", {}, {"company_id": 3}, connector=connector,
        )
        self.assertEqual(no_pdf.excluded_tools, ("reconcile_bank_statement",))
        with_pdf = await fastprint_attachment_pre_hook(
            "cek saldo kas", {"attachments_trusted": True, "user_roles": ["admin"]},
            {"company_id": 3, "thread_attachments": [{"filename": "bca.pdf", "file_path": "u/bca.pdf"}]},
            connector=connector,
        )
        self.assertEqual(with_pdf.excluded_tools, ())
        self.assertEqual(
            with_pdf.session_context["tool_context"]["bank_statement_attachment"],
            {"filename": "bca.pdf", "file_path": "u/bca.pdf"},
        )

    async def test_pdf_capability_question_injects_role_aware_hint_without_pdf(self):
        connector = Mock(execute_tool=AsyncMock())
        allowed = await fastprint_attachment_pre_hook(
            "apa aku bisa rekonseiliasi dengan upload pdf",
            {"attachments_trusted": True, "user_roles": ["accounting.view_bank"]},
            {"company_id": 3},
            connector=connector,
        )
        self.assertEqual(allowed.excluded_tools, ("reconcile_bank_statement",))
        self.assertIn("mendukung unggah PDF", allowed.prompt_context)

        denied = await fastprint_attachment_pre_hook(
            "apa aku bisa rekonseiliasi dengan upload pdf",
            {"attachments_trusted": True, "user_roles": ["sales.view_orders"]},
            {"company_id": 3},
            connector=connector,
        )
        self.assertEqual(denied.excluded_tools, ("reconcile_bank_statement",))
        self.assertIn("belum memiliki izin akses bank (accounting.view_bank)", denied.prompt_context)
        connector.execute_tool.assert_not_awaited()

    async def test_pdf_variants_typos_filename_selection_and_unrelated_query(self):
        connector = Mock(execute_tool=AsyncMock())
        bca = {"filename": "bca_apr.pdf", "file_path": "u/bca_apr.pdf", "ext": "pdf"}
        mandiri = {"filename": "mandiri_mei", "file_path": "u/mandiri_mei.pdf", "mime_type": "application/pdf"}
        context = {"attachments_trusted": True, "user_roles": ["accounting.view_bank"]}
        session = {"company_id": 3, "thread_attachments": [bca, mandiri]}

        for query in (
            "Tolong rekonseiliasi lampiran ini",
            "rekonsil pdf ini",
            "reconcile bank statement",
            "cek mutasi berkas ini",
        ):
            with self.subTest(query=query):
                res = await fastprint_attachment_pre_hook(query, context, session, connector=connector)
                self.assertEqual(res.pinned_tools, ("reconcile_bank_statement",))
                self.assertEqual(res.session_context["tool_context"]["bank_statement_attachment"], mandiri)

        for query in (
            "tampilkan MUTASI CR dan MUTASI DB dari laporan PDF ini",
            "audit selisih Shopee pada PDF ini",
        ):
            result = await fastprint_attachment_pre_hook(query, context, session, connector=connector)
            self.assertEqual(result.pinned_tools, ("reconcile_bank_statement",))

        named = await fastprint_attachment_pre_hook("rekon bca_apr.pdf", context, session, connector=connector)
        self.assertEqual(named.pinned_tools, ("reconcile_bank_statement",))
        self.assertEqual(named.session_context["tool_context"]["bank_statement_attachment"], bca)

        follow = await fastprint_attachment_pre_hook(
            "apa sudah cocok", context, named.session_context, connector=connector,
        )
        self.assertEqual(follow.session_context["tool_context"]["bank_statement_attachment"], bca)

        unrelated = await fastprint_attachment_pre_hook(
            "cek stok SKU 2610128",
            {**context, "attachments": [bca]},
            {"company_id": 3},
            connector=connector,
        )
        self.assertEqual(unrelated.pinned_tools, ())
        self.assertEqual(unrelated.excluded_tools, ("reconcile_bank_statement",))
        self.assertEqual(unrelated.session_context["tool_context"]["bank_statement_attachment"], bca)
        connector.execute_tool.assert_not_awaited()

    async def test_pdf_with_text_requires_trust_and_bank_role(self):
        connector = Mock(execute_tool=AsyncMock())
        attachment = {"filename": "bank.pdf", "file_path": "u/bank.pdf"}
        for overrides in (
            {"attachments_trusted": False, "user_roles": ["accounting.view_bank"]},
            {"attachments_trusted": True, "user_roles": ["sales.view_orders"]},
        ):
            with self.subTest(overrides=overrides):
                res = await fastprint_attachment_pre_hook(
                    "tolong rekonsiliasi pdf ini",
                    {"attachments": [attachment], **overrides},
                    {"company_id": 3},
                    connector=connector,
                )
                self.assertEqual(res.ui_metadata.get("verification_status"), "ERROR")
                self.assertTrue(res.short_circuit_answer)
                self.assertIn("reconcile_bank_statement", res.excluded_tools)

        unrelated = await fastprint_attachment_pre_hook(
            "cek stok SKU 2610128",
            {"attachments": [attachment], "attachments_trusted": True, "user_roles": ["sales.view_orders"]},
            {"company_id": 3},
            connector=connector,
        )
        self.assertIsNone(unrelated.short_circuit_answer)
        self.assertIn("reconcile_bank_statement", unrelated.excluded_tools)
        connector.execute_tool.assert_not_awaited()

    async def test_top_selling_products_multi_company_formatter_and_fallback(self):
        native_payload = {
            "is_multi_company": True,
            "company_ids": [3, 4, 5, 8],
            "sort_by": "revenue",
            "period": {"date_from": "2026-01-01", "date_to": "2026-11-29"},
            "total_products": 2,
            "products": [
                {"rank": 1, "product_id": 11269, "code": "2610128", "name": "HEAD L210", "category": "Head", "total_qty": 1881.0, "total_revenue": 1661422140.0},
                {"rank": 2, "product_id": 14477, "code": "265013", "name": "HEAD TX800", "category": "Head", "total_qty": 120.5, "total_revenue": 310000000.0},
            ],
        }
        report = format_report("get_top_selling_products", native_payload)
        self.assertIn("### Produk Terlaris (Head Office, Main Store, Makassar, Jakarta)", report)
        self.assertIn("| 1 | 2610128 | HEAD L210 | Head | 1.881 | Rp 1.661.422.140,00 |", report)
        self.assertIn("| 2 | 265013 | HEAD TX800 | Head | 120,5 | Rp 310.000.000,00 |", report)
        self.assertIn("Total Top 2 produk: 2.001,5 unit · Rp 1.971.422.140,00", report)
        self.assertIsNone(format_report("get_top_selling_products", {"products": native_payload["products"]}))

        fallback_payload = {
            "is_multi_company": True,
            "company_ids": [4, 8],
            "unauthorized_companies": [5],
            "multi_company_results": {
                4: {
                    "_query_params": {"limit": 2},
                    "sort_by": "revenue",
                    "period": {"date_from": "2026-01-01", "date_to": "2026-11-29"},
                    "products": [
                        {"product_id": 11269, "code": "2610128", "name": "HEAD L210", "category": "Head", "total_qty": 661.0, "total_revenue": 563716787.0},
                        {"product_id": 32206, "code": "2650115", "name": "HEAD XP600", "category": "Head", "total_qty": 30.0, "total_revenue": 112966303.0},
                    ],
                },
                8: {
                    "products": [
                        {"product_id": 11269, "code": "2610128", "name": "HEAD L210", "category": "Head", "total_qty": 660.0, "total_revenue": 569051501.0},
                        {"product_id": 11519, "code": "50014", "name": "MESIN PRESS", "category": "Mesin", "total_qty": 40.0, "total_revenue": 150000000.0},
                    ],
                },
            },
        }
        merged = format_report("get_top_selling_products", fallback_payload)
        self.assertIn("### Produk Terlaris (Sebagian Cabang (2/3 berhasil))", merged)
        self.assertIn("| 1 | 2610128 | HEAD L210 | Head | 1.321 | Rp 1.132.768.288,00 |", merged)
        self.assertIn("| 2 | 50014 | MESIN PRESS | Mesin | 40 | Rp 150.000.000,00 |", merged)
        self.assertNotIn("2650115", merged)
        self.assertIn("Total tidak dapat dihitung (sebagian data metrik/cabang tidak tersedia)", merged)
        self.assertNotIn("Total Top", merged)

        post = await fastprint_post_tool_hook(
            "berikan 10 produk terlaris di semua cabang",
            ToolDefinition("get_top_selling_products", "top", BaseModel, domain="sales"),
            {"limit": 10},
            native_payload,
            {},
            {"company_id": 3, "company_ids": [3, 4, 5, 8]},
        )
        self.assertEqual(post.ui_metadata["verification_status"], "VALID")
        self.assertIn("Rp 1.661.422.140,00", post.deterministic_answer)
        self.assertEqual(len(post.ui_metadata["entity_links"]), 2)

        for phrase in ("masing-masing cabang", "tiap cabang", "per cabang"):
            scope = await fastprint_branch_scope_pre_hook(f"10 produk terlaris {phrase}", {
                "company_id": 3, "authorized_company_ids": [3, 4, 8],
            }, {})
            self.assertEqual(scope.session_context["company_ids"], [3, 4, 8])

        per_branch_report = format_report("get_top_selling_products", {
            "is_multi_company": True,
            "group_by": "per_branch",
            "company_ids": [4, 8],
            "unauthorized_companies": [5],
            "multi_company_results": {
                4: {"products": [{"rank": 1, "code": "2610128", "name": "HEAD L210", "category": "Head", "total_qty": 661, "total_revenue": 563716787}]},
                8: {"products": [{"rank": 1, "code": "50014", "name": "MESIN", "category": "Mesin", "total_qty": 12, "total_revenue": 600000000}]},
            },
        })
        self.assertIn("### Produk Terlaris per Cabang (Sebagian Cabang (2/3 berhasil))", per_branch_report)
        self.assertIn("#### Main Store", per_branch_report)
        self.assertIn("#### Jakarta", per_branch_report)
        self.assertIn("#### Makassar\nAkses ke cabang ini tidak tersedia.", per_branch_report)

        dist_report = format_report("get_top_selling_products", {
            "is_multi_company": True,
            "company_ids": [4, 8],
            "products": [{
                "rank": 1, "product_id": 11269, "code": "2610128", "name": "HEAD L210", "category": "Head",
                "total_qty": 1321.0, "total_revenue": 1132768288.0,
                "by_branch": [
                    {"company_id": 8, "company_name": "Jakarta", "total_qty": 660.0, "total_revenue": 569051501.0},
                    {"company_id": 4, "company_name": "Main Store", "total_qty": 661.0, "total_revenue": 563716787.0},
                ],
            }],
        })
        self.assertIn("#### Distribusi per Cabang", dist_report)
        self.assertIn("| 2610128 | HEAD L210 | Jakarta | 660 | Rp 569.051.501,00 |", dist_report)

        reranked = format_report("get_top_selling_products", {
            "is_multi_company": True,
            "company_ids": [4, 8],
            "limit": 1,
            "multi_company_results": {
                4: {"products": [
                    {"product_id": 1, "code": "ONLY-MS", "name": "Produk MS", "total_qty": 1, "total_revenue": 40000000},
                    {"product_id": 2, "code": "SHARED-11", "name": "Produk Merata", "total_qty": 10, "total_revenue": 35000000},
                ]},
                8: {"products": [
                    {"product_id": 2, "code": "SHARED-11", "name": "Produk Merata", "total_qty": 10, "total_revenue": 35000000},
                ]},
            },
        })
        self.assertIn("| 1 | SHARED-11 | Produk Merata | — | 20 | Rp 70.000.000,00 |", reranked)
        self.assertNotIn("ONLY-MS", reranked)

    async def test_missing_pdf_marker_short_circuits_error_unless_file_exists_in_thread(self):
        connector = Mock(execute_tool=AsyncMock())
        query = "[Berkas Dilampirkan: 10. PT DWI 2026.pdf] coba rekonsil dokumen ini"

        untrusted = await fastprint_attachment_pre_hook(
            query, {"attachments_trusted": False, "user_roles": ["admin"]}, {"company_id": 4}, connector=connector,
        )
        self.assertEqual(untrusted.ui_metadata.get("verification_status"), "ERROR")

        no_role = await fastprint_attachment_pre_hook(
            query, {"attachments_trusted": True, "user_roles": ["sales.view_orders"]}, {"company_id": 4}, connector=connector,
        )
        self.assertEqual(no_role.ui_metadata.get("verification_status"), "ERROR")
        self.assertIn("accounting.view_bank", no_role.short_circuit_answer)

        missing_file = await fastprint_attachment_pre_hook(
            query,
            {"attachments_trusted": True, "user_roles": ["accounting.view_bank"]},
            {"company_id": 4},
            connector=connector,
        )
        self.assertEqual(missing_file.ui_metadata.get("verification_status"), "ERROR")
        self.assertIn("10. PT DWI 2026.pdf", missing_file.short_circuit_answer)
        self.assertIn("belum diterima atau tidak ditemukan", missing_file.short_circuit_answer)

        recovered = await fastprint_attachment_pre_hook(
            query,
            {"attachments_trusted": True, "user_roles": ["accounting.view_bank"]},
            {
                "company_id": 4,
                "thread_attachments": [{"filename": "10. PT DWI 2026.pdf", "file_path": "u/10_pt_dwi.pdf"}],
            },
            connector=connector,
        )
        self.assertIsNone(recovered.short_circuit_answer)
        self.assertEqual(recovered.pinned_tools, ("reconcile_bank_statement",))
        self.assertEqual(recovered.session_context["tool_context"]["bank_statement_attachment"]["filename"], "10. PT DWI 2026.pdf")
        connector.execute_tool.assert_not_awaited()

    async def test_no_pdf_capability_hint_forbids_domain_drift_and_unpermitted_ledger_offer(self):
        connector = Mock(execute_tool=AsyncMock())
        no_bank_no_ledger = await fastprint_attachment_pre_hook(
            "coba rekonsil keseluruhan di data itu apa sudah cocok dengan erp",
            {"attachments_trusted": True, "user_roles": []},
            {"company_id": 4},
            connector=connector,
        )
        self.assertIn("accounting.view_bank", no_bank_no_ledger.prompt_context)
        self.assertIn("JANGAN menawarkan cek jurnal atau buku besar", no_bank_no_ledger.prompt_context)
        self.assertIn("DILARANG mengalihkan pertanyaan rekonsiliasi PDF ke alat domain lain", no_bank_no_ledger.prompt_context)

        bank_no_ledger = await fastprint_attachment_pre_hook(
            "apa aku bisa rekonseiliasi dengan upload pdf",
            {"attachments_trusted": True, "user_roles": ["accounting.view_bank"]},
            {"company_id": 4},
            connector=connector,
        )
        self.assertIn("get_bank_reconciliation_summary", bank_no_ledger.prompt_context)
        self.assertNotIn("get_general_ledger", bank_no_ledger.prompt_context)
