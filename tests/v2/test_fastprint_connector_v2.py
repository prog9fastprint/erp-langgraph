import unittest
from unittest.mock import AsyncMock, Mock, patch

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, format_scope_label
from app.agents.fastprint_erp.connector import FastPrintConnectorV2
from app.agents.fastprint_erp.hooks import fastprint_branch_scope_pre_hook, fastprint_post_tool_hook
from app.agents.fastprint_erp.tools import FASTPRINT_TOOLS
from app.agents.fastprint_erp.django_client import DjangoCoreClientError, DjangoPermissionError


class FastPrintConnectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = Mock(execute_tool=AsyncMock(return_value={"count": 1}), fetch_knowledge=AsyncMock())
        self.connector = FastPrintConnectorV2(self.client)

    def test_scope_label_distinguishes_selection_grants_and_partial_results(self):
        four = [3, 4, 5, 8]
        six = [3, 4, 5, 6, 7, 8]
        self.assertEqual(format_scope_label(four), "Head Office, Main Store, Makassar, Jakarta")
        self.assertEqual(format_scope_label(six), "6 Cabang Terpilih")
        self.assertEqual(format_scope_label(four, all_branches_requested=True), "Semua Cabang Terakses (4 cabang)")
        self.assertEqual(format_scope_label(list(COMPANY_NAME_MAP), all_branches_requested=True), "Semua Cabang")
        self.assertEqual(format_scope_label(four, missing_company_ids=[8, 8]), "Sebagian Cabang (3/4 berhasil)")
        self.assertEqual(format_scope_label(four, missing_company_ids=[7]), "Sebagian Cabang (4/5 berhasil)")

    async def test_report_carries_scope_from_branch_hook_through_native_dispatch(self):
        query = "Penjualan Head Office, Main Store, Makassar, dan Jakarta"
        context = {"company_id": 3, "authorized_company_ids": [3, 4, 5], "user_token": "user"}
        pre = await fastprint_branch_scope_pre_hook(query, context, {})
        session = pre.session_context
        self.client.execute_tool.return_value = {"summary": {"realized_revenue": 0}}
        result = await self.connector.execute_tool("get_sales_summary", {}, {
            **context, "query": query, "company_id": session["company_id"], "company_ids": session["company_ids"],
            **session["tool_context"],
        })
        self.assertEqual(result["requested_company_ids"], [3, 4, 5, 8])
        self.assertEqual(result["company_ids"], [3, 4, 5])
        self.assertFalse(result["all_branches_requested"])
        self.assertEqual(result["unauthorized_companies"], [8])
        self.assertEqual(result["company_name"], "Sebagian Cabang (3/4 berhasil)")
        self.assertEqual(self.client.execute_tool.await_args.kwargs["params"]["company_ids"], [3, 4, 5])

    async def test_period_comparison_keeps_explicit_comparison_dates(self):
        self.client.execute_tool.return_value = {"mode": "period_comparison"}
        await self.connector.execute_tool("get_customer_analytics", {
            "mode": "period_comparison", "compare_months": 3,
            "compare_date_from": "2026-01-01", "compare_date_to": "2026-03-31",
        }, {"company_id": 4, "user_token": "user", "query": "bandingkan pembelian 3 bulan terakhir"})
        params = self.client.execute_tool.await_args.kwargs["params"]
        self.assertEqual(params["compare_date_from"], "2026-01-01")
        self.assertEqual(params["compare_date_to"], "2026-03-31")

    async def test_strict_token_and_empty_grants_are_fail_closed(self):
        with patch("app.agents.fastprint_erp.connector.settings.REQUIRE_USER_TOKEN", True):
            result = await self.connector.execute_tool("get_contacts", {}, {"company_id": 4})
        self.assertEqual(result["status_code"], 401)
        result = await self.connector.execute_tool(
            "get_contacts", {}, {"company_id": 4, "authorized_company_ids": [], "user_token": "user"},
        )
        self.assertEqual(result["status_code"], 403)
        self.client.execute_tool.assert_not_awaited()

    async def test_native_scope_and_403_isolation(self):
        self.client.execute_tool.side_effect = [DjangoPermissionError(), {"count": 2}, DjangoPermissionError()]
        result = await self.connector.execute_tool(
            "get_sales_summary", {"company_id": 99, "company_ids": [99], "confirm": True},
            {"company_ids": [4, 5, 9], "authorized_company_ids": [4, 5], "user_token": "user"},
        )
        calls = [call.kwargs for call in self.client.execute_tool.await_args_list]
        self.assertEqual(calls[0]["params"]["company_ids"], [4, 5])
        self.assertEqual([call["company_id"] for call in calls], [4, 4, 5])
        self.assertTrue(all(call["user_token"] == "user" and "confirm" not in call["params"] for call in calls))
        self.assertEqual(result["unauthorized_companies"], [9, 5])
        self.assertEqual(list(result["multi_company_results"]), [4])

    async def test_reject_synthetic_coa_and_map_cutoff(self):
        ctx = {"company_id": 4, "user_token": "user"}
        result = await self.connector.execute_tool("get_general_ledger", {"account_code": "MAINSTORE_CASH"}, ctx)
        self.assertIn("COA", result["error"])
        self.client.execute_tool.assert_not_awaited()
        await self.connector.execute_tool("get_balance_sheet", {"date_to": "2026-11-27"}, ctx)
        self.assertEqual(self.client.execute_tool.await_args.kwargs["params"]["as_of_date"], "2026-11-27")

    async def test_stock_location_then_warehouse(self):
        self.client.execute_tool.side_effect = [{}, {"warehouses": [{"id": 11}]}, {"count": 1}]
        await self.connector.execute_tool(
            "get_stock_level", {"location_name": "Rak Utama", "sku": "SKU: AA-11"},
            {"company_id": 4, "user_token": "user"},
        )
        calls = [call.kwargs for call in self.client.execute_tool.await_args_list]
        self.assertEqual([call["tool_name"] for call in calls], ["get_locations", "get_warehouses", "get_stock_level"])
        self.assertEqual(calls[2]["params"]["warehouse_id"], 11)
        self.assertTrue(all(call["company_id"] == 4 for call in calls))

    async def test_stock_report_retains_quantities_and_failed_branches(self):
        async def stock(**call):
            cid = call["company_id"]
            if cid == 5:
                raise DjangoCoreClientError("Unavailable", status_code=503)
            if cid == 7:
                raise DjangoCoreClientError("Missing", status_code=404, details='{"error":{"code":"PRODUCT_NOT_FOUND"}}')
            return {"code": "2610128", "product_id": 11269, "qty_on_hand": {3: 273, 4: 88, 6: 0}[cid]}

        self.client.execute_tool.side_effect = stock
        query = "Cek stok SKU 2610128 disemua company"
        ctx = {"company_id": 4, "company_ids": [3, 4, 5, 6, 7, 8],
               "authorized_company_ids": [3, 4, 5, 6, 7], "query": query, "user_token": "user"}
        args = {"code": "2610128", "warehouse_id": 11, "location_id": 12, "location_name": "MAIN"}
        result = await self.connector.execute_tool("get_stock_level", args, ctx)
        calls = [call.kwargs for call in self.client.execute_tool.await_args_list]
        self.assertEqual([call["company_id"] for call in calls], [3, 4, 5, 6, 7])
        self.assertTrue(all(call["params"] == {"company_id": call["company_id"], "code": "2610128"} for call in calls))
        tool = next(tool for tool in FASTPRINT_TOOLS if tool.name == "get_stock_level")
        post = await fastprint_post_tool_hook(query, tool, args, result, ctx, {})
        self.assertEqual(post.ui_metadata["verification_status"], "ERROR")
        for text in ("4/6", "Hasil parsial", "| 273 |", "| 88 |", "| 0 |", "Produk tidak ditemukan",
                     "Gagal dicek", "Akses ditolak"):
            self.assertIn(text, post.deterministic_answer)

    async def test_stock_model_scope_fallback_uses_verified_grants(self):
        query = "Cek stok AA-11, jangkau tiap unit perusahaan"
        args = {"code": "AA-11", "all_companies_phrase": "jangkau tiap unit perusahaan"}
        ctx = {"company_id": 4, "authorized_company_ids": [3, 4], "query": query, "user_token": "user"}
        result = await self.connector.execute_tool("get_stock_level", args, ctx)
        self.assertEqual(result["company_ids"], [3, 4])
        self.assertTrue(all("all_companies_phrase" not in call.kwargs["params"]
                            for call in self.client.execute_tool.await_args_list))
        self.client.execute_tool.reset_mock()
        await self.connector.execute_tool("get_stock_level", args, {**ctx, "branch_pinned": True})
        self.assertEqual(self.client.execute_tool.await_args.kwargs["company_id"], 4)

    async def test_named_warehouse_uses_each_companys_warehouse_id(self):
        async def stock(**call):
            cid = call["company_id"]
            if call["tool_name"] == "get_warehouses":
                return {"warehouses": [{"id": cid * 10, "name": "RETUR"}]}
            return {"code": "2610128", "qty_on_hand": 0}

        self.client.execute_tool.side_effect = stock
        ctx = {"company_ids": [3, 4], "authorized_company_ids": [3, 4], "user_token": "user",
               "query": "Cek stok SKU 2610128 di gudang RETUR untuk semua cabang"}
        await self.connector.execute_tool("get_stock_level", {
            "code": "2610128", "location_name": "RETUR", "warehouse_id": 99,
        }, ctx)
        calls = [call.kwargs for call in self.client.execute_tool.await_args_list]
        self.assertEqual([call["company_id"] for call in calls if call["tool_name"] == "get_warehouses"], [3, 4])
        self.assertEqual([call["params"]["warehouse_id"] for call in calls if call["tool_name"] == "get_stock_level"],
                         [30, 40])

    async def test_sales_and_marketplace_probe_only_granted_branches(self):
        ctx = {"company_id": 1, "authorized_company_ids": [1, 4, 5], "user_token": "user"}
        self.client.execute_tool.side_effect = [{"count": 0}, {"count": 4}]
        sales = await self.connector.execute_tool("get_contacts", {}, ctx)
        self.assertEqual(sales["company_ids"], [4, 5])
        self.client.execute_tool.side_effect = None
        marketplace = await self.connector.execute_tool("get_account_health", {}, ctx)
        self.assertEqual(marketplace["company_ids"], [1, 4, 5])
        self.assertEqual(self.client.execute_tool.await_args.kwargs["params"]["company_ids"], [1, 4, 5])

    async def test_exact_journal_probe_detects_collision(self):
        self.client.execute_tool.side_effect = [
            {"entries": [{"number": "OTHER/2026/02010"}]},
            {"entries": [{"number": "BSH/2026/02010", "id": 4}]},
            {"entries": [{"entry_number": "BSH/2026/02010", "id": 5}]},
        ]
        result = await self.connector.execute_tool("get_journal_entries", {}, {
            "company_id": 1, "authorized_company_ids": [1, 4, 5], "query": "Cek BSH/2026/02010",
            "user_token": "user",
        })
        self.assertEqual(result["error"], "DUPLICATE_DOCUMENT_BRANCHES")
        self.assertEqual(result["matching_company_ids"], [4, 5])

    async def test_pdf_path_from_attachment_context_only(self):
        result = await self.connector.execute_tool(
            "reconcile_bank_statement", {"pdf_path": "invented.pdf"}, {"company_id": 4, "user_token": "user"},
        )
        self.assertIn("PDF", result["error"])
        self.client.execute_tool.assert_not_awaited()
        await self.connector.execute_tool("reconcile_bank_statement", {"mode": "inspect"}, {
            "company_id": 4, "user_token": "user",
            "bank_statement_attachment": {"file_path": "uploads/statement.pdf", "attachment_id": "file-1"},
        })
        args = self.client.execute_tool.await_args.kwargs["params"]
        self.assertEqual(args["pdf_path"], "uploads/statement.pdf")
        self.assertFalse(args["consolidate_branches"])

    async def test_pdf_reconcile_uses_authorized_scope_and_reports_owner_branches(self):
        self.client.execute_tool.return_value = {"erp_company_ids": [5]}
        context = {
            "company_id": 4, "authorized_company_ids": [4, 5], "user_token": "user",
            "bank_statement_attachment": {"file_path": "uploads/bank.pdf", "filename": "bank.pdf"},
        }
        result = await self.connector.execute_tool("reconcile_bank_statement", {}, context)
        args = self.client.execute_tool.await_args.kwargs["params"]
        self.assertEqual(args["company_ids"], [4, 5])
        self.assertTrue(args["consolidate_branches"])
        self.assertEqual(args["display_filename"], "bank.pdf")
        self.assertEqual(result["company_ids"], [5])
        self.assertEqual(result["missing_company_ids"], [])

    async def test_kas_kecil_and_combined_bank_cash_fallback(self):
        ctx = {"company_id": 4, "authorized_company_ids": [4], "user_token": "user"}
        self.client.execute_tool.side_effect = [
            {"accounts": []},
            {"accounts": [{"account_code": "11200MS-A", "account_name": "KAS MS"}]},
            {"accounts": []},
            {"accounts": [{"account_code": "11217MS"}, {"account_code": "11200MS-A"}]},
        ]
        kas = await self.connector.execute_tool("get_account_balance", {"search": "kas kecil"}, ctx)
        self.assertEqual(kas["accounts"][0]["account_code"], "11200MS-A")
        self.assertEqual(self.client.execute_tool.await_args_list[1].kwargs["params"]["search"], "kas")
        combined = await self.connector.execute_tool("get_account_balance", {"search": "Bank BCA dan kas kecil"}, ctx)
        self.assertEqual(len(combined["accounts"]), 2)
        broad = self.client.execute_tool.await_args_list[3].kwargs["params"]
        self.assertNotIn("search", broad)
        self.assertEqual(broad["account_type"], "Bank and Cash")

    async def test_account_number_and_gl_code_cross_branch_probe(self):
        ctx = {"company_id": 8, "authorized_company_ids": [3, 8], "user_token": "user", "query": "rekonsil 5120627653"}
        self.client.execute_tool.side_effect = [
            {"accounts": []},
            {"accounts": [{"account_code": "11250HO", "account_name": "BANK BCA - LIM A TJUA(5120627653)"}]},
        ]
        bal = await self.connector.execute_tool("get_account_balance", {"search": "5120627653"}, ctx)
        self.assertIn(3, bal["multi_company_results"])
        self.client.execute_tool.side_effect = [
            {"total_count": 0, "accounts": []},
            {"total_count": 12, "accounts": [{"account_code": "11250HO"}]},
        ]
        gl = await self.connector.execute_tool("get_general_ledger", {"account_code": "11250HO"}, ctx)
        self.assertEqual(gl["company_id"], 3)
        self.assertEqual(gl["total_count"], 12)

    async def test_unpaid_journal_strips_generic_search_and_large_balance_narrows(self):
        ctx = {"company_id": 3, "authorized_company_ids": [3], "user_token": "user"}
        self.client.execute_tool.return_value = {"total_count": 15, "entries": []}
        await self.connector.execute_tool("get_journal_entries", {"status": "unpaid", "search": "belum dibayar"}, ctx)
        self.assertNotIn("search", self.client.execute_tool.await_args.kwargs["params"])
        self.client.execute_tool.side_effect = [
            {"accounts": [{"account_code": f"00{i}"} for i in range(120)]},
            {"accounts": [{"account_code": "11200MS-A"}, {"account_code": "11217MS"}]},
        ]
        bal = await self.connector.execute_tool("get_account_balance", {"account_type": "Bank and Cash"}, ctx)
        self.assertEqual(len(bal["accounts"]), 2)
        self.assertTrue(self.client.execute_tool.await_args.kwargs["params"]["non_zero_only"])

    async def test_branch_switch_strips_branch_name_from_search(self):
        ctx = {
            "company_id": 8, "authorized_company_ids": [8], "user_token": "user",
            "prior_branch_query": "Mana saja invoice yang belum di bayar pada Oktober 2026 ??",
            "prior_branch_filters": {"get_journal_entries": {"status": "unpaid", "date_from": "2026-10-01", "date_to": "2026-10-31"}},
        }
        self.client.execute_tool.return_value = {"total_count": 18, "entries": []}
        await self.connector.execute_tool("get_journal_entries", {"search": "cabang jakarta"}, ctx)
        params = self.client.execute_tool.await_args.kwargs["params"]
        self.assertNotIn("search", params)
        self.assertEqual(params["status"], "unpaid")
        self.assertEqual(params["date_from"], "2026-10-01")

    async def test_top_selling_products_uses_native_multi_company_and_scope_name(self):
        ctx = {
            "company_id": 3,
            "company_ids": [3, 4, 5, 8],
            "authorized_company_ids": [3, 4, 5, 8],
            "query": "berikan 10 produk terlaris di semua cabang",
            "user_token": "user",
        }
        self.client.execute_tool.return_value = {
            "company_id": 3,
            "company_ids": [3, 4, 5, 8],
            "company_name": "Head Office",
            "total_products": 1,
            "products": [{"rank": 1, "product_id": 11269, "code": "2610128", "name": "HEAD L210", "total_qty": 1881.0, "total_revenue": 1661422140.0}],
        }
        result = await self.connector.execute_tool("get_top_selling_products", {"limit": 10}, ctx)
        self.client.execute_tool.assert_awaited_once()
        call_kwargs = self.client.execute_tool.await_args.kwargs
        self.assertEqual(call_kwargs["params"]["company_ids"], [3, 4, 5, 8])
        self.assertTrue(result["is_multi_company"])
        self.assertEqual(result["multi_company_results"], {})
        self.assertEqual(result["company_name"], "Semua Cabang Terakses (4 cabang)")

        self.client.execute_tool.reset_mock()
        self.client.execute_tool.return_value = {"company_ids": [4, 5], "total_count": 2, "orders": []}
        orders = await self.connector.execute_tool("get_sales_orders", {}, {
            "company_id": 4, "company_ids": [4, 5], "authorized_company_ids": [4, 5], "user_token": "user",
        })
        self.assertEqual(orders["company_name"], "Main Store, Makassar")

        self.client.execute_tool.reset_mock()
        self.client.execute_tool.side_effect = [
            DjangoPermissionError(),
            {"total_products": 1, "products": [{"product_id": 11269, "code": "2610128", "total_qty": 661, "total_revenue": 563716787}]},
            DjangoPermissionError(),
        ]
        fallback = await self.connector.execute_tool("get_top_selling_products", {"limit": 10}, {
            "company_id": 4, "company_ids": [4, 5], "authorized_company_ids": [4, 5], "user_token": "user",
        })
        self.assertEqual(list(fallback["multi_company_results"]), [4])
        self.assertEqual(fallback["unauthorized_companies"], [5])
        self.assertEqual(fallback["limit"], 10)
        self.assertEqual(fallback["company_name"], "Sebagian Cabang (1/2 berhasil)")
        fallback_calls = [call.kwargs for call in self.client.execute_tool.await_args_list]
        self.assertEqual([c["params"]["limit"] for c in fallback_calls[1:]], [100, 100])

        self.client.execute_tool.reset_mock()
        self.client.execute_tool.side_effect = None
        self.client.execute_tool.return_value = {"company_ids": [4, 8], "total_products": 1, "products": []}
        await self.connector.execute_tool("get_top_selling_products", {"limit": 10}, {
            "company_id": 4,
            "company_ids": [4, 8],
            "authorized_company_ids": [4, 8],
            "query": "10 produk terlaris semua cabang beserta rincian distribusi per cabang",
            "user_token": "user",
        })
        self.assertTrue(self.client.execute_tool.await_args.kwargs["params"]["include_branch_breakdown"])

        self.client.execute_tool.reset_mock()
        self.client.execute_tool.side_effect = [
            {"total_products": 1, "products": [{"code": "A", "total_qty": 10, "total_revenue": 100}]},
            {"total_products": 1, "products": [{"code": "B", "total_qty": 20, "total_revenue": 200}]},
        ]
        per_branch = await self.connector.execute_tool("get_top_selling_products", {"limit": 10}, {
            "company_id": 4,
            "company_ids": [4, 8],
            "authorized_company_ids": [4, 8],
            "query": "10 produk terlaris di masing-masing cabang",
            "user_token": "user",
        })
        self.assertEqual(per_branch["group_by"], "per_branch")
        self.assertEqual(set(per_branch["multi_company_results"]), {4, 8})
        pb_calls = [call.kwargs for call in self.client.execute_tool.await_args_list]
        self.assertTrue(all("company_ids" not in c["params"] and c["params"]["limit"] == 10 for c in pb_calls))
