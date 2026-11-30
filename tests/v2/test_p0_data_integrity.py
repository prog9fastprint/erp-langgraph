"""Regression coverage for labels and incomplete ERP report totals."""

import unittest

from app.agents.fastprint_erp.formatters import format_report


NOTE = "Total tidak dapat dihitung (sebagian data metrik/cabang tidak tersedia)"


class P0DataIntegrityTests(unittest.TestCase):
    def test_top_products_keep_real_zero_without_coercing_invalid_branch_values(self):
        zero = {"code": "ZERO", "name": "Produk Nol", "total_qty": 0, "total_revenue": 0.0}
        for invalid in (None, "abc", "NaN", True):
            with self.subTest(invalid=invalid):
                report = format_report("get_top_selling_products", {
                    "is_multi_company": True, "company_ids": [3, 4],
                    "include_branch_breakdown": True,
                    "multi_company_results": {
                        3: {"products": [zero, {"code": "A", "total_qty": invalid, "total_revenue": 0}]},
                        4: {"products": [{"code": "A", "total_qty": 2, "total_revenue": 10}]},
                    },
                })
                self.assertIn("| A | — | — | — | Rp 10,00 |", report)
                self.assertIn("| ZERO | Produk Nol | — | 0 | Rp 0,00 |", report)
                self.assertIn("| A | — | Head Office | — | Rp 0,00 |", report)
                self.assertIn(NOTE, report)
                self.assertNotIn("Total Top", report)

    def test_top_products_native_totals_require_complete_data_and_scope(self):
        data = {
            "is_multi_company": True,
            "company_ids": [3, 4, 5, 8],
            "products": [{"code": "ZERO", "total_qty": 0, "total_revenue": 0.0}],
        }
        complete = format_report("get_top_selling_products", data)
        self.assertIn("Produk Terlaris (Head Office, Main Store, Makassar, Jakarta)", complete)
        self.assertIn("Total Top 1 produk: 0 unit · Rp 0,00", complete)

        six = format_report("get_top_selling_products", {**data, "company_ids": [3, 4, 5, 6, 7, 8]})
        self.assertIn("Produk Terlaris (6 Cabang Terpilih)", six)
        partial = format_report("get_top_selling_products", {
            **data, "all_branches_requested": True,
            "company_errors": {"8": "Forbidden"}, "unauthorized_companies": [8],
        })
        self.assertIn("Produk Terlaris (Sebagian Cabang (3/4 berhasil))", partial)
        self.assertIn("| ZERO | — | — | 0 | Rp 0,00 |", partial)
        self.assertIn(NOTE, partial)
        self.assertNotIn("Total Top", partial)
        malformed = format_report("get_top_selling_products", {
            **data, "products": [{"code": "A", "total_qty": 2, "total_revenue": "abc"}],
        })
        self.assertIn("| A | — | — | 2 | — |", malformed)
        self.assertIn(NOTE, malformed)

    def test_multi_company_balance_total_requires_all_metrics_and_branches(self):
        zero = {"total_assets": 0.0, "total_liabilities": 0, "total_equity": 0, "total_liabilities_and_equity": 0}
        complete = {
            "is_multi_company": True, "company_ids": [3, 4],
            "multi_company_results": {3: {"summary": zero}, 4: {"summary": zero}},
        }
        report = format_report("get_balance_sheet", complete)
        self.assertIn("| Total | Rp 0,00 | Rp 0,00 | Rp 0,00 | Rp 0,00 |", report)

        incomplete = {
            **complete, "multi_company_results": {
                3: {"summary": {**zero, "total_assets": True, "total_equity": None}},
                4: {"summary": zero},
            },
        }
        report = format_report("get_balance_sheet", incomplete)
        self.assertIn("| Head Office | — | Rp 0,00 | — | Rp 0,00 |", report)
        self.assertIn("| Main Store | Rp 0,00 | Rp 0,00 | Rp 0,00 | Rp 0,00 |", report)
        self.assertNotIn("| Total |", report)
        self.assertIn(NOTE, report)

        partial = {
            **complete, "company_ids": [3], "unauthorized_companies": [4],
            "multi_company_results": {3: {"summary": zero}},
        }
        report = format_report("get_balance_sheet", partial)
        self.assertIn("Sebagian Cabang (1/2 berhasil)", report)
        self.assertIn("| Main Store | — | — | — | — |", report)
        self.assertNotIn("| Total |", report)
        self.assertIn(NOTE, report)

    def test_partial_native_sales_does_not_present_summary_as_total(self):
        report = format_report("get_sales_summary", {
            "is_multi_company": True, "company_ids": [3],
            "confirmed_metrics": {"orders_count": 1, "realized_revenue": 1000},
            "by_branch": [{"company_id": 3, "order_count": 1, "total_revenue": 1000}],
            "unauthorized_companies": [4],
        })
        self.assertIn("Sebagian Cabang (1/2 berhasil)", report)
        self.assertIn("| Omzet Terealisasi | — |", report)
        self.assertIn("| Head Office | 1 | Rp 1.000,00 |", report)
        self.assertIn(NOTE, report)

    def test_native_sales_does_not_show_totals_with_incomplete_metrics(self):
        report = format_report("get_sales_summary", {
            "is_multi_company": True, "company_ids": [3, 4],
            "confirmed_metrics": {"orders_count": "NaN", "realized_revenue": 1000},
            "by_branch": [{"company_id": 3, "order_count": 1, "total_revenue": 1000}],
        })
        self.assertIn("| Omzet Terealisasi | — |", report)
        self.assertIn("| Head Office | 1 | Rp 1.000,00 |", report)
        self.assertIn(NOTE, report)

    def test_partial_pdf_reconciliation_hides_consolidated_totals_and_status(self):
        report = format_report("reconcile_bank_statement", {
            "is_multi_company": True, "company_ids": [3, 4], "unauthorized_companies": [4],
            "mode": "reconcile", "status": "KLOP_100",
            "statement_meta": {"bank_code": "BCA", "saldo_akhir": 0},
            "summary": {"bank_total_cr": 1500, "erp_total_debit": 1500, "difference_inflow": 0},
        })
        self.assertIn("Sebagian Cabang (1/2 berhasil)", report)
        self.assertIn("Saldo akhir Rp 0,00", report)
        self.assertNotIn("KLOP 100%", report)
        self.assertIn("| Uang masuk | — | — | — |", report)
        self.assertIn(NOTE, report)
