import unittest

from app.agents.fastprint_erp.formatters import format_pdf, format_report


class ReconciliationFindingTableTests(unittest.TestCase):
    def test_database_summary_explains_unavailable_bank_flows(self):
        result = format_report("get_bank_reconciliation_summary", {
            "statement_found": True, "date_from": "2026-10-01", "date_to": "2026-10-31",
            "period_flow": {"erp_period_debit": 10, "statement_period_inflow": None,
                            "erp_period_credit": 5, "statement_period_outflow": None},
            "summary": {"erp_book_balance": 10},
        })
        self.assertIn("belum tersedia", result)
        self.assertIn("Unggah PDF", result)
        self.assertIn("| Uang masuk | — | Rp 10,00 |", result)

    def test_pdf_comparison_identifies_sources_and_period(self):
        result = format_pdf({"mode": "reconcile", "comparison_basis": {
            "date_from": "2026-10-01", "date_to": "2026-10-31"}, "checksum_gate": {"passed": True}})
        self.assertIn("Sumber arus bank: PDF rekening koran", result)
        self.assertIn("Sumber pembanding: buku besar ERP", result)
        self.assertIn("2026-10-01 s/d 2026-10-31", result)

    def test_adjustment_readiness_is_shown_when_supplied(self):
        result = format_pdf({"recommended_adjustments": [{"readiness": "NEEDS_REVIEW", "nominal": 20,
                                                            "akun_debit": "Beban", "akun_kredit": "Bank"}]})
        self.assertIn("Perlu Review COA", result)

    def test_bridge_is_rendered_only_for_complete_scope(self):
        payload = {"statement_meta": {"saldo_awal": 100, "saldo_akhir": 120},
                   "summary": {"bank_total_cr": 20, "erp_total_debit": 18, "difference_inflow": 2},
                   "variance_bridge": {"erp_opening_balance": 100, "erp_closing_balance": 118,
                                       "opening_balance_diff": 0, "closing_balance_diff": 2,
                                       "explained_inflow_diff": 1, "unexplained_inflow_diff": 1}}
        result = format_pdf(payload)
        self.assertIn("Jembatan Saldo", result)
        self.assertIn("Pembuktian Selisih", result)
        self.assertIn("Rp 118,00", result)
        partial = format_pdf(payload, partial_scope=True)
        self.assertNotIn("Rp 118,00", partial)
        self.assertNotIn("Pembuktian Selisih", partial)

    def test_match_diagnostics_show_candidates_and_signed_delta(self):
        result = format_pdf({
            "matched_breakdown": {"net_mdr_count": 1, "net_mdr_total_delta": -5, "bundled_n_to_1_count": 2},
            "ambiguous_matches": [{"date": "2026-10-01", "amount": 100, "direction": "CR",
                                   "candidates": [{"number": "JE/7", "account_code": "11201"}]}],
        })
        self.assertIn("bank dikurangi ERP", result)
        self.assertIn("Baris setoran gabungan 2", result)
        self.assertIn("JE/7", result)
        self.assertIn("01/10/2026", result)

    def test_failed_checksum_details_are_shown(self):
        result = format_pdf({"checksum_gate": {"passed": False, "checks": [
            {"status": "PASS", "check_name": "Good"},
            {"status": "FAIL", "check_name": "Row 48", "location": "Page 3 | Date", "delta": "Rp 10"},
        ]}})
        self.assertIn("Row 48", result)
        self.assertIn("Page 3 \\| Date", result)
        self.assertNotIn("Good", result)

    def test_rows_and_omissions_are_visible(self):
        result = format_pdf({
            "root_cause_findings": [{
                "title": "Temuan", "total_amount": 30, "total_count": 2,
                "omitted_count": 1, "omitted_amount": 20,
                "items": [{"date": "2026-10-05", "amount": 10,
                           "description": "Bank | transfer", "number": "JE/123"}],
            }],
        })
        self.assertIn("05/10/2026", result)
        self.assertIn("Bank \\| transfer", result)
        self.assertIn("JE/123", result)
        self.assertIn("Menampilkan 1 dari 2 item", result)
        self.assertIn("Sisa 1 item", result)


if __name__ == "__main__":
    unittest.main()
