import unittest

from app.agents.fastprint_erp.schemas import BankReconciliationDataSchema, ReconcileBankStatementDataSchema


class ReconciliationSchemaTests(unittest.TestCase):
    def test_existing_and_extended_pdf_results_validate(self):
        self.assertIsNone(ReconcileBankStatementDataSchema.model_validate({"mode": "inspect"}).variance_bridge)
        data = ReconcileBankStatementDataSchema.model_validate({
            "checksum_gate": {"passed": False, "checks": [{"passed": False, "row": 48}]},
            "variance_bridge": {"closing_balance_diff": 12.5},
            "root_cause_findings": [{"title": "Fee", "total_count": 2, "items": [{"amount": 10}]}],
            "recommended_adjustments": [{"readiness": "NEEDS_REVIEW", "akun_debit_id": 4}],
            "erp_accounts_used": [{"account_id": 3}],
        }).model_dump(exclude_none=True)
        self.assertEqual(data["checksum_gate"]["checks"][0]["row"], 48)
        self.assertEqual(data["variance_bridge"]["closing_balance_diff"], 12.5)
        self.assertEqual(data["root_cause_findings"][0]["total_count"], 2)
        self.assertEqual(data["erp_accounts_used"][0]["account_id"], 3)

    def test_summary_preserves_optional_detail(self):
        data = BankReconciliationDataSchema.model_validate({
            "statement_found": False, "bank_account_id": 5,
            "unreconciled_gl_lines": [{"journal_entry_id": 7}],
        })
        self.assertFalse(data.statement_found)
        self.assertEqual(data.unreconciled_gl_lines[0]["journal_entry_id"], 7)


if __name__ == "__main__":
    unittest.main()
