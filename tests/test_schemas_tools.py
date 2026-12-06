"""
Unit tests for AI Tools Pydantic Schemas (FastPrint ERP Native Tools).
Validates TASK-3.1 requirements (DoD for input validation and response contracts).
"""
import unittest
from pydantic import ValidationError

from app.agents.fastprint_erp.schemas import (
    # Input schemas
    AccountBalanceFilterSchema,
    JournalEntriesFilterSchema,
    StockLevelFilterSchema,
    ProductInfoFilterSchema,
    CustomerAnalyticsFilterSchema,
    AccountBalanceResponseSchema,
)


class TestInputFilterSchemas(unittest.TestCase):
    """Test suite for LLM tool input parameters validation."""

    def test_customer_analytics_thresholds_are_gemini_safe_and_bounded(self):
        schema = CustomerAnalyticsFilterSchema(mode="rfm", recency_thresholds=[30, 60, 90, 180], monetary_thresholds=[1.0, 2.0, 3.0, 4.0])
        self.assertEqual(schema.mode, "rfm")
        self.assertTrue(schema.consolidate_customers)
        with self.assertRaises(ValidationError):
            CustomerAnalyticsFilterSchema(mode="rfm", recency_thresholds=[30, 60])

    def test_account_balance_invalid_date_format_raises_error(self):
        """Invalid date format (not YYYY-MM-DD) must raise ValidationError (DoD)."""
        with self.assertRaises(ValidationError):
            AccountBalanceFilterSchema(date_from="01/01/2026")

        with self.assertRaises(ValidationError):
            AccountBalanceFilterSchema(date_to="invalid-date")

    def test_journal_entries_limit_bounds_validation(self):
        """Limit < 1 or > 200 must raise ValidationError (DoD)."""
        with self.assertRaises(ValidationError):
            JournalEntriesFilterSchema(limit=0)

        with self.assertRaises(ValidationError):
            JournalEntriesFilterSchema(limit=201)

        # Valid bounds
        valid_schema = JournalEntriesFilterSchema(limit=200)
        self.assertEqual(valid_schema.limit, 200)

    def test_journal_entries_invalid_date_format(self):
        """Journal entries invalid date format must raise ValidationError."""
        with self.assertRaises(ValidationError):
            JournalEntriesFilterSchema(date_from="2026-13-45")

    def test_stock_level_missing_identifiers_raises_error(self):
        """Must provide either product_id or code; otherwise raise ValidationError."""
        with self.assertRaises(ValidationError) as ctx:
            StockLevelFilterSchema(company_id=1)
        self.assertIn("Either 'product_id' or 'code'", str(ctx.exception))

    def test_product_info_limit_bounds_validation(self):
        """Limit < 1 or > 50 must raise ValidationError (DoD)."""
        with self.assertRaises(ValidationError):
            ProductInfoFilterSchema(limit=0)

        with self.assertRaises(ValidationError):
            ProductInfoFilterSchema(limit=51)


class TestOutputContractSchemas(unittest.TestCase):
    """Test suite for Django Core response envelope and data models."""

    def test_invalid_response_structure_raises_error(self):
        """Incompatible response types from backend must raise ValidationError."""
        raw_bad_payload = {
            "success": True,
            "data": {
                "accounts": "this should be a list, not string",
            },
        }
        with self.assertRaises(ValidationError):
            AccountBalanceResponseSchema(**raw_bad_payload)


if __name__ == "__main__":
    unittest.main()
