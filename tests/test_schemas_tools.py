"""
Unit tests for manifest-backed AI tool JSON Schema validation (FastPrint ERP Native Tools).
Validates Draft 2020-12 input parameter validation across bundled manifest schemas.
"""
import unittest

from app.agents.fastprint_erp.tools import FASTPRINT_TOOL_MAP
from app.framework.json_schema_validator import JsonSchemaValidationError


class TestManifestInputSchemas(unittest.TestCase):
    """Test suite for manifest-backed LLM tool input parameter validation."""

    def test_customer_analytics_mode_and_thresholds_validation(self):
        tool = FASTPRINT_TOOL_MAP["get_customer_analytics"]
        cleaned = tool.validate_args(
            {"mode": "rfm", "recency_thresholds": [30, 60, 90, 180], "monetary_thresholds": [1.0, 2.0, 3.0, 4.0]}
        )
        self.assertEqual(cleaned["mode"], "rfm")
        self.assertTrue(cleaned["consolidate_customers"])
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"mode": "invalid_mode"})
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"compare_months": 0})

    def test_account_balance_invalid_date_format_raises_error(self):
        tool = FASTPRINT_TOOL_MAP["get_account_balance"]
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"date_from": "01/01/2026"})
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"date_to": "invalid-date"})

    def test_journal_entries_limit_bounds_and_date_validation(self):
        tool = FASTPRINT_TOOL_MAP["get_journal_entries"]
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"limit": 201})
        cleaned = tool.validate_args({"limit": 200})
        self.assertEqual(cleaned["limit"], 200)
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"date_from": "2026-13-45"})

    def test_product_info_limit_bounds_validation(self):
        tool = FASTPRINT_TOOL_MAP["get_product_info"]
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"limit": 51})
        with self.assertRaises(JsonSchemaValidationError):
            tool.validate_args({"limit": "not-an-int"})


if __name__ == "__main__":
    unittest.main()
