"""Unit tests for FastPrint ERP text/payload helpers relocated out of app/core/context.py."""

import unittest


class FastPrintTextUtilsTests(unittest.TestCase):
    def test_clean_product_identifier_strips_conversational_prefixes(self):
        from app.agents.fastprint_erp.text_utils import clean_product_identifier

        self.assertEqual(clean_product_identifier("produk: Tinta Sublimation?"), "Tinta Sublimation")
        self.assertEqual(clean_product_identifier("SKU-UNKNOWN-999"), "SKU-UNKNOWN-999")
        self.assertIsNone(clean_product_identifier(None))

    def test_sanitize_tool_params_strips_secrets_internal_and_blank_keys(self):
        from app.agents.fastprint_erp.text_utils import sanitize_tool_params

        cleaned = sanitize_tool_params({
            "company_id": 3,
            "search": "BCA",
            "user_token": "jwt-secret",
            "api_key": "secret-key",
            "_internal": True,
            "empty_str": "   ",
            "none_val": None,
        })
        self.assertEqual(cleaned, {"company_id": 3, "search": "BCA"})
        self.assertEqual(sanitize_tool_params(None), {})

    def test_resolve_tool_record_count_handles_errors_lists_and_summaries(self):
        from app.agents.fastprint_erp.text_utils import resolve_tool_record_count

        self.assertEqual(resolve_tool_record_count({"success": False, "error": "denied"}), 0)
        self.assertEqual(resolve_tool_record_count({"products": [{"id": 1}, {"id": 2}]}), 2)
        self.assertEqual(resolve_tool_record_count({"data": {"bills": [{"id": 9}]}}), 1)
        self.assertEqual(resolve_tool_record_count({"summary": {"total_orders": 5}, "total_count": 0}), 1)
        self.assertEqual(resolve_tool_record_count({"totals": {"net_profit": 1000}}), 1)
        self.assertEqual(resolve_tool_record_count({"exclude_zero": True, "out_of_stock_count": 3}), 1)
        self.assertEqual(resolve_tool_record_count({}), 0)

    def test_resolve_tool_record_count_checks_other_velocity_lists_after_empty_fast_moving(self):
        from app.agents.fastprint_erp.text_utils import resolve_tool_record_count

        self.assertEqual(
            resolve_tool_record_count({
                "fast_moving": [],
                "slow_moving": [{"id": 1}, {"id": 2}],
                "restock_recommendations": [],
            }),
            2,
        )
        self.assertEqual(
            resolve_tool_record_count({
                "fast_moving": [],
                "slow_moving": [],
                "restock_recommendations": [{"id": 3}],
            }),
            1,
        )

    def test_has_anaphoric_reference_detects_pronouns_and_clitics(self):
        from app.agents.fastprint_erp.text_utils import has_anaphoric_reference

        self.assertTrue(has_anaphoric_reference("Berapa stoknya sekarang?"))
        self.assertTrue(has_anaphoric_reference("Cek tagihan vendor tersebut"))
        self.assertFalse(has_anaphoric_reference("Laporan laba rugi Head Office Oktober 2026"))

    def test_is_analytical_thinking_query_distinguishes_causal_vs_plain_table(self):
        from app.agents.fastprint_erp.text_utils import is_analytical_thinking_query

        self.assertTrue(is_analytical_thinking_query("Kenapa laba bersih turun bulan ini?"))
        self.assertTrue(is_analytical_thinking_query("Analisis penyebab beban operasional meningkat"))
        self.assertFalse(is_analytical_thinking_query("Tampilkan tabel daftar akun kas Main Store"))
        self.assertFalse(is_analytical_thinking_query(""))

    def test_core_context_contains_only_timezone_utilities(self):
        import app.core.context as core_context

        for expected in ("get_erp_tzinfo", "get_current_erp_datetime", "get_current_erp_date"):
            self.assertTrue(hasattr(core_context, expected), expected)
        for removed in (
            "clean_product_identifier",
            "sanitize_tool_params",
            "resolve_tool_record_count",
            "has_anaphoric_reference",
            "is_analytical_thinking_query",
            "DJANGO_TECHNICAL_FIELDS",
            "trim_conversation_messages",
            "sanitize_erp_payload",
            "build_contextual_prompt",
        ):
            self.assertFalse(hasattr(core_context, removed), f"Legacy/ERP symbol still in app.core.context: {removed}")
