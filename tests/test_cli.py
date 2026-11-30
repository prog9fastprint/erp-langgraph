"""
Unit tests for interactive CLI runner (cli.py).
Validates CLI loop commands: help/init banner, exit, company switching,
token setting, verbose toggle, session reset, and workflow invocation.
"""
import io
import unittest
from unittest.mock import patch

import cli


class TestCLIRunner(unittest.TestCase):
    """Test suite validating interactive CLI behavior and commands."""

    @patch("builtins.input", side_effect=["exit"])
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_cli_exit_immediately(self, mock_stdout, mock_input):
        cli.main()
        output = mock_stdout.getvalue()
        self.assertIn("FastPrint ERP — LangGraph StateGraph Assistant CLI", output)
        self.assertIn("Sampai jumpa! Sesi CLI diakhiri.", output)

    @patch("builtins.input", side_effect=["verbose", "co 2", "token test_jwt_token_12345", "reset", "quit"])
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_cli_special_commands(self, mock_stdout, mock_input):
        cli.main()
        output = mock_stdout.getvalue()
        self.assertIn("Mode Verbose: AKTIF", output)
        self.assertIn("Active Company ID diubah ke: 2", output)
        self.assertIn("User token diset", output)
        self.assertIn("Sesi percakapan di-reset", output)
        self.assertIn("Sampai jumpa!", output)

    @patch("cli.run_agent_sync")
    @patch("builtins.input", side_effect=["Berapa tagihan vendor PT Sumber?", "q"])
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_cli_workflow_invocation(self, mock_stdout, mock_input, mock_run):
        mock_run.return_value = {
            "detected_domain": "accounting",
            "detected_tool": "fetch_vendor_invoices",
            "verification_status": "VALID",
            "llm_calls": 2,
            "final_answer": "Ditemukan 1 tagihan sebesar Rp 5.000.000.",
        }

        cli.main()
        output = mock_stdout.getvalue()
        self.assertIn("[Route: accounting -> fetch_vendor_invoices | Status: VALID]", output)
        self.assertIn("Ditemukan 1 tagihan sebesar Rp 5.000.000.", output)
        mock_run.assert_called_once()

    def test_cli_runtime_passes_explicit_company_and_permissions(self):
        contexts = []

        async def fake_stream(**kwargs):
            contexts.append(kwargs["user_context"])
            yield "complete", {}

        with patch("cli.astream_agent_events", side_effect=fake_stream):
            cli.run_agent_sync(user_query="Halo", company_id=3)
            cli.run_agent_sync(user_query="Halo", company_id=4, user_roles=("accounting.view_bank",))

        self.assertEqual(contexts[0]["authorized_company_ids"], [3])
        self.assertEqual(contexts[0]["user_roles"], ["admin"])
        self.assertEqual(contexts[1]["authorized_company_ids"], [4])
        self.assertEqual(contexts[1]["user_roles"], ["accounting.view_bank"])

    @patch("cli.run_agent_sync")
    @patch("builtins.input", side_effect=["verbose", "Cek saldo kas", "exit"])
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_cli_verbose_mode(self, mock_stdout, mock_input, mock_run):
        mock_run.return_value = {
            "detected_domain": "accounting",
            "detected_tool": "get_account_balance",
            "verification_status": "VALID",
            "llm_calls": 2,
            "final_answer": "Saldo kas Rp 10.000.000.",
        }

        cli.main()
        output = mock_stdout.getvalue()
        self.assertIn("Mode Verbose: AKTIF", output)
        self.assertIn("--- [Rincian Eksekusi Pipeline StateGraph] ---", output)
        self.assertIn("Domain        : accounting", output)
        self.assertIn("Saldo kas Rp 10.000.000.", output)

    @patch("builtins.input", side_effect=KeyboardInterrupt)
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_cli_keyboard_interrupt(self, mock_stdout, mock_input):
        cli.main()
        output = mock_stdout.getvalue()
        self.assertIn("Sesi dihentikan.", output)


if __name__ == "__main__":
    unittest.main()
