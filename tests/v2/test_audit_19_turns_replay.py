import json
import unittest
from datetime import date
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from app.core.config import settings
from app.main import app
from scripts.benchmark_v2_audit import AUDIT_TURNS, assess, replay, request_body


GRANTS = [1, 3, 4, 5, 6, 7, 8]
JOURNAL = "BSH/2026/02010"
OCTOBER = {"date_from": "2026-10-01", "date_to": "2026-10-31"}
Q4 = {"date_from": "2026-10-01", "date_to": "2026-12-31"}


def call(name, suffix="", **args):
    return {"name": name, "id": f"call_{name}{suffix}", "args": args}


def tools(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def say(text):
    return AIMessage(content=text)


class NovemberAuditReplay(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            settings, ORCHESTRATOR_ENGINE="v2", INTERNAL_SERVICE_KEY="audit-key", REQUIRE_SERVICE_KEY=True,
            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False, DYNAMIC_TOOL_RETRIEVAL_ENABLED=False,
        ))
        self.enterContext(patch("app.agents.fastprint_erp.hooks.get_current_erp_date", return_value=date(2026, 11, 27)))
        self.enterContext(patch(
            "app.agents.fastprint_erp.helpers.get_current_erp_date", return_value=date(2026, 11, 27),
        ))
        self.model = Mock(ainvoke=AsyncMock(side_effect=self.respond))
        self.bound = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))
        self.dispatch = self.enterContext(patch(
            "app.agents.fastprint_erp.django_client.DjangoCoreClient.execute_tool", new_callable=AsyncMock, side_effect=self.erp,
        ))
        self.client = self.enterContext(TestClient(app))

    async def respond(self, messages):
        response = self.responses.pop(0)
        exposed = {row["function"]["name"] for row in self.bound.call_args.args[0]}
        for item in response.tool_calls:
            self.assertIn(item["name"], exposed)
        context = "\n".join(message.text for message in messages[1:])
        expected_context = {
            10: "82.765.375", 12: "369.665.128", 14: "invoice yang belum di bayar",
            19: "2.938.450.685",
        }
        if self.turn in expected_context:
            self.assertIn(expected_context[self.turn], context)
        if self.turn == 8 and response.tool_calls and not response.tool_calls[0]["args"]:
            self.assertIsInstance(messages[-1], ToolMessage)
            self.assertIn("Kode COA tidak valid", messages[-1].text)
        return response

    async def erp(self, *, tool_name, params, company_id, user_token, **kwargs):
        self.assertEqual(user_token, "audit-jwt")
        self.assertIn(company_id, GRANTS)
        self.assertTrue(set(params.get("company_ids", [])).issubset(GRANTS))
        if tool_name == "get_journal_entries" and self.turn in {4, 15}:
            self.assertEqual(params["entry_number"], JOURNAL)
            return {"entries": [{
                "id": 2857700, "number": JOURNAL, "date": "2026-08-13", "status": "post",
                "lines": [{"account_code": "11207MS", "debit": 149260}],
            }]} if company_id == 4 else {"entries": [], "total_count": 0}
        if tool_name == "get_account_health" and self.turn == 3:
            return {"accounts": [{"account_id": 2, "company_id": 4, "account_name": "Shopee Main Store",
                                  "order_fetch_error_count": 2, "activity_log_count": 33}]}
        if tool_name == "get_bank_reconciliation_summary" and self.turn == 5:
            self.assertEqual({key: params[key] for key in OCTOBER}, OCTOBER)
            balances = {4: (1120754191, 92305773, 1028448418), 7: (0, -112963, 112963)}
            statement, book, delta = balances[company_id]
            return {"summary": {"bank_statement_balance": statement, "erp_book_balance": book, "difference": delta}}
        if tool_name == "get_account_balance":
            if self.turn in {6, 8}:
                self.assertEqual(company_id, 4)
                accounts = [{"account_code": "11200MS-A", "account_name": "KAS MS", "ending_balance": -1294000}]
                if self.turn == 6:
                    accounts += [{"account_code": "11217MS", "account_name": "BANK BCA", "ending_balance": 978392722.45}]
                return {"accounts": accounts}
            if self.turn == 7:
                self.assertEqual(params["search"].casefold(), "bca dwi")
                accounts = {5: "11207MKS", 6: "11210BDG", 8: "11211JKT"}
                return {"accounts": [{
                    "account_code": accounts[company_id], "account_name": "BANK BCA PT.DWI PRINTA JAYA",
                }]} if company_id in accounts else {"accounts": []}
        if tool_name == "get_general_ledger" and self.turn == 8:
            self.assertEqual(params["account_code"], "11200MS-A")
            return {"account_code": "11200MS-A", "total_count": 760}
        if tool_name == "get_profit_and_loss" and self.turn == 9:
            self.assertEqual(company_id, 3)
            return {
                "summary": {"net_profit": -82765375.53, "operating_expenses": 82765518.02, "other_net": 142.49},
                "breakdown": [{"group_name": "Operating Expenses", "types": [
                    {"type_name": "Expenses", "accounts": [{"account_code": "52000HO", "account_name": "BEBAN BUNGA"}]},
                ]}],
            }
        if tool_name == "get_balance_sheet" and self.turn == 11:
            self.assertEqual(company_id, 3)
            return {
                "summary": {"net_balance_check": {"is_balanced": False, "difference": 369665128.73}},
                "unbalanced_entries": [{"difference": 372538471.73}],
            }
        if tool_name == "get_journal_entries" and self.turn in {13, 14}:
            self.assertEqual({key: params[key] for key in OCTOBER}, OCTOBER)
            self.assertEqual(params["status"], "unpaid")
            self.assertEqual(params["search"], "invoice")
            self.assertEqual(company_id, 3 if self.turn == 13 else 8)
            return {"total_count": 15 if self.turn == 13 else 19, "entries": []}
        if tool_name == "get_general_ledger" and self.turn == 16:
            self.assertEqual(company_id, 3)
            self.assertEqual(params["account_code"], "11250HO")
            return {"account_code": "11250HO", "total_debit": 205553072.72, "total_credit": 195312500.00}
        if tool_name == "get_fee_and_escrow_anomalies" and self.turn == 17:
            self.assertEqual(params["category"], "high_fee")
            self.assertEqual(params["min_pct"], 20)
            self.assertIn(6, params["company_ids"])
            return {"summary": {"scanned_orders": 2087, "total_anomalies": 1},
                    "anomalies": [{"company_id": 6, "fee_difference": 4338}]}
        if tool_name == "get_sales_summary" and self.turn == 18:
            self.assertEqual(params["company_ids"], GRANTS)
            self.assertEqual({key: params[key] for key in Q4}, Q4)
            return {"period": Q4, "confirmed_metrics": {"realized_revenue": 2938450685, "orders_count": 7402}}
        self.fail(f"Unexpected ERP dispatch on turn {self.turn}: {tool_name} at {company_id}")

    def test_nineteen_turns_preserve_scope_filters_and_source_evidence(self):
        balance = call("get_account_balance", search="BCA dwi", account_type="Bank and Cash")
        responses = {
            1: [say("Halo, saya bisa membantu memeriksa data FastPrint ERP.")],
            2: [say('[[CLARIFICATION]] Data marketplace apa yang ingin dilihat?\n```json:followups\n'
                    '[{"label":"Kesehatan akun","query":"get_account_health"},'
                    '{"label":"ID akun","query":"account_id=BCA_ID"}]\n```')],
            3: [tools(call("get_account_health")), say("Kesehatan marketplace menunjukkan 2 error terverifikasi.")],
            4: [tools(call("get_journal_entries")), say(f"Jurnal `{JOURNAL}` ada di Main Store.")],
            5: [tools(call("get_bank_reconciliation_summary", bank_name="Shopee", **OCTOBER))],
            6: [tools(call("get_account_balance", account_type="Bank and Cash")),
                say("Kas kecil 11200MS-A Rp -1.294.000,00 dan BCA 11217MS Rp 978.392.722,45.")],
            7: [tools(balance, {**balance, "id": "duplicate"})],
            8: [tools(call("get_general_ledger", "bad", account_code="MAINSTORE_CASH")),
                tools(call("get_general_ledger", "correct")), say("Buku besar 11200MS-A berisi 760 baris.")],
            9: [tools(call("get_profit_and_loss", **OCTOBER))],
            10: [say("Head Office mencatat rugi bersih Rp 82.765.375,53. Beban operasional tercatat terpisah.")],
            11: [tools(call("get_balance_sheet", as_of_date="2026-11-30"))],
            12: [say("Neraca mencatat selisih Rp 369.665.128,73. Periksa jurnal dengan debit dan kredit yang berbeda.")],
            13: [tools(call("get_journal_entries", status="unpaid", search="invoice",
                            date_from="2026-08-01", date_to="2026-08-31")),
                 say("Head Office memiliki 15 invoice belum dibayar pada Oktober 2026.")],
            14: [tools(call("get_journal_entries", date_from="2026-11-01", date_to="2026-11-30")),
                 say("Jakarta memiliki 19 invoice belum dibayar pada Oktober 2026.")],
            15: [tools(call("get_journal_entries", include_lines=True)),
                 say(f"`{JOURNAL}` mencatat debit Rp 149.260,00 ke 11207MS.")],
            16: [tools(call("get_general_ledger", account_code="11250HO", **OCTOBER)),
                 say("Selisih uang masuk Rp 16.500.018,00. Uang keluar cocok Rp 195.312.500,00.")],
            17: [tools(call("get_fee_and_escrow_anomalies", marketplace="Shopee", category="high_fee", min_pct=20)),
                 say("Satu anomali Shopee di Bandung, dengan selisih Rp 4.338.")],
            18: [tools(call("get_sales_summary", **Q4))],
            19: [say("Angka per cabang untuk Oktober, November, dan Desember belum tersedia. "
                     "Ringkasan kuartal tidak cukup untuk mengisi matriks.")],
        }
        for turn in AUDIT_TURNS:
            with self.subTest(turn=turn.number):
                self.turn = turn.number
                self.responses = responses[turn.number]
                self.dispatch.reset_mock()
                body = request_body(turn, "mock", GRANTS, ["admin"])
                if turn.number == 13:
                    body["query"] = "Mana saja invoice yang belum di bayar di bulan lalu ??"
                response = self.client.post("/api/v1/chat", json=body, headers={
                    "Authorization": "Bearer audit-jwt", "X-Internal-Service-Key": "audit-key",
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertFalse(self.responses, "scripted model response was not reached")
                self.assertEqual(assess(turn, response.json()), [], response.json())
                if turn.number in {1, 2, 10, 12, 19}:
                    self.dispatch.assert_not_awaited()
                if turn.number == 7:
                    companies = [item.kwargs["company_id"] for item in self.dispatch.await_args_list]
                    self.assertEqual(companies[0], 4)
                    self.assertCountEqual(companies, GRANTS)
                if turn.number == 15:
                    self.assertEqual(self.dispatch.await_args_list[0].kwargs["company_id"], 3)


class AuditBenchmarkTests(unittest.TestCase):
    def test_runner_keeps_threads_and_reports_observed_model_calls(self):
        seen = []

        def handler(request):
            body = json.loads(request.content)
            seen.append(body)
            return httpx.Response(200, json={"final_answer": "Jawaban dari endpoint"},
                                  headers={"X-Orchestrator-LLM-Calls": "1"})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            report = replay(client, "http://mock", "v2", {}, GRANTS, ["admin"])
        self.assertEqual(len(seen), 19)
        self.assertEqual(seen[12]["thread_id"], seen[14]["thread_id"])
        self.assertNotEqual(seen[0]["thread_id"], seen[14]["thread_id"])
        self.assertEqual(report["turns"][0]["llm_calls"], 1)
        self.assertLess(report["passed"], 18)
