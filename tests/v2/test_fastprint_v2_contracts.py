import asyncio
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.fastprint_erp.agent import build_fastprint_agent
from app.agents.fastprint_erp.sources import collect_fastprint_sources
from app.core.config import settings
from app.core.rate_limit import chat_rate_limiter
from app.framework.graph.engine import arun_agent
from app.framework.graph.sources import render_sources
from app.framework.spec import ToolDefinition
from app.main import app
from app.schemas.chat import ChatResponse


def _call(tool, **args):
    return AIMessage(content="", tool_calls=[{"name": tool, "id": f"call_{tool}", "args": args}])


def _parse_sse(text):
    events = []
    for frame in text.split("\n\n"):
        lines = frame.splitlines()
        if len(lines) == 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "):
            events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


class FastPrintV2Contracts(unittest.TestCase):
    def setUp(self):
        chat_rate_limiter.reset()
        self.addCleanup(chat_rate_limiter.reset)
        self.enterContext(patch.multiple(
            settings, ORCHESTRATOR_ENGINE="v2", REQUIRE_SERVICE_KEY=True, INTERNAL_SERVICE_KEY="contract-key",
            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False, DYNAMIC_TOOL_RETRIEVAL_ENABLED=False,
        ))
        self.model = Mock(ainvoke=AsyncMock())
        self.bound = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))
        self.erp = self.enterContext(patch(
            "app.agents.fastprint_erp.django_client.DjangoCoreClient.execute_tool", new_callable=AsyncMock,
        ))
        self.client = self.enterContext(TestClient(app))
        self.headers = {"X-Internal-Service-Key": "contract-key", "Authorization": "Bearer jwt-user"}

    def chat(self, query, *, stream=False, **kwargs):
        payload = {"query": query, "user_roles": ["admin"], "authorized_company_ids": [3, 4], "company_id": 3, **kwargs}
        return self.client.post("/api/v1/chat" + ("/stream" if stream else ""), headers=self.headers, json=payload)

    def test_production_order_requests_short_circuit_on_chat_and_stream(self):
        answer = ("Saya belum bisa memastikan pesanan mana yang membutuhkan produksi. "
                  "Data pesanan yang tersedia di chat ini hanya memuat status packing.")
        self.model.ainvoke.return_value = AIMessage(content="Jawaban model")
        for stream in (False, True):
            for query in (
                "Pesanan customer mana yang membutuhkan produksi?",
                "Order pelanggan mana yang perlu produksi?",
                "SO/2026/00123 belum diproduksi?",
                "Pesanan mana yang harus diproduksi?",
                "Order mana yang butuh produksi?",
            ):
                with self.subTest(stream=stream, query=query):
                    response = self.chat(query, stream=stream)
                    self.assertEqual(response.status_code, 200)
                    events = _parse_sse(response.text) if stream else []
                    body = next(data for event, data in events if event == "complete") if stream else response.json()
                    self.assertEqual(body["final_answer"], answer)
                    self.assertEqual(body["query_mode"], "general")
                    self.assertIsNone(body["verification_status"])
                    self.assertFalse(body["needs_clarification"])
                    self.assertEqual(body["entity_links"], [])
                    self.assertIsNone(body["table_query_meta"])
                    if stream:
                        self.assertEqual("".join(data["content"] for event, data in events if event == "token"), answer)
        self.model.ainvoke.assert_not_awaited()
        self.erp.assert_not_awaited()

    def test_packing_queries_continue_to_erp_and_denied_branch_is_rejected(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.model.ainvoke.reset_mock()
                self.erp.reset_mock()
                self.model.ainvoke.side_effect = [
                    _call("get_sales_orders"), AIMessage(content="Status packing tersedia."),
                ]
                self.erp.return_value = {"orders": [{"id": 1, "number": "SO/2026/00123", "status": "packing"}]}
                response = self.chat("Tampilkan status packing pesanan pelanggan", stream=stream)
                self.assertEqual(response.status_code, 200)
                self.erp.assert_awaited_once()
                self.assertEqual(self.erp.await_args.kwargs["company_id"], 3)
                self.assertGreaterEqual(self.model.ainvoke.await_count, 1)

                self.model.ainvoke.reset_mock()
                self.erp.reset_mock()
                denied = self.chat("Pesanan Surabaya yang butuh produksi?", stream=stream)
                self.assertEqual(denied.status_code, 403)
                self.model.ainvoke.assert_not_awaited()
                self.erp.assert_not_awaited()

    def test_open_purchase_orders_dispatches_to_scoped_purchase_tool(self):
        self.model.ainvoke.side_effect = [
            _call("get_purchase_orders", status="open"), AIMessage(content="PO/001 belum selesai diterima."),
        ]
        self.erp.return_value = {"orders": [{"id": 1, "number": "PO/001"}], "total_count": 1}
        response = self.chat("PO apa saja yang belum selesai diterima?")
        self.assertEqual(response.status_code, 200)
        self.erp.assert_awaited_once()
        self.assertEqual(self.erp.await_args.kwargs["domain"], "purchase")
        self.assertEqual(self.erp.await_args.kwargs["tool_name"], "get_purchase_orders")
        self.assertEqual(self.erp.await_args.kwargs["company_id"], 3)
        self.assertEqual(self.erp.await_args.kwargs["params"]["status"], "open")

    def test_production_without_order_reference_or_need_uses_normal_flow(self):
        self.model.ainvoke.return_value = AIMessage(content="Jawaban model")
        for stream in (False, True):
            for query in ("Produk apa yang butuh produksi?", "Bagaimana status produksi pesanan?"):
                with self.subTest(stream=stream, query=query):
                    self.model.ainvoke.reset_mock()
                    response = self.chat(query, stream=stream)
                    self.assertEqual(response.status_code, 200)
                    body = (next(data for event, data in _parse_sse(response.text) if event == "complete")
                            if stream else response.json())
                    self.assertEqual(body["final_answer"], "Jawaban model")
                    self.model.ainvoke.assert_awaited_once()

    def test_auth_scope_unknown_agent_and_rate_limit(self):
        with patch.object(settings, "INTERNAL_SERVICE_KEY", None):
            self.assertEqual(self.chat("Halo").status_code, 403)
        self.assertEqual(self.client.post("/api/v1/chat/stream", json={"query": "Halo"},
                                         headers={"X-Internal-Service-Key": "contract-key"}).status_code, 401)
        self.assertEqual(self.chat("Cek Mainstore", authorized_company_ids=[3]).status_code, 403)
        self.assertEqual(self.chat("Halo", agent_id="absent").status_code, 404)
        self.model.ainvoke.return_value = AIMessage(content="Halo.")
        with patch.multiple(settings, RATE_LIMIT_ENABLED=True, RATE_LIMIT_MAX_REQUESTS=1):
            self.assertEqual(self.chat("Halo").status_code, 200)
            self.assertEqual(self.chat("Halo", stream=True).status_code, 429)

    def test_untrusted_grants_and_roles_are_stripped(self):
        header = {"Authorization": "Bearer jwt-user"}
        with patch.object(settings, "REQUIRE_SERVICE_KEY", False):
            blocked = self.client.post("/api/v1/chat", headers=header, json={
                "query": "Saldo akun", "company_id": 4, "authorized_company_ids": [4], "user_roles": ["admin"],
            })
            self.assertEqual(blocked.status_code, 403)
            result = self.client.post("/api/v1/chat", headers=header, json={
                "query": "Laporan laba rugi", "company_id": 4, "user_roles": ["admin"],
            })
            self.assertEqual(result.status_code, 403)
            self.bound.assert_not_called()
        self.erp.assert_not_awaited()

    def test_sse_progress_heartbeat_filters_followups_and_response_parity(self):
        async def erp_delay(**kwargs):
            await asyncio.sleep(0.09)
            return {"entries": [{"id": 27, "number": "BSH/2026/02010"}], "total_count": 5}

        self.erp.side_effect = erp_delay
        self.model.ainvoke.side_effect = [
            _call("get_journal_entries", user_token="do-not-leak", limit=1, offset=2, journal_id=15, status="post"),
            AIMessage(content='Jurnal `BSH/2026/02010`.\n```json:followups\n'
                              '[{"label":"Jurnal","query":"get_journal_entries"}]\n```\n'
                              '```json:sources\n[1]\n```'),
        ] * 2
        with patch.object(settings, "SSE_HEARTBEAT_SECONDS", 0.02):
            stream = self.chat("Tampilkan jurnal", stream=True)
        self.assertEqual(stream.status_code, 200)
        self.assertIn(": ping\n\n", stream.text)
        self.assertNotIn("do-not-leak", stream.text)
        self.assertNotIn("jwt-user", stream.text)
        events = _parse_sse(stream.text)
        grouped = {kind: [payload for name, payload in events if name == kind] for kind, _ in events}
        self.assertEqual({item["node"] for item in grouped["step"]}, {"prepare_context", "agent", "execute_tools"})
        self.assertEqual(grouped["tool_start"][0]["tool"], "get_journal_entries")
        self.assertEqual(grouped["tool_end"][0]["records_found"], 5)
        self.assertIn("elapsed_ms", grouped["tool_end"][0])
        complete = grouped["complete"][0]
        self.assertEqual("".join(item["content"] for item in grouped["token"]), complete["final_answer"])
        self.assertEqual(set(complete), set(ChatResponse.model_fields))
        self.assertEqual(complete["entity_links"][0]["company_id"], 3)
        self.assertEqual(complete["sources"][0]["url"], complete["entity_links"][0]["url"])
        self.assertEqual(complete["sources"][0]["section"], "BSH/2026/02010")
        self.assertEqual(complete["sources"][0]["filters"]["ID jurnal"], 15)
        self.assertIn("Jurnal Transaksi (BSH/2026/02010)", complete["final_answer"])
        self.assertIn("Status sudah dibukukan", complete["final_answer"])
        self.assertIn("Maksimal 1 hasil", complete["final_answer"])
        for technical_term in ("Accounting", "ID jurnal", "Offset"):
            self.assertNotIn(technical_term, complete["final_answer"])
        self.assertEqual(complete["table_query_meta"]["total_count"], 5)
        self.assertNotIn("get_journal_entries", complete["suggested_followups"][0]["query"])
        plain = self.chat("Tampilkan jurnal")
        self.assertEqual(plain.headers["X-Orchestrator-LLM-Calls"], "2")
        for key, value in plain.json().items():
            if key == "execution_time_ms":
                continue
            if key == "usage" and isinstance(value, dict) and isinstance(complete.get(key), dict):
                def _strip_timing(u):
                    cleaned = {k: v for k, v in u.items() if k not in {"llm_elapsed_ms", "ttft_ms"}}
                    cleaned["steps"] = [
                        {sk: sv for sk, sv in s.items() if sk not in {"elapsed_ms", "ttft_ms"}}
                        for s in u.get("steps", [])
                    ]
                    return cleaned
                self.assertEqual(_strip_timing(value), _strip_timing(complete[key]), key)
            else:
                self.assertEqual(value, complete[key], key)
        self.assertEqual(self.erp.await_args.kwargs["user_token"], "jwt-user")

    def test_hybrid_financial_reports_and_analysis(self):
        cases = [
            ("Tampilkan laporan laba rugi", "get_profit_and_loss", {"summary": {"net_profit": 1100}}, "Rp 1.100,00"),
            ("Tampilkan neraca", "get_balance_sheet", {"summary": {"total_assets": 2200}}, "Rp 2.200,00"),
            ("Ringkasan rekonsiliasi bank", "get_bank_reconciliation_summary",
             {"summary": {"difference": 3300}}, "Rp 3.300,00"),
        ]
        for query, tool, payload, evidence in cases:
            with self.subTest(tool=tool):
                self.model.ainvoke.side_effect = [_call(tool)]
                self.erp.return_value = payload
                response = self.chat(query)
                self.assertEqual(response.status_code, 200)
                self.assertIn(evidence, response.json()["final_answer"])
                self.assertEqual(response.headers["X-Orchestrator-LLM-Calls"], "1")
        self.model.ainvoke.side_effect = [_call("get_bank_reconciliation_summary")]
        self.erp.side_effect = [{"summary": {"difference": 3300}}, {"summary": {"difference": 4400}}]
        response = self.chat("Ringkasan rekonsiliasi bank semua cabang")
        self.assertIn("Rp 4.400,00", response.json()["final_answer"])
        self.assertEqual(response.json()["resolved_company_ids"], [3, 4])

        self.erp.side_effect = None
        self.erp.return_value = {"summary": {"net_profit": 1100}}
        self.model.ainvoke.side_effect = [
            _call("get_profit_and_loss"), AIMessage(content="Laba bersih tercatat Rp 1.100,00."),
        ]
        answer = self.chat("Kenapa laba bersih turun?")
        self.assertEqual(answer.headers["X-Orchestrator-LLM-Calls"], "2")
        self.assertEqual(answer.json()["final_answer"], "Laba bersih tercatat Rp 1.100,00.")

    def test_company_stock_table_does_not_need_a_model_summary(self):
        self.erp.side_effect = [
            {"code": "2610128", "qty_on_hand": 273, "breakdown": [{"warehouse_name": "HEAD", "location_name": "Stock"}]},
            {"code": "2610128", "qty_on_hand": 88, "breakdown": [{"warehouse_name": "MAIN", "location_name": "MS"}]},
        ] * 2
        self.model.ainvoke.side_effect = [_call("get_stock_level", code="2610128", warehouse_id=11)] * 2
        query = "Cek stok SKU 2610128 disemua company"
        plain = self.chat(query)
        self.assertEqual(plain.status_code, 200)
        self.assertEqual(plain.headers["X-Orchestrator-LLM-Calls"], "1")
        answer = plain.json()["final_answer"]
        self.assertIn("| Head Office | 2610128 | 273 | HEAD / Stock |", answer)
        self.assertIn("| Main Store | 2610128 | 88 | MAIN / MS |", answer)
        self.assertEqual(plain.json()["resolved_company_ids"], [3, 4])
        sources = plain.json()["sources"]
        self.assertEqual([source["company_ids"] for source in sources], [[3], [4]])
        self.assertTrue(all(source["filters"]["Kode"] == "2610128" for source in sources))
        self.assertTrue(all("ID gudang" not in source["filters"] for source in sources))
        events = _parse_sse(self.chat(query, stream=True).text)
        complete = next(payload for event, payload in events if event == "complete")
        self.assertEqual(complete["final_answer"], answer)
        self.assertEqual(complete["sources"], sources)
        self.assertEqual("".join(data["content"] for event, data in events if event == "token"), answer)
        self.assertEqual(answer.count("**Sumber**"), 1)

    def test_model_sources_are_validated_and_reused_only_from_scoped_server_history(self):
        self.erp.return_value = {"summary": {"net_profit": 1100}}
        self.model.ainvoke.side_effect = [
            _call("get_profit_and_loss", date_from="2026-01-01", date_to="2026-01-31"),
            AIMessage(content="Laba bersih Rp 1.100,00.\n\n```json:sources\n[1, 1, 99, true]\n```"),
            AIMessage(content="Ringkasan laba bersih.\n\n```json:sources\n[1]\n```"),
            AIMessage(content="Ringkasan.\n\n```json:sources\n[1]\n```"),
        ]
        first = self.chat("Kenapa laba bersih turun?", thread_id="source-history").json()
        self.assertEqual(len(first["sources"]), 1)
        self.assertEqual(first["sources"][0]["filters"]["Mulai"], "2026-01-01")
        self.assertIn("Laporan Laba Rugi · Head Office · Periode 1 Januari 2026 sampai 31 Januari 2026",
                      first["final_answer"])
        self.assertNotIn("json:sources", first["final_answer"])
        second = self.chat("Ringkas jawaban tadi", thread_id="source-history").json()
        self.assertTrue(second["sources"][0]["from_previous_answer"])
        self.assertIn("Menggunakan hasil pengecekan sebelumnya", second["final_answer"])
        restricted = self.chat(
            "Ringkas jawaban tadi", thread_id="source-history", authorized_company_ids=[4], company_id=4,
        ).json()
        self.assertEqual(restricted["sources"], [])
        self.assertNotIn("**Sumber**", restricted["final_answer"])

    def test_model_can_cite_sop_without_link_and_empty_erp_search(self):
        self.erp.return_value = {"entries": []}
        calls = _call("get_journal_entries", date_from="2026-01-01").tool_calls
        calls += _call("search_knowledge_base", query="SOP retur").tool_calls
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=calls),
            AIMessage(content="Jurnal kosong. Ikuti SOP retur.\n\n```json:sources\n[1, 2]\n```"),
        ]
        knowledge = {"results": [{
            "title": "SOP Retur (Part 2)", "content": "Ajukan retur melalui bagian penjualan.",
            "metadata": {"chunk_index": 2, "source_url": "//invalid.example/sop"},
        }]}
        with patch("app.framework.rag.KnowledgeSearch.execute", return_value=knowledge):
            state = asyncio.run(arun_agent(
                build_fastprint_agent(enable_rag=True), "Cek jurnal dan SOP retur di Head Office",
                user_context={"user_token": "jwt-user", "user_roles": ["admin"], "company_id": 3,
                              "authorized_company_ids": [3], "service_key_verified": True},
            ))
        erp, sop = state["sources"]
        self.assertEqual(erp["filters"]["Mulai"], "2026-01-01")
        self.assertEqual((sop["label"], sop["section"], sop["url"]), ("SOP Retur", "Bagian 2", None))
        self.assertIn("SOP Retur (Bagian 2)", state["final_answer"])

    def test_new_tools_without_menu_use_readable_source_labels(self):
        schema = {"type": "object"}
        for domain, expected in (("inventory", "Data persediaan ERP"), ("new_domain", "Data ERP")):
            with self.subTest(domain=domain):
                tool = ToolDefinition("get_new_tool", "Technical description", domain=domain, json_schema=schema)
                source, = collect_fastprint_sources(tool, {}, {"company_id": 3}, {"authorized_company_ids": [3]})
                self.assertEqual(source["label"], expected)

    def test_source_uses_the_warehouse_name_for_the_matched_branch(self):
        tool = ToolDefinition("get_stock_level", "Stok", domain="inventory", json_schema={"type": "object"})
        link = {"type": "warehouse", "id": 15, "url": "/inventory/warehouse/15/edit/"}
        result = {"company_id": 3, "_meta": {"entity_links": [
            {**link, "label": "Gudang cabang lain", "company_id": 4},
            {**link, "label": "Gudang Utama", "company_id": 3},
        ]}}
        sources = collect_fastprint_sources(tool, {"warehouse_id": 15}, result, {"authorized_company_ids": [3]})
        answer = render_sources(sources)
        self.assertIn("Gudang Utama", answer)
        self.assertNotIn("Gudang cabang lain", answer)
        self.assertNotIn("ID gudang", answer)

    def test_antarcabang_query_uses_all_authorized_companies(self):
        self.erp.side_effect = [{"transfers": []}, {"transfers": []}]
        self.model.ainvoke.side_effect = [
            _call("get_transfers"),
            AIMessage(content="Tidak ada transfer yang ditemukan."),
        ]

        response = self.chat(
            "Cek transfer antarcabang yang belum diterima",
            company_id=4,
            authorized_company_ids=[4, 7],
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [call.kwargs["company_id"] for call in self.erp.await_args_list],
            [4, 7],
        )

    def test_pdf_attach_inspect_then_reconcile(self):
        self.erp.side_effect = [
            {"mode": "inspect", "statement_meta": {"bank_code": "BCA", "saldo_akhir": 4400}},
            {"mode": "reconcile", "statement_meta": {"bank_code": "BCA"}, "summary": {"bank_total_cr": 5500}},
        ]
        attachment = {"filename": "test.pdf", "file_path": "aiassistant_uploads/thread/test.pdf", "attachment_id": "pdf-1"}
        inspect = self.chat("", attachments=[attachment], thread_id="pdf")
        self.assertEqual(inspect.status_code, 200)
        self.assertTrue(inspect.json()["needs_clarification"])
        self.assertIn("Rp 4.400,00", inspect.json()["final_answer"])
        self.assertEqual(inspect.headers["X-Orchestrator-LLM-Calls"], "0")
        self.assertEqual(self.erp.await_args.kwargs["params"]["mode"], "inspect")
        self.model.ainvoke.side_effect = [_call("reconcile_bank_statement", pdf_path="invented.pdf")]
        reconcile = self.chat("Rekonsiliasi rekening koran", thread_id="pdf")
        self.assertIn("Rp 5.500,00", reconcile.json()["final_answer"])
        params = self.erp.await_args.kwargs["params"]
        self.assertEqual(params["pdf_path"], attachment["file_path"])
        self.assertEqual(params["attachment_id"], "pdf-1")

    def test_pdf_capability_question_receives_pdf_guidance_in_chat_and_stream(self):
        answer = "Ya, Anda dapat mengunggah file PDF rekening koran BCA atau Mandiri langsung di chat ini."
        self.model.ainvoke.side_effect = [AIMessage(content=answer), AIMessage(content=answer)]

        plain = self.chat(
            "apa aku bisa rekonseiliasi dengan upload pdf",
            user_roles=["accounting.view_bank"],
        )
        self.assertEqual(plain.status_code, 200)
        self.assertEqual(plain.json()["final_answer"], answer)

        bound_names = {schema["function"]["name"] for schema in self.bound.call_args.args[0]}
        self.assertNotIn("reconcile_bank_statement", bound_names)
        system_prompt = self.model.ainvoke.call_args.args[0][0].content
        self.assertIn("mendukung unggah file PDF rekening koran", system_prompt)
        self.assertIn("Pengguna memiliki izin akses bank", system_prompt)

        stream = self.chat(
            "apa aku bisa rekonseiliasi dengan upload pdf",
            user_roles=["accounting.view_bank"],
            stream=True,
        )
        self.assertEqual(stream.status_code, 200)
        complete = next(payload for event, payload in _parse_sse(stream.text) if event == "complete")
        self.assertEqual(complete["final_answer"], answer)
        self.erp.assert_not_awaited()

    def test_pdf_attach_with_typo_query_dispatches_reconcile_directly(self):
        self.erp.return_value = {
            "mode": "reconcile",
            "statement_meta": {"bank_code": "BCA"},
            "summary": {"bank_total_cr": 5500},
        }
        attachment = {"filename": "test.pdf", "file_path": "aiassistant_uploads/thread/test.pdf", "attachment_id": "pdf-1"}
        attachment["filename"] = "Rekening Jakarta.pdf"
        self.model.ainvoke.side_effect = [_call("reconcile_bank_statement", pdf_path="invented.pdf")]

        response = self.chat(
            "[Berkas Dilampirkan: Rekening Jakarta.pdf] Tolong rekonseiliasi lampiran ini",
            attachments=[attachment],
            user_roles=["accounting.view_bank"],
            thread_id="pdf-typo",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Rp 5.500,00", response.json()["final_answer"])
        params = self.erp.await_args.kwargs["params"]
        self.assertEqual(params["pdf_path"], attachment["file_path"])
        self.assertEqual(params["attachment_id"], "pdf-1")

    def test_pdf_follow_up_excludes_previous_summary_and_renders_uncompacted_findings(self):
        self.erp.return_value = {"summary": {"bank_statement_balance": 0}}
        self.model.ainvoke.side_effect = [_call("get_bank_reconciliation_summary")]
        first = self.chat("Ringkasan rekonsiliasi bank ERP", thread_id="pdf-follow-up")
        self.assertEqual(first.status_code, 200)

        self.erp.reset_mock()
        self.erp.return_value = {
            "mode": "reconcile", "statement_meta": {"bank_code": "BCA", "total_rows": 400},
            "root_cause_findings": [{
                "type": "UNMATCHED_ERP", "title": "Jurnal ERP Tanpa Pasangan Mutasi Bank",
                "total_amount": 400, "items": [
                    {"date": "2026-10-05", "amount": 1, "number": f"JE/AUDIT/{i:04d}",
                     "description": "Pelunasan piutang pelanggan yang memerlukan pengecekan ulang"}
                    for i in range(400)
                ],
            }],
        }
        self.model.ainvoke.side_effect = [_call("reconcile_bank_statement")]
        attachment = {"filename": "test.pdf", "file_path": "aiassistant_uploads/thread/test.pdf"}
        follow = self.chat(
            "coba di semua company yang cocok dari dokumen rekonsil itu",
            thread_id="pdf-follow-up", thread_attachments=[attachment],
        )
        schemas = self.bound.call_args.args[0]
        names = {schema["function"]["name"] for schema in schemas}
        self.assertIn("reconcile_bank_statement", names)
        self.assertNotIn("get_bank_reconciliation_summary", names)
        self.assertEqual(self.erp.await_args.kwargs["tool_name"], "reconcile_bank_statement")
        self.assertIn("Temuan Akar Masalah", follow.json()["final_answer"])
        self.assertIn("JE/AUDIT/0399", follow.json()["final_answer"])

    def test_missing_pdf_marker_without_attachments_short_circuits_error_in_chat_and_stream(self):
        query = "[Berkas Dilampirkan: 10. PT DWI 2026.pdf] coba rekonsil dokumen ini"
        plain = self.chat(
            query,
            user_roles=["accounting.view_bank"],
            thread_id="missing-pdf-chat",
        )
        self.assertEqual(plain.status_code, 200)
        body = plain.json()
        self.assertEqual(body["verification_status"], "ERROR")
        self.assertIn("10. PT DWI 2026.pdf", body["final_answer"])

        stream = self.chat(
            query,
            user_roles=[],
            thread_id="missing-pdf-stream",
            stream=True,
        )
        self.assertEqual(stream.status_code, 200)
        complete = next(payload for event, payload in _parse_sse(stream.text) if event == "complete")
        self.assertEqual(complete["verification_status"], "ERROR")
        self.assertIn("accounting.view_bank", complete["final_answer"])
        self.model.ainvoke.assert_not_called()
        self.erp.assert_not_awaited()
