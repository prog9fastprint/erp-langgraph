"""Regression tests for Step 15 categorized tool error telemetry and redacted structured logs."""

import asyncio
import json
import logging
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from app.core.config import settings
from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.registry import AgentRegistry
from app.framework.spec import AgentSpec, ToolDefinition
from app.main import app


class StrictParams(BaseModel):
    count: int = Field(ge=1)
    account_note: str | None = None


def _tool_call(name: str, call_id: str = "call_1", **args):
    return {"name": name, "id": call_id, "args": args}


def _parse_json_logs(records: list[logging.LogRecord], event: str | None = None) -> list[dict]:
    parsed = []
    for record in records:
        try:
            data = json.loads(record.getMessage())
        except ValueError:
            continue
        if isinstance(data, dict) and (event is None or data.get("event") == event):
            parsed.append(data)
    return parsed


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class ToolErrorTelemetryAndLoggingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.connector = Mock(execute_tool=AsyncMock(return_value={"rows": [{"id": 1}, {"id": 2}]}))
        self.tools = (
            ToolDefinition("read_report", "Read report", StrictParams, "demo"),
            ToolDefinition("restricted_read", "Restricted read", StrictParams, "demo", required_permission="finance.view"),
            ToolDefinition("write_entry", "Write entry", StrictParams, "demo", is_write=True),
        )
        self.model = Mock(ainvoke=AsyncMock())
        self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))

    def _spec(self, **kwargs) -> AgentSpec:
        return AgentSpec("demo_agent", "Help", self.tools, {"demo": self.connector}, **kwargs)

    async def test_success_tool_emits_correlated_structured_log(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_tool_call("read_report", count=2)]),
            AIMessage(content="Berhasil."),
        ]
        with self.assertLogs("app.framework.graph.engine", level="INFO") as cm:
            result = await arun_agent(
                self._spec(),
                "Cek laporan",
                user_context={
                    "request_id": "req-ok-01",
                    "company_id": 4,
                    "company_ids": [4, 7],
                    "authorized_company_ids": [4, 7],
                    "user_roles": ["finance.view"],
                },
            )
        self.assertEqual(result["final_answer"], "Berhasil.")
        entries = _parse_json_logs(cm.records, event="tool_execution")
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["request_id"], "req-ok-01")
        self.assertEqual(entry["agent_id"], "demo_agent")
        self.assertEqual(entry["tool_name"], "read_report")
        self.assertEqual(entry["effective_company_ids"], [4, 7])
        self.assertGreaterEqual(entry["elapsed_ms"], 0.0)
        expected_bytes = len(json.dumps({"rows": [{"id": 1}, {"id": 2}]}, ensure_ascii=False).encode("utf-8"))
        self.assertEqual(entry["payload_bytes"], expected_bytes)
        self.assertEqual(entry["records_found"], 2)
        self.assertIsNone(entry["error_category"])
        self.assertEqual(entry["status"], "success")

    async def test_classifies_all_eight_error_categories(self):
        cases = [
            (
                "permission_denied_role",
                "restricted_read",
                {"count": 1},
                {"user_roles": []},
                None,
                {},
                "permission_denied",
            ),
            (
                "permission_denied_write_approval",
                "write_entry",
                {"count": 1},
                {"user_roles": ["admin"]},
                None,
                {"approval_hook": AsyncMock(return_value=False)},
                "permission_denied",
            ),
            (
                "permission_denied_http_403",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(return_value={"error": "Forbidden", "status_code": 403}),
                {},
                "permission_denied",
            ),
            (
                "validation_error",
                "read_report",
                {"count": 0},
                {"user_roles": ["admin"]},
                None,
                {},
                "validation_error",
            ),
            (
                "upstream_timeout",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(side_effect=asyncio.TimeoutError("read timed out")),
                {},
                "upstream_timeout",
            ),
            (
                "upstream_http_4xx",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(side_effect=_StatusError("Not Found", 404)),
                {},
                "upstream_http_4xx",
            ),
            (
                "upstream_http_5xx",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(side_effect=_StatusError("Bad Gateway", 502)),
                {},
                "upstream_http_5xx",
            ),
            (
                "upstream_httpx_503",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(
                    side_effect=httpx.HTTPStatusError(
                        "Service Unavailable",
                        request=httpx.Request("POST", "https://erp.invalid/tool"),
                        response=httpx.Response(503),
                    )
                ),
                {},
                "upstream_http_5xx",
            ),
            (
                "invalid_connector_response",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(return_value=["not", "a", "dict"]),
                {},
                "invalid_connector_response",
            ),
            (
                "connector_exception",
                "read_report",
                {"count": 1},
                {"user_roles": ["admin"]},
                AsyncMock(side_effect=RuntimeError("unexpected parser crash")),
                {},
                "connector_exception",
            ),
        ]

        for label, tool_name, args, extra_ctx, exec_mock, spec_kwargs, expected_category in cases:
            with self.subTest(case=label):
                self.connector.execute_tool = exec_mock or AsyncMock(return_value={"rows": []})
                self.model.ainvoke.side_effect = [
                    AIMessage(content="", tool_calls=[_tool_call(tool_name, **args)]),
                    AIMessage(content="Fallback answer"),
                ]
                with self.assertLogs("app.framework.graph.engine", level="WARNING") as cm:
                    result = await arun_agent(
                        self._spec(**spec_kwargs),
                        "Uji error",
                        user_context={
                            "request_id": f"req-{label}",
                            "company_id": 3,
                            "authorized_company_ids": [3],
                            **extra_ctx,
                        },
                    )
                entries = _parse_json_logs(cm.records, event="tool_execution")
                self.assertEqual(len(entries), 1, cm.output)
                entry = entries[0]
                self.assertEqual(entry["request_id"], f"req-{label}")
                self.assertEqual(entry["agent_id"], "demo_agent")
                self.assertEqual(entry["tool_name"], tool_name)
                self.assertEqual(entry["effective_company_ids"], [3])
                self.assertEqual(entry["status"], "error")
                self.assertEqual(entry["error_category"], expected_category)
                self.assertGreaterEqual(entry["elapsed_ms"], 0.0)
                self.assertGreater(entry["payload_bytes"], 0)
                self.assertIn(expected_category, result.get("error_categories", []))

    async def test_rag_unavailable_category_and_tool_end_event(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_tool_call("search_knowledge_base", query="SOP refund")]),
            AIMessage(content="Maaf, knowledge base sedang tidak tersedia."),
        ]
        with patch("app.framework.rag.vector_service.search_knowledge", new_callable=AsyncMock,
                   side_effect=ConnectionError("pgvector offline")), \
             self.assertLogs("app.framework.graph.engine", level="WARNING") as cm:
            events = [
                item async for item in astream_agent_events(
                    self._spec(enable_rag=True),
                    "Cari SOP refund",
                    user_context={
                        "request_id": "req-rag-down",
                        "company_id": 3,
                        "authorized_company_ids": [3],
                        "user_roles": ["admin"],
                    },
                )
            ]
        entries = _parse_json_logs(cm.records, event="tool_execution")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["error_category"], "rag_unavailable")
        self.assertEqual(entries[0]["request_id"], "req-rag-down")
        tool_end = [data for name, data in events if name == "tool_end"]
        self.assertEqual(len(tool_end), 1)
        self.assertEqual(tool_end[0]["status"], "error")
        self.assertEqual(tool_end[0]["error_category"], "rag_unavailable")

    async def test_rag_missing_company_grant_classifies_as_permission_denied(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_tool_call("search_knowledge_base", query="SOP refund")]),
            AIMessage(content="Akses tidak tersedia."),
        ]
        with self.assertLogs("app.framework.graph.engine", level="WARNING") as cm:
            await arun_agent(
                self._spec(enable_rag=True),
                "Cari SOP refund",
                user_context={"request_id": "req-rag-403", "company_id": 3, "authorized_company_ids": []},
            )
        entries = _parse_json_logs(cm.records, event="tool_execution")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["error_category"], "permission_denied")

    async def test_logs_never_leak_tokens_service_key_or_pdf_bank_content(self):
        secret_jwt = "eyJhbGciOiJIUzI1NiJ9.SUPER_SECRET_USER_JWT.sig123"
        secret_key = "INTERNAL-SERVICE-KEY-SECRET-999"
        secret_pdf_text = "REKENING KORAN BCA 5120627653 LIM A TJUA SALDO 195312500.00 /tmp/statement_5120627653.pdf"

        self.connector.execute_tool = AsyncMock(
            side_effect=httpx.ReadTimeout(f"timeout token={secret_jwt} key={secret_key} {secret_pdf_text}")
        )
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_tool_call("read_report", count=1, account_note=secret_pdf_text)]),
            AIMessage(content="Gagal mengambil data."),
        ]
        with self.assertLogs("app.framework.graph.engine", level="INFO") as cm:
            await arun_agent(
                self._spec(),
                f"Tolong rekonsil {secret_pdf_text}",
                user_context={
                    "request_id": "req-redact-01",
                    "company_id": 3,
                    "authorized_company_ids": [3],
                    "user_token": secret_jwt,
                    "user_roles": ["admin"],
                    "attachments": [{"file_name": "bca_5120627653.pdf", "file_path": "/tmp/statement_5120627653.pdf"}],
                },
            )
        combined = "\n".join(cm.output)
        for sensitive in (secret_jwt, secret_key, "5120627653", "LIM A TJUA", "/tmp/statement_5120627653.pdf"):
            self.assertNotIn(sensitive, combined)
        entries = _parse_json_logs(cm.records, event="tool_execution")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["error_category"], "upstream_timeout")


class GatewayStructuredLoggingTests(unittest.TestCase):
    def test_chat_and_stream_emit_redacted_structured_logs_on_success_403_and_500(self):
        secret_jwt = "jwt-secret-token-xyz-987654"
        secret_key = "internal-key-secret-xyz-123456"
        secret_bank = "BCA 5120627653 LIM A TJUA MUTASI CR 189053054.72"

        registry = AgentRegistry()
        registry.register(AgentSpec("obs_agent", "Test", allow_unscoped_access=True))

        with patch.object(app.state, "agent_registry", registry, create=True), \
             patch.multiple(settings, INTERNAL_SERVICE_KEY=secret_key, REQUIRE_SERVICE_KEY=True,
                            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False):
            client = TestClient(app)

            # 1. Successful /api/v1/chat
            with patch("app.main.arun_agent", new_callable=AsyncMock, return_value={
                "final_answer": "OK",
                "company_id": 3,
                "company_ids": [3, 4],
                "llm_calls": 1,
                "last_error_category": "upstream_http_5xx",
                "error_categories": ["upstream_http_5xx"],
            }), self.assertLogs("api_main", level="INFO") as cm_ok:
                resp = client.post(
                    "/api/v1/chat",
                    headers={
                        "X-Request-ID": "req-http-ok",
                        "X-Internal-Service-Key": secret_key,
                        "Authorization": f"Bearer {secret_jwt}",
                    },
                    json={"agent_id": "obs_agent", "query": secret_bank, "company_id": 3},
                )
            self.assertEqual(resp.status_code, 200)
            ok_entries = _parse_json_logs(cm_ok.records, event="chat_request")
            self.assertEqual(len(ok_entries), 1)
            self.assertEqual(ok_entries[0]["request_id"], "req-http-ok")
            self.assertEqual(ok_entries[0]["agent_id"], "obs_agent")
            self.assertEqual(ok_entries[0]["effective_company_ids"], [3, 4])
            self.assertEqual(ok_entries[0]["error_category"], "upstream_http_5xx")
            self.assertEqual(ok_entries[0]["status_code"], 200)
            ok_raw = "\n".join(cm_ok.output)
            for sensitive in (secret_jwt, secret_key, "5120627653", "LIM A TJUA"):
                self.assertNotIn(sensitive, ok_raw)

            # 2. Rejected 403 /api/v1/chat
            with self.assertLogs("api_main", level="INFO") as cm_403:
                resp_403 = client.post(
                    "/api/v1/chat",
                    headers={"X-Request-ID": "req-http-403", "Authorization": f"Bearer {secret_jwt}"},
                    json={"agent_id": "obs_agent", "query": secret_bank, "company_id": 3},
                )
            self.assertEqual(resp_403.status_code, 403)
            denied_entries = _parse_json_logs(cm_403.records, event="chat_request")
            self.assertEqual(len(denied_entries), 1)
            self.assertEqual(denied_entries[0]["request_id"], "req-http-403")
            self.assertEqual(denied_entries[0]["error_category"], "permission_denied")
            self.assertEqual(denied_entries[0]["status"], "error")
            self.assertEqual(denied_entries[0]["status_code"], 403)
            for sensitive in (secret_jwt, secret_key, "5120627653", "LIM A TJUA"):
                self.assertNotIn(sensitive, "\n".join(cm_403.output))

            # 3. Unhandled 500 on /api/v1/chat and /api/v1/chat/stream must redact exception text in logs
            boom = RuntimeError(f"leaked bearer={secret_jwt} key={secret_key} bank={secret_bank}")
            with patch("app.main.arun_agent", new_callable=AsyncMock, side_effect=boom), \
                 self.assertLogs("api_main", level="INFO") as cm_500:
                resp_500 = client.post(
                    "/api/v1/chat",
                    headers={
                        "X-Request-ID": "req-http-500",
                        "X-Internal-Service-Key": secret_key,
                        "Authorization": f"Bearer {secret_jwt}",
                    },
                    json={"agent_id": "obs_agent", "query": secret_bank, "company_id": 3},
                )
            self.assertEqual(resp_500.status_code, 500)
            err_entries = _parse_json_logs(cm_500.records, event="chat_request")
            self.assertEqual(len(err_entries), 1)
            self.assertEqual(err_entries[0]["request_id"], "req-http-500")
            self.assertEqual(err_entries[0]["status"], "error")
            self.assertEqual(err_entries[0]["status_code"], 500)
            for sensitive in (secret_jwt, secret_key, "5120627653", "LIM A TJUA"):
                self.assertNotIn(sensitive, "\n".join(cm_500.output))

            async def failing_stream(**kwargs):
                raise boom
                yield "token", {"content": ""}  # pragma: no cover

            with patch("app.main.astream_agent_events", side_effect=failing_stream), \
                 self.assertLogs("api_main", level="INFO") as cm_sse:
                resp_sse = client.post(
                    "/api/v1/chat/stream",
                    headers={
                        "X-Request-ID": "req-sse-500",
                        "X-Internal-Service-Key": secret_key,
                        "Authorization": f"Bearer {secret_jwt}",
                    },
                    json={"agent_id": "obs_agent", "query": secret_bank, "company_id": 3},
                )
            self.assertEqual(resp_sse.status_code, 200)
            self.assertIn("event: error", resp_sse.text)
            sse_entries = _parse_json_logs(cm_sse.records, event="chat_request")
            self.assertEqual(len(sse_entries), 1)
            self.assertEqual(sse_entries[0]["request_id"], "req-sse-500")
            self.assertEqual(sse_entries[0]["transport"], "sse")
            self.assertEqual(sse_entries[0]["status"], "error")
            for sensitive in (secret_jwt, secret_key, "5120627653", "LIM A TJUA"):
                self.assertNotIn(sensitive, "\n".join(cm_sse.output))

    def test_chat_and_stream_emit_non_pii_diagnostic_context_counts(self):
        secret_jwt = "jwt-secret-token-xyz-987654"
        secret_key = "internal-key-secret-xyz-123456"
        secret_filename = "rahasia_bca_5120627653.pdf"

        registry = AgentRegistry()
        registry.register(AgentSpec("obs_agent", "Test", allow_unscoped_access=True))

        body = {
            "agent_id": "obs_agent",
            "query": "cek saldo bank",
            "company_id": 4,
            "user_roles": ["accounting.view_bank", "accounting.view_ledger"],
            "attachments": [{"filename": secret_filename, "file_path": f"/var/media/{secret_filename}", "attachment_id": "a1"}],
            "thread_attachments": [
                {"filename": "prev1.pdf", "file_path": "/var/media/prev1.pdf"},
                {"filename": "prev2.pdf", "file_path": "/var/media/prev2.pdf"},
            ],
        }

        with patch.object(app.state, "agent_registry", registry, create=True), \
             patch.multiple(settings, INTERNAL_SERVICE_KEY=secret_key, REQUIRE_SERVICE_KEY=True,
                            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False):
            client = TestClient(app)
            with patch("app.main.arun_agent", new_callable=AsyncMock, return_value={
                "final_answer": "OK", "company_id": 4, "company_ids": [4], "llm_calls": 0,
            }), self.assertLogs("api_main", level="INFO") as cm_chat:
                resp = client.post(
                    "/api/v1/chat",
                    headers={
                        "X-Request-ID": "req-diag-chat",
                        "X-Internal-Service-Key": secret_key,
                        "Authorization": f"Bearer {secret_jwt}",
                    },
                    json=body,
                )
            self.assertEqual(resp.status_code, 200)
            chat_entries = _parse_json_logs(cm_chat.records, event="chat_request")
            self.assertEqual(chat_entries[0]["service_key_verified"], True)
            self.assertEqual(chat_entries[0]["user_roles_count"], 2)
            self.assertEqual(chat_entries[0]["attachments_count"], 1)
            self.assertEqual(chat_entries[0]["thread_attachments_count"], 2)
            raw_chat_logs = "\n".join(cm_chat.output)
            for sensitive in (secret_filename, "accounting.view_bank", "prev1.pdf"):
                self.assertNotIn(sensitive, raw_chat_logs)

            async def ok_stream(**kwargs):
                yield "complete", {"final_answer": "OK", "company_id": 4, "company_ids": [4]}

            with patch("app.main.astream_agent_events", side_effect=ok_stream), \
                 self.assertLogs("api_main", level="INFO") as cm_sse:
                sse_resp = client.post(
                    "/api/v1/chat/stream",
                    headers={
                        "X-Request-ID": "req-diag-sse",
                        "X-Internal-Service-Key": secret_key,
                        "Authorization": f"Bearer {secret_jwt}",
                    },
                    json=body,
                )
            self.assertEqual(sse_resp.status_code, 200)
            sse_entries = _parse_json_logs(cm_sse.records, event="chat_request")
            self.assertEqual(sse_entries[0]["service_key_verified"], True)
            self.assertEqual(sse_entries[0]["user_roles_count"], 2)
            self.assertEqual(sse_entries[0]["attachments_count"], 1)
            self.assertEqual(sse_entries[0]["thread_attachments_count"], 2)
