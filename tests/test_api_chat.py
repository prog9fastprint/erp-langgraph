"""
Unit tests for FastAPI Chat Endpoint (/api/v1/chat) and Chat Schemas (R1).
Validates ChatRequest and ChatResponse models, V2 parameter propagation,
validation error handling (422), error state propagation, and 500 error handling.
"""
from enum import Enum
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import settings
from app.main import ChatRequest, ChatResponse, app


class DummyVerificationEnum(str, Enum):
    """Enum simulating verification status object."""
    VALID = "VALID"
    EMPTY = "EMPTY"
    ERROR = "ERROR"


class TestChatSchemas(unittest.TestCase):
    """Test suite for ChatRequest and ChatResponse Pydantic schemas."""

    def test_chat_request_defaults(self):
        req = ChatRequest(query="Cek saldo kas")
        self.assertEqual(req.query, "Cek saldo kas")
        self.assertEqual(req.company_id, 1)
        self.assertIsNone(req.user_token)
        self.assertIsNone(req.thread_id)

    def test_chat_request_explicit_fields(self):
        req = ChatRequest(
            query="Cek stok kertas A4",
            company_id=3,
            user_token="jwt_secret_token",
            thread_id="thread_session_789",
        )
        self.assertEqual(req.query, "Cek stok kertas A4")
        self.assertEqual(req.company_id, 3)
        self.assertEqual(req.user_token, "jwt_secret_token")
        self.assertEqual(req.thread_id, "thread_session_789")

    def test_chat_request_empty_query_fails_validation(self):
        with self.assertRaises(ValidationError):
            ChatRequest(query="")

    def test_chat_request_whitespace_query_fails_validation(self):
        with self.assertRaises(ValidationError):
            ChatRequest(query="    ")

    def test_chat_request_extra_fields_ignored(self):
        req = ChatRequest(query="Halo", unknown_field="ignored")
        self.assertEqual(req.query, "Halo")
        self.assertFalse(hasattr(req, "unknown_field"))

    def test_chat_response_serialization(self):
        resp = ChatResponse(
            final_answer="Total stok: 50 unit",
            detected_domain="inventory",
            verification_status="VALID",
            error_message=None,
        )
        data = resp.model_dump()
        self.assertEqual(data["final_answer"], "Total stok: 50 unit")
        self.assertEqual(data["detected_domain"], "inventory")
        self.assertEqual(data["verification_status"], "VALID")
        self.assertIsNone(data["error_message"])

    def test_chat_response_defaults(self):
        resp = ChatResponse()
        self.assertIsNone(resp.final_answer)
        self.assertIsNone(resp.detected_domain)
        self.assertIsNone(resp.verification_status)
        self.assertIsNone(resp.error_message)
        self.assertFalse(resp.needs_clarification)
        self.assertIsNone(resp.query_mode)


class TestChatEndpoint(unittest.TestCase):
    """Test suite for FastAPI POST /api/v1/chat endpoint (Framework V2)."""

    def setUp(self):
        self.enterContext(patch.object(settings, "INTERNAL_SERVICE_KEY", "api-test-key"))
        self.client = TestClient(app, headers={"X-Internal-Service-Key": "api-test-key"})

    def post_chat(self, *, json):
        return self.client.post("/api/v1/chat", json={
            "authorized_company_ids": [json.get("company_id", 1)], **json,
        })

    def test_health_check_endpoint(self):
        with patch.dict("os.environ", {"APP_GIT_SHA": "private-value"}):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy", "revision": "unknown"})

        with patch.dict("os.environ", {"APP_GIT_SHA": "a" * 40}):
            deployed = self.client.get("/health")
        self.assertEqual(deployed.json()["revision"], "a" * 40)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_success(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Saldo kas PT FastPrint per 31 Desember adalah Rp 25.000.000",
            "detected_domain": "accounting",
            "verification_status": "VALID",
            "error_message": None,
            "llm_calls": 2,
        }

        response = self.post_chat(
            json={"query": "Berapa saldo kas bulan ini?"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("X-Orchestrator-LLM-Calls"), "2")
        data = response.json()
        self.assertEqual(data["final_answer"], "Saldo kas PT FastPrint per 31 Desember adalah Rp 25.000.000")
        self.assertEqual(data["detected_domain"], "accounting")
        self.assertEqual(data["verification_status"], "VALID")
        self.assertIsNone(data["error_message"])

        kwargs = mock_agent.await_args.kwargs
        self.assertEqual(kwargs["query"], "Berapa saldo kas bulan ini?")
        self.assertEqual(kwargs["spec"].agent_id, "fastprint_erp")
        self.assertEqual(kwargs["user_context"]["company_id"], 1)
        self.assertFalse(kwargs["user_context"]["company_id_explicit"])
        self.assertTrue(kwargs["user_context"]["service_key_verified"])
        self.assertIsNone(kwargs["thread_id"])

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_returns_suggested_followups(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Stok barang tersedia 120 pcs",
            "detected_domain": "inventory",
            "verification_status": "VALID",
            "error_message": None,
            "suggested_followups": [
                {"label": "Riwayat Mutasi", "query": "Cek riwayat kartu stok", "icon": "fa-clock"}
            ],
        }

        response = self.post_chat(json={"query": "Cek stok SKU-8889"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data["suggested_followups"]), 1)
        self.assertEqual(data["suggested_followups"][0]["label"], "Riwayat Mutasi")

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_parameter_forwarding(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Stok barang tersedia 120 pcs",
            "detected_domain": "inventory",
            "verification_status": "VALID",
            "error_message": None,
        }

        payload = {
            "query": "Cek stok SKU-8889 di gudang utama",
            "company_id": 2,
            "user_token": "bearer_jwt_auth_xyz",
            "thread_id": "thread_custom_abc_456",
        }
        response = self.post_chat(json=payload)

        self.assertEqual(response.status_code, 200)
        kwargs = mock_agent.await_args.kwargs
        self.assertEqual(kwargs["query"], "Cek stok SKU-8889 di gudang utama")
        self.assertEqual(kwargs["user_context"]["user_token"], "bearer_jwt_auth_xyz")
        self.assertEqual(kwargs["user_context"]["company_id"], 2)
        self.assertTrue(kwargs["user_context"]["company_id_explicit"])
        self.assertEqual(kwargs["thread_id"], "thread_custom_abc_456")

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_history_parameter_forwarding(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Stok barang tersedia",
            "detected_domain": "inventory",
            "verification_status": "VALID",
            "error_message": None,
        }
        history = [
            {"role": "user", "content": "cek stok tinta"},
            {"role": "assistant", "content": "Tinta ready 100 unit"},
        ]
        payload = {
            "query": "coba cek lagi",
            "company_id": 1,
            "user_token": "tok-history-1",
            "thread_id": "thread_hydrated_123",
            "history": history,
        }
        response = self.post_chat(json=payload)
        self.assertEqual(response.status_code, 200)

        call_kwargs = mock_agent.await_args.kwargs
        self.assertEqual(call_kwargs["query"], "coba cek lagi")
        self.assertEqual(call_kwargs["thread_id"], "thread_hydrated_123")
        self.assertEqual(len(call_kwargs["history"]), 2)

    def test_chat_empty_query_validation_422(self):
        response = self.post_chat(json={"query": ""})
        self.assertEqual(response.status_code, 422)

    def test_chat_whitespace_query_validation_422(self):
        response = self.post_chat(json={"query": "    \t\n  "})
        self.assertEqual(response.status_code, 422)

    def test_chat_missing_query_validation_422(self):
        response = self.post_chat(json={})
        self.assertEqual(response.status_code, 422)

    def test_chat_invalid_company_id_type_422(self):
        response = self.post_chat(
            json={"query": "cek stok", "company_id": "invalid_company", "authorized_company_ids": [1]},
        )
        self.assertEqual(response.status_code, 422)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_workflow_error_state(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Terjadi kendala autentikasi ke server ERP.",
            "detected_domain": "accounting",
            "verification_status": "ERROR",
            "error_message": "Sesi token JWT kadaluarsa (HTTP 401)",
        }

        response = self.post_chat(json={"query": "Tampilkan jurnal penyesuaian"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["verification_status"], "ERROR")
        self.assertEqual(data["error_message"], "Sesi token JWT kadaluarsa (HTTP 401)")
        self.assertIn("Terjadi kendala", data["final_answer"])

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_workflow_enum_verification_status(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Valid response",
            "detected_domain": "inventory",
            "verification_status": DummyVerificationEnum.VALID,
            "error_message": None,
        }

        response = self.post_chat(json={"query": "Stok barang A"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["verification_status"], "VALID")

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_workflow_internal_server_error_500(self, mock_agent):
        mock_agent.side_effect = RuntimeError("OpenAI API connection timeout")

        response = self.post_chat(json={"query": "Berapa piutang dagang?"})
        self.assertEqual(response.status_code, 500)
        data = response.json()
        self.assertIn("Chat workflow failed", data["detail"])
        self.assertIn("OpenAI API connection timeout", data["detail"])

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_multi_turn_thread_propagation(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Jawaban multi-turn",
            "detected_domain": "general",
            "verification_status": "VALID",
            "error_message": None,
        }

        thread_id = "conversation_session_999"
        res1 = self.post_chat(
            json={"query": "Siapa nama CEO FastPrint?", "thread_id": thread_id, "user_token": "tok-1"},
        )
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(mock_agent.await_args.kwargs["thread_id"], thread_id)

        res2 = self.post_chat(
            json={"query": "Dimana kantor cabangnya?", "thread_id": thread_id, "user_token": "tok-1"},
        )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(mock_agent.await_args.kwargs["thread_id"], thread_id)

        # Unauthenticated requests do not share thread_id checkpoints across callers
        res_anon = self.post_chat(
            json={"query": "Halo anon", "thread_id": thread_id},
        )
        self.assertEqual(res_anon.status_code, 200)
        self.assertIsNone(mock_agent.await_args.kwargs["thread_id"])

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_chat_returns_clarification_contract_with_chips(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Apakah Anda ingin mengecek pesanan penjualan ERP atau order marketplace?",
            "detected_domain": "clarification",
            "query_mode": "clarification",
            "verification_status": "CLARIFICATION",
            "needs_clarification": True,
            "error_message": None,
            "suggested_followups": [
                {"label": "Sales Order ERP", "query": "Cek daftar sales order minggu ini", "icon": "fa-file-invoice"},
                {"label": "Order Marketplace", "query": "Cek daftar order marketplace minggu ini", "icon": "fa-store"},
            ],
        }

        response = self.post_chat(json={"query": "cek order minggu ini"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["needs_clarification"])
        self.assertEqual(data["query_mode"], "clarification")
        self.assertEqual(data["verification_status"], "CLARIFICATION")
        self.assertEqual(len(data["suggested_followups"]), 2)
        self.assertEqual(data["suggested_followups"][0]["label"], "Sales Order ERP")


if __name__ == "__main__":
    unittest.main()
