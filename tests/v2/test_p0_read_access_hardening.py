"""Exercise the FastPrint authorization contract on both HTTP transports."""

import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.core.config import settings
from app.main import app
from tests.v2.test_fastprint_v2_contracts import _call, _parse_sse


class FastPrintReadAccessTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            settings, INTERNAL_SERVICE_KEY="matrix-key", REQUIRE_SERVICE_KEY=False,
            REQUIRE_USER_TOKEN=False, RATE_LIMIT_ENABLED=False, DYNAMIC_TOOL_RETRIEVAL_ENABLED=False,
        ))
        self.erp = self.enterContext(patch(
            "app.agents.fastprint_erp.django_client.DjangoCoreClient.execute_tool", new_callable=AsyncMock,
        ))
        self.vector = self.enterContext(patch(
            "app.services.vector_service.VectorService.search_knowledge", new_callable=AsyncMock,
        ))
        self.model = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model"))
        self.model.return_value.ainvoke = AsyncMock(return_value=AIMessage(content="OK"))
        self.client = self.enterContext(TestClient(app))
        self.headers = {"X-Internal-Service-Key": "matrix-key"}

    def test_missing_empty_unverified_or_wrong_company_grants_block_reads(self):
        for endpoint in ("/api/v1/chat", "/api/v1/chat/stream"):
            for label, claims, headers in (
                ("omitted", {}, self.headers),
                ("missing", {"authorized_company_ids": None, "user_roles": None}, self.headers),
                ("empty", {"authorized_company_ids": [], "user_roles": []}, self.headers),
                ("wrong company", {"authorized_company_ids": [4], "user_roles": ["admin"]}, self.headers),
                ("unverified", {"authorized_company_ids": [3], "user_roles": ["admin"]}, {}),
            ):
                with self.subTest(endpoint=endpoint, claims=label):
                    response = self.client.post(
                        endpoint, headers=headers, json={"query": "Cari SOP", "company_id": 3, **claims},
                    )
                    self.assertEqual(response.status_code, 403)

            with self.subTest(endpoint=endpoint, claims="malformed"):
                response = self.client.post(endpoint, headers=self.headers, json={
                    "query": "Cari SOP", "company_id": 1, "authorized_company_ids": [True],
                })
                self.assertEqual(response.status_code, 422)

        self.model.assert_not_called()
        self.vector.assert_not_awaited()
        self.erp.assert_not_awaited()

    def test_pdf_inspection_requires_bank_role_even_with_verified_company(self):
        attachment = {"filename": "statement.pdf", "attachment_id": "fixture", "file_path": "uploads/statement.pdf"}
        self.erp.return_value = {"statement_meta": {"bank_code": "BCA", "saldo_akhir": 0}}
        for endpoint in ("/api/v1/chat", "/api/v1/chat/stream"):
            for roles in (None, [], ["sales.view_orders"], ["accounting.view_bank"]):
                with self.subTest(endpoint=endpoint, roles=roles):
                    self.erp.reset_mock()
                    response = self.client.post(endpoint, headers=self.headers, json={
                        "company_id": 3, "authorized_company_ids": [3],
                        "user_roles": roles, "attachments": [attachment],
                    })
                    self.assertEqual(response.status_code, 200)
                    result = (
                        next(data for event, data in _parse_sse(response.text) if event == "complete")
                        if endpoint.endswith("/stream") else response.json()
                    )
                    if roles == ["accounting.view_bank"]:
                        self.assertTrue(result["needs_clarification"])
                        self.erp.assert_awaited_once()
                        self.assertEqual(self.erp.await_args.kwargs["company_id"], 3)
                    else:
                        self.assertEqual(result["verification_status"], "ERROR")
                        self.erp.assert_not_awaited()
                    self.vector.assert_not_awaited()

    def test_verified_company_can_search_knowledge(self):
        self.vector.return_value = [{"content": "SOP contoh"}]
        for endpoint in ("/api/v1/chat", "/api/v1/chat/stream"):
            with self.subTest(endpoint=endpoint):
                self.vector.reset_mock()
                self.model.return_value.ainvoke.side_effect = [
                    _call("search_knowledge_base", query="SOP"), AIMessage(content="SOP contoh"),
                ]
                response = self.client.post(endpoint, headers=self.headers, json={
                    "query": "Cari SOP", "company_id": 3, "authorized_company_ids": [3], "user_roles": [],
                })
                self.assertEqual(response.status_code, 200)
                self.vector.assert_awaited_once()
                self.assertEqual(self.vector.await_args.kwargs["company_id"], 3)
                self.erp.assert_not_awaited()
