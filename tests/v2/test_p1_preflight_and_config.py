"""Verify agent composition and effective configuration through the HTTP APIs."""

import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.fastprint_erp.agent import build_fastprint_agent
from app.core.config import settings
from app.main import app
from tests.v2.test_fastprint_v2_contracts import _parse_sse


class AgentCompositionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            settings, INTERNAL_SERVICE_KEY="composition-key", REQUIRE_SERVICE_KEY=True,
            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False, DYNAMIC_TOOL_RETRIEVAL_ENABLED=False,
            V2_AGENT_PROVIDER="openai", OPENAI_API_KEY="test-provider-key",
        ))
        self.model = Mock(ainvoke=AsyncMock(return_value=AIMessage(content="OK")))
        self.bound = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))
        self.headers = {"X-Internal-Service-Key": "composition-key", "Authorization": "Bearer test-user"}

    def chat(self, client, path="/api/v1/chat", **overrides):
        return client.post(path, headers=self.headers, json={
            "query": "Halo", "company_id": 3, "authorized_company_ids": [3, 4], "user_roles": [], **overrides,
        })

    def test_catalog_and_readiness_use_effective_rag_configuration(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), patch.object(settings, "ENABLE_RAG", enabled), TestClient(app) as client:
                for path in ("/api/v1/chat", "/api/v1/chat/stream"):
                    with self.subTest(path=path):
                        # The registry is composed at startup. A later settings change
                        # cannot claim a tool is enabled or disabled in an existing spec.
                        with patch.object(settings, "ENABLE_RAG", not enabled):
                            response = self.chat(client, path, query="Cari SOP prosedur dan kebijakan")
                            ready = client.get("/health/ready")
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(ready.status_code, 200)
                        names = [schema["function"]["name"] for schema in self.bound.call_args.args[0]]
                        self.assertEqual("search_knowledge_base" in names, enabled)
                        self.assertEqual(ready.json()["checks"]["rag_enabled"], enabled)
                        self.assertEqual(ready.json()["checks"]["agents_registered"], ["fastprint_erp"])

    def test_two_agent_ids_enforce_scope_and_keep_their_own_sticky_branch(self):
        with TestClient(app) as client:
            registry = app.state.agent_registry
            registry.register(replace(build_fastprint_agent(), agent_id="fastprint_erp_two"))
            for agent in registry.list_agents():
                for path, suffix in (("/api/v1/chat", "plain"), ("/api/v1/chat/stream", "stream")):
                    with self.subTest(agent=agent, path=path):
                        denied = self.chat(client, path, agent_id=agent, query="Cek Jakarta")
                        self.assertEqual(denied.status_code, 403)
                        thread = f"sticky-{suffix}"
                        first = self.chat(client, path, agent_id=agent, query="Cek Main Store", thread_id=thread)
                        self.assertEqual(first.status_code, 200)
                        follow = self.chat(client, path, agent_id=agent, query="Bagaimana sekarang?", thread_id=thread)
                        self.assertEqual(follow.status_code, 200)
                        payload = (
                            next(data for event, data in _parse_sse(follow.text) if event == "complete")
                            if path.endswith("/stream") else follow.json()
                        )
                        self.assertEqual(payload["resolved_company_id"], 4)

    def test_explicit_rag_override(self):
        with patch.object(settings, "ENABLE_RAG", False), TestClient(app) as client:
            override = replace(build_fastprint_agent(enable_rag=True), agent_id="rag_override")
            app.state.agent_registry.register(override)
            self.assertTrue(client.get("/health/ready").json()["checks"]["rag_enabled"])
