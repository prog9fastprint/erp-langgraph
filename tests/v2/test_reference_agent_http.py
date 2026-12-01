"""Reference read-only agent exercised through chat and SSE."""

import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import settings
from app.framework.spec import AgentSpec, PostToolResult, PreflightResult, ToolDefinition
from app.main import app
from tests.v2.test_fastprint_v2_contracts import _parse_sse
from tests.v2.test_reference_agent_litmus import SearchParams, _call


async def check_company(query, context):
    company = context.get("company_id")
    if company not in (context.get("authorized_company_ids") or ()):
        return PreflightResult(allowed=False, status_code=403, detail="Company unavailable")
    return PreflightResult()


async def render_ticket(query, tool, args, result, user_context, session_context):
    return PostToolResult(deterministic_answer=result["text"])


class ReferenceHTTPTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            settings, INTERNAL_SERVICE_KEY="reference-key", REQUIRE_SERVICE_KEY=True,
            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False,
        ))
        self.connector = Mock(
            get_supported_tools=Mock(return_value=["lookup_ticket"]),
            execute_tool=AsyncMock(side_effect=self.read_ticket), aclose=AsyncMock(),
        )
        self.client = self.enterContext(TestClient(app))
        app.state.agent_registry.register(AgentSpec(
            "helpdesk_http", "Answer helpdesk questions.",
            tools=(ToolDefinition(
                "lookup_ticket", "Read a ticket", SearchParams, "helpdesk", required_permission="helpdesk.view_ticket",
            ),),
            connectors={"helpdesk": self.connector},
            preflight_hooks=(check_company,),
            post_tool_hooks=(render_ticket,),
        ))

        def bind(schemas, **kwargs):
            names = {schema["function"]["name"] for schema in schemas}

            async def invoke(messages):
                query = messages[-1].content
                if query.startswith("Ticket "):
                    if "lookup_ticket" not in names:
                        return AIMessage(content="Ticket access unavailable.")
                    return AIMessage(content="", tool_calls=[_call("lookup_ticket", query.removeprefix("Ticket "))])
                history = [msg.content for msg in messages if isinstance(msg, HumanMessage)]
                return AIMessage(content=" | ".join(history))

            return Mock(ainvoke=invoke)

        self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", side_effect=bind))

    async def read_ticket(self, tool, params, context):
        return {"text": f"{params['key']} in company {context['company_id']}"}

    def post(self, path, *, identity, **body):
        token, roles, grants = identity
        headers = {"X-Internal-Service-Key": "reference-key"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return self.client.post(path, headers=headers, json={
            "agent_id": "helpdesk_http", "query": "Ticket IT-10", "company_id": 3,
            "authorized_company_ids": grants, "user_roles": roles, **body,
        })

    def answer(self, path, response):
        self.assertEqual(response.status_code, 200)
        if path.endswith("/stream"):
            return next(data["final_answer"] for event, data in _parse_sse(response.text) if event == "complete")
        return response.json()["final_answer"]

    def test_auth_scope_role_and_read_dispatch_match_on_both_transports(self):
        reader = ("reader", ["helpdesk.view_ticket"], [3])
        limited = ("limited", [], [4])
        for path in ("/api/v1/chat", "/api/v1/chat/stream"):
            with self.subTest(path=path):
                self.connector.execute_tool.reset_mock()
                self.assertEqual(self.post(path, identity=(None, [], [3])).status_code, 401)
                self.assertEqual(self.post(path, identity=reader, agent_id="missing").status_code, 404)
                self.assertEqual(self.post(path, identity=limited).status_code, 403)
                rejected = self.post(path, identity=limited, company_id=4)
                self.assertEqual(self.answer(path, rejected), "Ticket access unavailable.")
                self.connector.execute_tool.assert_not_awaited()

                allowed = self.post(path, identity=reader)
                self.assertEqual(self.answer(path, allowed), "IT-10 in company 3")
                self.connector.execute_tool.assert_awaited_once()
                context = self.connector.execute_tool.await_args.args[2]
                self.assertEqual(context["authorized_company_ids"], [3])
                self.assertEqual(context["company_id"], 3)

    def test_identity_isolates_reused_thread_with_shared_grants(self):
        one = ("one", [], [3])
        two = ("two", [], [3])
        for path in ("/api/v1/chat", "/api/v1/chat/stream"):
            with self.subTest(path=path):
                thread = path
                self.post(path, identity=one, thread_id=thread, query="Private note")
                result = self.post(path, identity=two, thread_id=thread, query="New session")
                self.assertEqual(self.answer(path, result), "New session")
                follow = self.post(path, identity=one, thread_id=thread, query="Follow up")
                self.assertEqual(self.answer(path, follow), "Private note | Follow up")
