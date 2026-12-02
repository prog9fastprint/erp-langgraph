import ast
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.core.config import settings
from app.framework.registry import AgentRegistry
from app.main import app
from app.framework.graph.engine import arun_agent, astream_agent_events
from app.framework.spec import AgentSpec, PostToolResult, PreflightResult, PreRunResult, ToolDefinition


class Lookup(BaseModel):
    value: int = 1


def call(name, call_id="one", **args):
    return {"name": name, "id": call_id, "args": args}


class FrameworkCoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.connector = Mock(execute_tool=AsyncMock(return_value={"rows": [{"value": 12}], "user_token": "secret"}))
        self.tools = (
            ToolDefinition("lookup", "Read a value", Lookup, "demo"),
            ToolDefinition("change", "Write a value", Lookup, "demo", is_write=True),
        )
        self.model = Mock(ainvoke=AsyncMock())
        self.factory = self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))

    def spec(self, **kwargs):
        return AgentSpec("demo", "Help with reports", self.tools, {"demo": self.connector}, **kwargs)

    async def test_deduplication_loop_guard_and_sse(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("lookup", value=1), call("lookup", "two"), call("change", "three")]),
            AIMessage(content="Done!\n```json:followups\n[{\"label\":\"More\",\"query\":\"More details\"}]\n```"),
        ]
        events = [item async for item in astream_agent_events(self.spec(max_tool_iterations=1), "Read")]
        self.connector.execute_tool.assert_awaited_once_with("lookup", {"value": 1}, {"query": "Read"})
        self.assertEqual(self.factory.call_args.args[0], [])
        names = [name for name, _ in events]
        self.assertEqual(names.count("tool_start"), 1)
        self.assertEqual(names.count("tool_end"), 1)
        self.assertIn("step", names)
        self.assertEqual("".join(data["content"] for name, data in events if name == "token"), "Done!")
        self.assertEqual(events[-1][1]["suggested_followups"][0]["label"], "More")
        tool_messages = self.model.ainvoke.await_args.args[0][3:]
        self.assertEqual(len(tool_messages), 3)
        self.assertNotIn("secret", str(tool_messages))

    async def test_pre_hook_short_circuit(self):
        pre = AsyncMock(return_value=PreRunResult(
            short_circuit_answer="Ready", ui_metadata={"needs_clarification": True},
        ))
        result = await arun_agent(self.spec(pre_run_hooks=(pre,)), "Inspect")
        self.assertEqual(result["final_answer"], "Ready")
        self.assertTrue(result["needs_clarification"])
        self.factory.assert_not_called()

    async def test_hybrid_tool_answer(self):
        self.model.ainvoke.return_value = AIMessage(content="", tool_calls=[call("lookup")])
        hook = AsyncMock(return_value=PostToolResult(deterministic_answer="Value is 12"))
        result = await arun_agent(self.spec(post_tool_hooks=(hook,)), "Value")
        self.assertEqual(result["final_answer"], "Value is 12")
        self.model.ainvoke.assert_awaited_once()

    async def test_failed_approval_prevents_dispatch(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("change")]), AIMessage(content=" "),
        ]
        approval = AsyncMock(return_value=False)
        result = await arun_agent(self.spec(approval_hook=approval), "Change")
        self.assertTrue(result["final_answer"].strip())
        approval.assert_awaited_once()
        self.connector.execute_tool.assert_not_awaited()

    async def test_hydration_and_thread_isolation(self):
        self.model.ainvoke.return_value = AIMessage(content="Response")
        spec = self.spec()
        await arun_agent(spec, "First", thread_id="core-test", user_context={"user_token": "one"},
                         history=[{"role": "user", "content": "Earlier"}])
        await arun_agent(spec, "Follow up", thread_id="core-test", user_context={"user_token": "one"})
        first = self.model.ainvoke.await_args.args[0]
        self.assertEqual([msg.content for msg in first[1:]], ["Earlier", "First", "Response", "Follow up"])
        await arun_agent(spec, "Second user", thread_id="core-test", user_context={"user_token": "two"})
        second = self.model.ainvoke.await_args.args[0]
        self.assertEqual([msg.content for msg in second[1:]], ["Second user"])

    async def test_excluded_tools_and_parallel_valid_beats_empty(self):
        pre = AsyncMock(return_value=PreRunResult(excluded_tools=("lookup",)))
        self.model.ainvoke.return_value = AIMessage(content="Only text")
        await arun_agent(self.spec(pre_run_hooks=(pre,)), "Check")
        self.assertEqual(self.factory.call_args.args[0], [])

        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("lookup", "a", value=1), call("lookup", "b", value=2)]),
            AIMessage(content="Combined"),
        ]
        post = AsyncMock(side_effect=[
            PostToolResult(ui_metadata={"verification_status": "VALID"}),
            PostToolResult(ui_metadata={"verification_status": "EMPTY"}),
        ])
        result = await arun_agent(self.spec(post_tool_hooks=(post,)), "Both")
        self.assertEqual(result["verification_status"], "VALID")

    async def test_followup_sanitizer_supports_context_and_legacy_signatures(self):
        seen_contexts = []

        def context_aware(items, context=None):
            seen_contexts.append(context)
            return items

        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[call("lookup", value=42)]),
            AIMessage(content='OK.\n```json:followups\n[{"label":"Next","query":"Check next"}]\n```'),
        ]
        result = await arun_agent(
            self.spec(sanitize_followups=context_aware),
            "Inspect lookup",
            user_context={"authorized_company_ids": [3, 4], "user_roles": ["viewer"]},
            session_context={"company_id": 3},
        )
        self.assertEqual(result["suggested_followups"], [{"label": "Next", "query": "Check next"}])
        ctx = seen_contexts[0]
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx.query, "Inspect lookup")
        self.assertEqual(ctx.authorized_company_ids, (3, 4))
        self.assertEqual(ctx.active_company_ids, (3,))
        self.assertIn("lookup", ctx.eligible_tools)
        self.assertNotIn("change", ctx.eligible_tools)
        self.assertEqual(ctx.tool_runs[0].tool_name, "lookup")
        self.assertEqual(ctx.tool_runs[0].args, {"value": 42})

        legacy_calls = []

        def legacy(items):
            legacy_calls.append(items)
            return items[:1]

        self.model.ainvoke.side_effect = [
            AIMessage(content='Hi.\n```json:followups\n[{"label":"A","query":"QA"},{"label":"B","query":"QB"}]\n```'),
        ]
        legacy_result = await arun_agent(self.spec(sanitize_followups=legacy), "Hi")
        self.assertEqual(len(legacy_result["suggested_followups"]), 1)
        self.assertEqual(len(legacy_calls), 1)

    async def test_followup_sanitizer_exception_does_not_fail_primary_answer(self):
        def broken_sanitizer(_items, _context=None):
            raise RuntimeError("boom")

        self.model.ainvoke.return_value = AIMessage(
            content='Primary answer.\n```json:followups\n[{"label":"Next","query":"Check next"}]\n```',
        )
        result = await arun_agent(self.spec(sanitize_followups=broken_sanitizer), "Check")
        self.assertEqual(result["final_answer"], "Primary answer.")
        self.assertEqual(result["suggested_followups"], [])

        pre = AsyncMock(return_value=PreRunResult(
            short_circuit_answer="Short circuit",
            ui_metadata={"suggested_followups": [{"label": "One", "query": "Do one"}]},
        ))
        short = await arun_agent(self.spec(pre_run_hooks=(pre,), sanitize_followups=broken_sanitizer), "Pre")
        self.assertEqual(short["final_answer"], "Short circuit")
        self.assertEqual(short["suggested_followups"], [])

    def test_shared_layers_do_not_import_fastprint(self):
        forbidden = ("app.agents", "app.core.branches", "app.services.django_client", "app.schemas.tools", "app.graph")
        root = Path(__file__).resolve().parents[2] / "app"
        paths = [root / "main.py"]
        for layer in ("framework", "services", "schemas", "core", "gateway"):
            layer_dir = root / layer
            self.assertTrue(layer_dir.is_dir(), f"Missing shared layer: app/{layer}")
            paths.extend(layer_dir.rglob("*.py"))
        for path in paths:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in imports:
                    self.assertFalse(any(name == item or name.startswith(f"{item}.") for item in forbidden),
                                     f"{path}:{node.lineno}: {name}")

    def test_gateway_security_and_telemetry_modules_are_extracted(self):
        from app.gateway import security, telemetry

        for fn in (
            "extract_bearer_token",
            "verify_service_key",
            "resolve_and_validate_auth",
            "enforce_chat_rate_limit",
            "build_workflow_kwargs",
            "safe_company_ids",
            "enforce_agent_access_policy",
        ):
            self.assertTrue(callable(getattr(security, fn, None)), fn)
        for fn in ("classify_http_status", "registered_agent_label", "emit_request_log", "build_chat_response"):
            self.assertTrue(callable(getattr(telemetry, fn, None)), fn)
        main_loc = len((Path(__file__).resolve().parents[2] / "app" / "main.py").read_text(encoding="utf-8").splitlines())
        self.assertLess(main_loc, 450)

    def test_legacy_fastprint_shims_are_removed(self):
        root = Path(__file__).resolve().parents[2] / "app"
        for shim in ("services/django_client.py", "schemas/tools.py", "core/branches.py"):
            self.assertFalse((root / shim).exists(), shim)

    def test_fastprint_plugin_does_not_import_legacy_graph(self):
        root = Path(__file__).resolve().parents[2] / "app" / "agents" / "fastprint_erp"
        for path in root.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in imports:
                    self.assertFalse(name == "app.graph" or name.startswith("app.graph."),
                                     f"{path}:{node.lineno}: {name}")

    def test_gateway_does_not_import_fastprint_plugin_directly(self):
        path = Path(__file__).resolve().parents[2] / "app" / "main.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in imports:
                self.assertFalse(
                    name == "app.agents.fastprint_erp" or name.startswith("app.agents.fastprint_erp."),
                    f"{path}:{node.lineno}: {name}",
                )

    def test_ui_metadata_includes_step_15_and_16_telemetry_keys(self):
        from app.framework.context_types import UIMetadata

        expected = {
            "llm_calls", "llm_elapsed_ms", "ttft_ms", "input_tokens", "output_tokens",
            "total_tokens", "payload_bytes", "llm_payload_bytes", "compacted_tools_count",
            "error_categories", "last_error_category",
        }
        self.assertTrue(expected.issubset(UIMetadata.__annotations__.keys()))

    def test_graph_telemetry_module_exports_helpers_and_engine_reexports(self):
        from app.framework.graph import engine, telemetry

        self.assertIs(engine.ERROR_CATEGORIES, telemetry.ERROR_CATEGORIES)
        self.assertIs(engine.classify_tool_error, telemetry.classify_tool_error)


class HTTPPreflightTests(unittest.TestCase):
    def test_chat_and_stream_apply_hooks_in_order_for_any_agent(self):
        async def annotate(query, context):
            return PreflightResult(context_updates={"scope_checked": context["service_key_verified"]})

        async def authorize(query, context):
            if not context["scope_checked"] or query == "Blocked":
                return PreflightResult(allowed=False, status_code=403, detail="Scope unavailable")
            return PreflightResult(context_updates={"scope_check_result": "allowed"})

        async def stream(**kwargs):
            self.assertEqual(kwargs["user_context"]["scope_check_result"], "allowed")
            yield "complete", {"final_answer": "Allowed"}

        registry = AgentRegistry()
        registry.register(AgentSpec("custom", "Test", preflight_hooks=(annotate, authorize)))
        with patch.object(app.state, "agent_registry", registry, create=True), \
             patch.multiple(settings, INTERNAL_SERVICE_KEY="test-key", RATE_LIMIT_ENABLED=False), \
             patch("app.main.arun_agent", new_callable=AsyncMock, return_value={"final_answer": "Allowed"}) as run, \
             patch("app.main.astream_agent_events", side_effect=stream) as stream_run:
            client = TestClient(app, headers={"X-Internal-Service-Key": "test-key"})
            for path in ("/api/v1/chat", "/api/v1/chat/stream"):
                with self.subTest(path=path):
                    blocked = client.post(path, json={"agent_id": "custom", "query": "Blocked"})
                    self.assertEqual(blocked.status_code, 403)
                    self.assertEqual(blocked.json()["detail"], "Scope unavailable")
            run.assert_not_awaited()
            stream_run.assert_not_called()

            chat = client.post("/api/v1/chat", json={"agent_id": "custom", "query": "Allowed"})
            self.assertEqual(chat.status_code, 200)
            self.assertEqual(run.await_args.kwargs["user_context"]["scope_check_result"], "allowed")

            events = client.post("/api/v1/chat/stream", json={"agent_id": "custom", "query": "Allowed"})
            self.assertEqual(events.status_code, 200)
            self.assertIn("event: complete", events.text)
            stream_run.assert_called_once()


    def test_default_company_scope_and_agent_roles_on_chat_and_stream(self):
        async def stream(**kwargs):
            yield "complete", {"final_answer": "Allowed"}

        registry = AgentRegistry()
        registry.register(AgentSpec("scoped", "Test"))
        registry.register(AgentSpec("roles", "Test", required_roles=("hr.view_policy",)))
        registry.register(AgentSpec("public", "Test", allow_unscoped_access=True))
        valid = {"company_id": 3, "authorized_company_ids": [3]}
        matrix = (
            ("scoped", False, valid, 403),
            ("scoped", True, {"company_id": 3}, 403),
            ("scoped", True, {**valid, "authorized_company_ids": [4]}, 403),
            ("scoped", True, {**valid, "company_ids": [3, 4]}, 403),
            ("scoped", True, {**valid, "company_ids": [3, 0]}, 403),
            ("scoped", True, {**valid, "company_ids": [3, 4], "authorized_company_ids": [3, 4]}, 200),
            ("scoped", True, valid, 200),
            ("scoped", True, {"company_ids": [3, 4], "authorized_company_ids": [3, 4]}, 200),
            ("roles", False, {**valid, "user_roles": ["admin"]}, 403),
            ("roles", True, valid, 403),
            ("roles", True, {**valid, "user_roles": ["hr.other"]}, 403),
            ("roles", True, {**valid, "user_roles": ["hr.view_policy"]}, 200),
            ("roles", True, {**valid, "user_roles": ["admin"]}, 200),
            ("roles", True, {"company_id": 3, "user_roles": ["admin"]}, 403),
            ("public", False, {}, 200),
        )
        with (
            patch.object(app.state, "agent_registry", registry, create=True),
            patch.multiple(settings, INTERNAL_SERVICE_KEY="test-key", REQUIRE_SERVICE_KEY=False,
                           REQUIRE_USER_TOKEN=False, RATE_LIMIT_ENABLED=False),
            patch("app.main.arun_agent", new_callable=AsyncMock, return_value={"final_answer": "Allowed"}),
            patch("app.main.astream_agent_events", side_effect=stream),
        ):
            client = TestClient(app)
            for path in ("/api/v1/chat", "/api/v1/chat/stream"):
                for agent, verified, payload, expected in matrix:
                    with self.subTest(path=path, agent=agent, verified=verified, payload=payload):
                        response = client.post(
                            path,
                            headers={"X-Internal-Service-Key": "test-key"} if verified else {},
                            json={"agent_id": agent, "query": "Check", **payload},
                        )
                        self.assertEqual(response.status_code, expected, response.text)

    def test_required_roles_reject_blank_names(self):
        with self.assertRaises(ValueError):
            AgentSpec("roles", "Test", required_roles=(" ",))

    def test_unscoped_access_requires_a_boolean(self):
        with self.assertRaises(ValueError):
            AgentSpec("public", "Test", allow_unscoped_access="false")

    def test_list_only_scope_passes_an_authorized_primary_company(self):
        registry = AgentRegistry()
        registry.register(AgentSpec("scoped", "Test"))
        with (
            patch.object(app.state, "agent_registry", registry, create=True),
            patch.multiple(settings, INTERNAL_SERVICE_KEY="test-key", REQUIRE_SERVICE_KEY=False,
                           REQUIRE_USER_TOKEN=False, RATE_LIMIT_ENABLED=False),
            patch("app.main.arun_agent", new_callable=AsyncMock, return_value={"final_answer": "Allowed"}) as run,
        ):
            response = TestClient(app).post(
                "/api/v1/chat", headers={"X-Internal-Service-Key": "test-key"},
                json={"agent_id": "scoped", "query": "Check", "company_ids": [3, 4], "authorized_company_ids": [3, 4]},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(run.await_args.kwargs["user_context"]["company_id"], 3)
