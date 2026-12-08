"""Tests for Step 16 provider token/payload telemetry, extended audit benchmark, and tool ranking eval."""

import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from decimal import Decimal
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel

from app.core.config import settings
from app.framework.graph.engine import arun_agent
from app.framework.registry import AgentRegistry
from app.framework.spec import AgentSpec, ToolDefinition
from app.main import app
from scripts.benchmark_v2_audit import AUDIT_TURNS, replay


class QueryParams(BaseModel):
    q: str = "x"


def _call(name: str, call_id: str = "c1", **args):
    return {"name": name, "id": call_id, "args": args}


class TokenAndPayloadTelemetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.connector = Mock(execute_tool=AsyncMock(return_value={"rows": [{"id": 1}]}))
        self.tools = (ToolDefinition("lookup", "Lookup records", QueryParams, "demo"),)
        self.model = Mock(ainvoke=AsyncMock())
        self.enterContext(patch("app.framework.graph.engine.get_bound_chat_model", return_value=self.model))

    def _spec(self) -> AgentSpec:
        return AgentSpec("telemetry_agent", "Help", self.tools, {"demo": self.connector})

    async def test_accumulates_usage_metadata_llm_elapsed_ms_and_tool_payload_bytes(self):
        self.model.ainvoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[_call("lookup", q="first")],
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
            AIMessage(
                content="Selesai.",
                response_metadata={"token_usage": {"prompt_tokens": 200, "completion_tokens": 45, "total_tokens": 245}},
            ),
        ]
        result = await arun_agent(self._spec(), "Cek data", user_context={"request_id": "req-tok-1"})
        self.assertEqual(result["final_answer"], "Selesai.")
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["input_tokens"], 320)
        self.assertEqual(result["output_tokens"], 75)
        self.assertEqual(result["total_tokens"], 395)
        self.assertIsInstance(result["llm_elapsed_ms"], float)
        self.assertGreaterEqual(result["llm_elapsed_ms"], 0.0)
        expected_bytes = len(json.dumps({"rows": [{"id": 1}]}, ensure_ascii=False).encode("utf-8"))
        self.assertEqual(result["payload_bytes"], expected_bytes)

    async def test_emits_warning_log_when_tool_payload_exceeds_32kb_without_leaking_body(self):
        secret_blob = "SENSITIVE_LINE_" + ("X" * 35000)
        self.connector.execute_tool = AsyncMock(return_value={"rows": [{"note": secret_blob}]})
        self.model.ainvoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[_call("lookup", q="big")],
                usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
            ),
            AIMessage(
                content="Ringkasan.",
                usage_metadata={"input_tokens": 500, "output_tokens": 20, "total_tokens": 520},
            ),
        ]
        with self.assertLogs("app.framework.graph.engine", level="WARNING") as cm:
            result = await arun_agent(self._spec(), "Ambil data besar", user_context={"request_id": "req-big-1"})
        self.assertGreater(result["payload_bytes"], 32 * 1024)
        joined = "\n".join(cm.output)
        self.assertNotIn("SENSITIVE_LINE_", joined)
        parsed = []
        for record in cm.records:
            try:
                data = json.loads(record.getMessage())
            except ValueError:
                continue
            if data.get("event") == "tool_payload_large":
                parsed.append(data)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["request_id"], "req-big-1")
        self.assertEqual(parsed[0]["tool_name"], "lookup")
        self.assertGreater(parsed[0]["payload_bytes"], 32 * 1024)

    async def test_model_payload_is_bounded_and_formatter_sees_all_rows(self):
        rows = [{"id": index, "note": "é" * 1000} for index in range(80)]
        payload = {
            "rows": rows, "totals": {"amount": Decimal("1234567.890")},
            "error": "ERP returned a partial result", "status_code": 503,
            "token": "secret-value",
        }
        self.connector.execute_tool.return_value = payload
        from app.framework.spec import PostToolResult
        hook = AsyncMock(return_value=PostToolResult())
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_call("lookup")]), AIMessage(content="Done"),
        ]
        result = await arun_agent(replace(self._spec(), post_tool_hooks=(hook,)), "Cek data")
        prompt = self.model.ainvoke.await_args.args[0]
        content = next(message.content for message in prompt if isinstance(message, ToolMessage))
        compacted = json.loads(content)
        self.assertLessEqual(len(content.encode()), 32768)
        self.assertTrue(compacted["_compaction"]["truncated"])
        self.assertEqual(compacted["totals"], {"amount": "1234567.890"})
        self.assertEqual(compacted["status_code"], 503)
        self.assertEqual(compacted["error"], payload["error"])
        self.assertNotIn("token", compacted)
        self.assertEqual(hook.await_args.args[3]["rows"], rows)
        self.assertEqual(result["llm_payload_bytes"], len(content.encode()))
        self.assertEqual(result["compacted_tools_count"], 1)

    async def test_compaction_preserves_reconciliation_digest(self):
        from app.framework.graph.telemetry import compact_tool_payload

        digest = {"findings": list(range(70)), "detail": "x" * 1200}
        payload = {"llm_digest": digest, "rows": ["y" * 3000] * 40}
        content, _, size, compacted = compact_tool_payload(payload, max_bytes=5000)
        self.assertTrue(compacted)
        self.assertLessEqual(size, 5000)
        self.assertEqual(json.loads(content)["llm_digest"], digest)

    async def test_domain_list_payload_compacts_rows_and_preserves_scope_metadata(self):
        products = [{"sku": f"FP-{idx:04d}", "name": f"Tinta Sublimation {idx} " + ("A" * 160), "qty": idx} for idx in range(200)]
        payload = {
            "company_id": 3,
            "company_ids": [1, 3, 4],
            "scope_label": "Sebagian Cabang (2/3 berhasil)",
            "records_found": 200,
            "company_errors": [{"company_id": 4, "error": "timeout"}],
            "products": products,
        }
        self.connector.execute_tool.return_value = payload
        from app.framework.spec import PostToolResult
        hook = AsyncMock(return_value=PostToolResult())
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_call("lookup")]), AIMessage(content="Ringkasan stok."),
        ]
        result = await arun_agent(replace(self._spec(), post_tool_hooks=(hook,)), "Cek semua produk")
        prompt = self.model.ainvoke.await_args.args[0]
        content = next(message.content for message in prompt if isinstance(message, ToolMessage))
        compacted = json.loads(content)
        self.assertLessEqual(len(content.encode()), 32768)
        self.assertTrue(compacted["_compaction"]["truncated"])
        self.assertIn("products", compacted)
        self.assertGreater(len(compacted["products"]), 0)
        self.assertLess(len(compacted["products"]), len(products))
        self.assertEqual(compacted["company_id"], 3)
        self.assertEqual(compacted["company_ids"], [1, 3, 4])
        self.assertEqual(compacted["company_errors"], [{"company_id": 4, "error": "timeout"}])
        self.assertEqual(compacted["records_found"], 200)
        self.assertEqual(len(hook.await_args.args[3]["products"]), 200)
        self.assertEqual(result["compacted_tools_count"], 1)

    async def test_small_tool_payload_does_not_emit_large_payload_warning(self):
        self.model.ainvoke.side_effect = [
            AIMessage(content="", tool_calls=[_call("lookup", q="small")]),
            AIMessage(content="OK"),
        ]
        with self.assertLogs("app.framework.graph.engine", level="INFO") as cm:
            result = await arun_agent(self._spec(), "Ambil data kecil", user_context={"request_id": "req-small-1"})
        self.assertLessEqual(result["payload_bytes"], 32 * 1024)
        self.assertFalse(any("tool_payload_large" in line for line in cm.output))


class DetailedUsageAndProviderTaggingTests(unittest.IsolatedAsyncioTestCase):
    def test_extract_detailed_token_usage_supports_cached_and_reasoning_tokens(self):
        from app.framework.graph.telemetry import extract_detailed_token_usage

        msg_meta = AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 40,
                "total_tokens": 140,
                "input_token_details": {"cache_read": 60},
                "output_token_details": {"reasoning": 15},
            },
        )
        self.assertEqual(
            extract_detailed_token_usage(msg_meta),
            {
                "input_tokens": 100,
                "output_tokens": 40,
                "cached_input_tokens": 60,
                "reasoning_tokens": 15,
                "total_tokens": 140,
            },
        )

        msg_resp = AIMessage(
            content="ok",
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 20,
                    "total_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 30},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                }
            },
        )
        self.assertEqual(
            extract_detailed_token_usage(msg_resp),
            {
                "input_tokens": 80,
                "output_tokens": 20,
                "cached_input_tokens": 30,
                "reasoning_tokens": 5,
                "total_tokens": 100,
            },
        )

    async def test_circuit_breaker_tags_provider_and_recovers_stream_options_400(self):
        from langchain_core.messages import AIMessageChunk
        from langchain_openai import ChatOpenAI
        from app.services.llm import CircuitBreakerChatOpenAI, clear_unsupported_stream_usage_cache

        clear_unsupported_stream_usage_cache()
        model = CircuitBreakerChatOpenAI(
            model="gemini-2.5-flash",
            api_key="test-key-123456",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            provider_name="gemini:123456",
            stream_usage=True,
        )

        with patch.object(
            ChatOpenAI,
            "ainvoke",
            new_callable=AsyncMock,
            return_value=AIMessage(content="ok", response_metadata={"model_name": "gemini-2.5-flash"}),
        ):
            res = await model.ainvoke("hi")
            self.assertEqual(res.response_metadata.get("provider"), "gemini")

        calls = 0

        async def fake_astream(self_arg, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Error code: 400 - invalid_request_error: stream_options is not supported")
            yield AIMessageChunk(content="hello", response_metadata={"model_name": "gemini-2.5-flash"})

        with patch.object(ChatOpenAI, "astream", new=fake_astream):
            chunks = [chunk async for chunk in model.astream("hi")]

        self.assertEqual(calls, 2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].response_metadata.get("provider"), "gemini")

    def test_gemini_clients_enable_stream_usage(self):
        from app.services.llm import _gemini_clients

        with patch.object(type(settings), "get_gemini_api_keys", return_value=["AIzaTest123456"]):
            clients = _gemini_clients(None, 0.0, False)
        self.assertEqual(len(clients), 1)
        self.assertTrue(clients[0].stream_usage)

    async def test_arun_agent_records_ordered_llm_and_tool_steps_with_fallback(self):
        connector = Mock(execute_tool=AsyncMock(return_value={"rows": [{"id": 1}]}))
        tools = (ToolDefinition("lookup", "Lookup records", QueryParams, "demo", domain="demo"),)
        spec = AgentSpec("step_agent", "Help", tools, {"demo": connector}, provider="openai", model_name="gpt-4.1-mini")
        model = Mock(ainvoke=AsyncMock(side_effect=[
            AIMessage(
                content="",
                tool_calls=[_call("lookup", q="test")],
                usage_metadata={"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
                response_metadata={"provider": "openai", "model_name": "gpt-4.1-mini", "finish_reason": "tool_calls"},
            ),
            AIMessage(
                content="Hasil tersedia.",
                usage_metadata={
                    "input_tokens": 200, "output_tokens": 50, "total_tokens": 250,
                    "input_token_details": {"cache_read": 40},
                },
                response_metadata={"provider": "gemini", "model_name": "gemini-2.5-flash", "finish_reason": "stop"},
            ),
        ]))
        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=model):
            result = await arun_agent(spec, "Cek data")

        usage = result.get("usage_details")
        self.assertIsNotNone(usage)
        self.assertEqual(usage["primary_provider"], "openai")
        self.assertEqual(usage["primary_model"], "gpt-4.1-mini")
        self.assertTrue(usage["fallback_used"])
        self.assertEqual(usage["llm_calls"], 2)
        self.assertEqual(usage["tool_calls_count"], 1)
        self.assertEqual(usage["input_tokens"], 300)
        self.assertEqual(usage["output_tokens"], 75)
        self.assertEqual(usage["cached_input_tokens"], 40)
        self.assertEqual(usage["total_tokens"], 375)
        self.assertEqual([s["step_type"] for s in usage["steps"]], ["llm", "tool", "llm"])
        self.assertFalse(usage["steps"][0]["is_fallback"])
        self.assertEqual(usage["steps"][1]["tool_name"], "lookup")
        self.assertEqual(usage["steps"][1]["tool_domain"], "demo")
        self.assertTrue(usage["steps"][2]["is_fallback"])
        self.assertEqual(usage["steps"][2]["provider"], "gemini")

    async def test_arun_agent_attaches_partial_usage_when_midturn_error_occurs(self):
        tools = (ToolDefinition("lookup", "Lookup records", QueryParams, "demo", domain="demo"),)
        connector = Mock(execute_tool=AsyncMock(return_value={"rows": []}))
        spec = AgentSpec("err_agent", "Help", tools, {"demo": connector}, provider="openai", model_name="gpt-4.1-mini")
        model = Mock(ainvoke=AsyncMock(side_effect=[
            AIMessage(
                content="",
                tool_calls=[_call("lookup", q="fail")],
                usage_metadata={"input_tokens": 90, "output_tokens": 15, "total_tokens": 105},
                response_metadata={"provider": "openai", "model_name": "gpt-4.1-mini"},
            ),
            RuntimeError("upstream boom"),
        ]))
        with patch("app.framework.graph.engine.get_bound_chat_model", return_value=model):
            with self.assertRaises(RuntimeError) as ctx:
                await arun_agent(spec, "Cek gagal")

        partial = getattr(ctx.exception, "_usage_details", None)
        self.assertIsNotNone(partial)
        self.assertEqual(partial["llm_calls"], 1)
        self.assertEqual(partial["input_tokens"], 90)
        self.assertEqual(partial["output_tokens"], 15)
        self.assertEqual(len(partial["steps"]), 2)


class GatewayTokenHeaderTests(unittest.TestCase):
    def test_chat_exposes_non_sensitive_token_headers_and_logs_telemetry(self):
        registry = AgentRegistry()
        registry.register(AgentSpec("tel_agent", "Test", allow_unscoped_access=True))
        with patch.object(app.state, "agent_registry", registry, create=True), \
             patch.multiple(settings, INTERNAL_SERVICE_KEY="tel-key", REQUIRE_SERVICE_KEY=True,
                            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False), \
             patch("app.main.arun_agent", new_callable=AsyncMock, return_value={
                 "final_answer": "OK",
                 "company_id": 3,
                 "llm_calls": 2,
                 "input_tokens": 410,
                 "output_tokens": 88,
                 "total_tokens": 498,
                 "llm_elapsed_ms": 123.45,
                 "payload_bytes": 40960,
                 "llm_payload_bytes": 20480,
                 "compacted_tools_count": 1,
             }), \
             self.assertLogs("api_main", level="INFO") as cm:
            client = TestClient(app)
            resp = client.post(
                "/api/v1/chat",
                headers={
                    "X-Request-ID": "req-hdr-1",
                    "X-Internal-Service-Key": "tel-key",
                    "Authorization": "Bearer jwt-tok",
                },
                json={"agent_id": "tel_agent", "query": "Halo", "company_id": 3},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["X-Orchestrator-LLM-Calls"], "2")
        self.assertEqual(resp.headers["X-Orchestrator-Input-Tokens"], "410")
        self.assertEqual(resp.headers["X-Orchestrator-Output-Tokens"], "88")
        entries = [json.loads(r.getMessage()) for r in cm.records if "chat_request" in r.getMessage()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["input_tokens"], 410)
        self.assertEqual(entries[0]["output_tokens"], 88)
        self.assertEqual(entries[0]["total_tokens"], 498)
        self.assertEqual(entries[0]["payload_bytes"], 40960)
        self.assertEqual(entries[0]["llm_payload_bytes"], 20480)
        self.assertEqual(entries[0]["compacted_tools_count"], 1)

    def test_stream_logs_compacted_payload_telemetry_with_request_id(self):
        registry = AgentRegistry()
        registry.register(AgentSpec("tel_agent", "Test", allow_unscoped_access=True))

        async def fake_stream(**kwargs):
            yield "complete", {
                "final_answer": "OK",
                "company_id": 3,
                "llm_calls": 1,
                "input_tokens": 90,
                "output_tokens": 12,
                "total_tokens": 102,
                "llm_elapsed_ms": 50.0,
                "payload_bytes": 50000,
                "llm_payload_bytes": 18000,
                "compacted_tools_count": 1,
            }

        with patch.object(app.state, "agent_registry", registry, create=True), \
             patch.multiple(settings, INTERNAL_SERVICE_KEY="tel-key", REQUIRE_SERVICE_KEY=True,
                            REQUIRE_USER_TOKEN=True, RATE_LIMIT_ENABLED=False), \
             patch("app.main.astream_agent_events", side_effect=fake_stream), \
             self.assertLogs("api_main", level="INFO") as cm:
            resp = TestClient(app).post(
                "/api/v1/chat/stream",
                headers={
                    "X-Request-ID": "req-sse-1",
                    "X-Internal-Service-Key": "tel-key",
                    "Authorization": "Bearer jwt-tok",
                },
                json={"agent_id": "tel_agent", "query": "Halo", "company_id": 3},
            )
        self.assertEqual(resp.status_code, 200)
        entries = [json.loads(r.getMessage()) for r in cm.records if "chat_request" in r.getMessage()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["request_id"], "req-sse-1")
        self.assertEqual(entries[0]["payload_bytes"], 50000)
        self.assertEqual(entries[0]["llm_payload_bytes"], 18000)
        self.assertEqual(entries[0]["compacted_tools_count"], 1)


class ExtendedBenchmarkTests(unittest.TestCase):
    def test_replay_aggregates_tokens_llm_calls_percentiles_and_scenario_breakdown(self):
        def handler(request):
            return httpx.Response(
                200,
                json={"final_answer": "Jawaban mock"},
                headers={
                    "X-Orchestrator-LLM-Calls": "2",
                    "X-Orchestrator-Input-Tokens": "100",
                    "X-Orchestrator-Output-Tokens": "25",
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            report = replay(client, "http://mock", "v2", {}, [1, 3, 4], ["admin"])

        self.assertEqual(report["llm_calls_total"], 38)
        self.assertEqual(report["llm_calls_avg"], 2.0)
        self.assertEqual(report["input_tokens_total"], 1900)
        self.assertEqual(report["output_tokens_total"], 475)
        self.assertEqual(report["total_tokens_total"], 2375)
        self.assertEqual(report["turns"][0]["input_tokens"], 100)
        self.assertEqual(report["turns"][0]["output_tokens"], 25)
        self.assertEqual(report["turns"][0]["total_tokens"], 125)
        self.assertIn("scenario_breakdown", report)
        breakdown = report["scenario_breakdown"]
        self.assertEqual(sum(item["total"] for item in breakdown.values()), len(AUDIT_TURNS))
        for stats in breakdown.values():
            self.assertIn("p50_ms", stats)
            self.assertIn("p95_ms", stats)
            self.assertIn("llm_calls_total", stats)
            self.assertIn("total_tokens_total", stats)


class ToolRankingEvalTests(unittest.IsolatedAsyncioTestCase):
    async def test_metrics_and_lexical_vs_hybrid_comparison_over_40_tool_catalog(self):
        from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
        from scripts.eval_tool_ranking import (
            EVAL_CASES,
            compare_modes,
            evaluate_ranker,
            recall_at_k,
            reciprocal_rank,
        )

        self.assertEqual(recall_at_k(["a", "b", "c"], ("b", "d"), k=2), 0.5)
        self.assertEqual(reciprocal_rank(["a", "b", "c"], ("b", "c"), k=3), 0.5)
        self.assertEqual(reciprocal_rank(["a", "b"], ("z",), k=2), 0.0)
        self.assertGreaterEqual(len(EVAL_CASES), 20)

        lexical = await evaluate_ranker("lexical", top_k=10)
        self.assertGreater(lexical["catalog_size"], 0)
        self.assertEqual(lexical["catalog_size"], len(BUNDLED_TOOL_DEFINITIONS))
        self.assertEqual(lexical["total_cases"], len(EVAL_CASES))
        self.assertEqual(lexical["recall_at_10"], 1.0)
        self.assertGreaterEqual(lexical["mrr"], 0.90)
        self.assertGreaterEqual(lexical["p95_ms"], lexical["p50_ms"])

        expected_by_query = {case.query: list(case.expected_tools) for case in EVAL_CASES}

        async def ideal_hybrid(query: str, eligible: tuple[str, ...]) -> list[str]:
            allowed = set(eligible)
            return [name for name in expected_by_query.get(query, []) if name in allowed]

        hybrid = await evaluate_ranker("hybrid", rank_tools=ideal_hybrid, top_k=10)
        self.assertEqual(hybrid["recall_at_10"], 1.0)
        self.assertEqual(hybrid["mrr"], 1.0)

        comparison = compare_modes(lexical, hybrid)
        self.assertAlmostEqual(
            comparison["recall_at_k_delta"],
            round(hybrid["recall_at_10"] - lexical["recall_at_10"], 4),
        )
        self.assertIn("mrr_delta", comparison)
        self.assertIn("p50_ms_delta", comparison)
        self.assertIn("p95_ms_delta", comparison)


class ToolRankingEvalCLITests(unittest.TestCase):
    def test_cli_lexical_mode_outputs_valid_json(self):
        from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
        from scripts.eval_tool_ranking import main as eval_main

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = eval_main(["--mode", "lexical", "--compact"])
        self.assertEqual(code, 0)
        cli_report = json.loads(buf.getvalue())
        self.assertGreater(cli_report["catalog_size"], 0)
        self.assertEqual(cli_report["catalog_size"], len(BUNDLED_TOOL_DEFINITIONS))
        self.assertEqual(cli_report["mode"], "lexical")
        self.assertNotIn("cases", cli_report)
