"""Check Prometheus exposition and the gateway's scrape trust boundary."""

import logging
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.framework.graph import telemetry
from app.framework.registry import AgentRegistry
from app.framework.spec import AgentSpec
from app.main import app


class MetricsEndpointTests(unittest.TestCase):
    def test_protected_exposition_counts_requests_tokens_ttft_and_compactions(self):
        from app.core.metrics import MetricsRegistry

        metrics = MetricsRegistry()
        agents = AgentRegistry()
        agents.register(AgentSpec("demo", "Help", allow_unscoped_access=True))
        headers = {"X-Internal-Service-Key": "fixture-secret-key", "X-Request-ID": "private-correlation"}
        with (
            patch.object(app.state, "agent_registry", agents, create=True),
            patch.multiple(settings, REQUIRE_SERVICE_KEY=True, REQUIRE_USER_TOKEN=False,
                           INTERNAL_SERVICE_KEY="fixture-secret-key", RATE_LIMIT_ENABLED=False),
            patch("app.main.metrics", metrics),
            patch.object(telemetry, "metrics", metrics),
            patch("app.main.arun_agent", new_callable=AsyncMock, return_value={
                "final_answer": "Done", "llm_calls": 2, "input_tokens": 15, "output_tokens": 4,
                "ttft_ms": 123.0, "company_id": 88,
            }),
        ):
            client = TestClient(app)
            self.assertEqual(client.get("/metrics").status_code, 403)
            self.assertEqual(client.get("/metrics", headers={"X-Internal-Service-Key": "wrong"}).status_code, 403)
            response = client.post("/api/v1/chat", headers=headers, json={"agent_id": "demo", "query": "Check"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["X-Orchestrator-TTFT-Ms"], "123.00")
            response = client.post(
                "/api/v1/chat", headers=headers, json={"agent_id": "private-user-name", "query": "Check"},
            )
            self.assertEqual(response.status_code, 404)
            telemetry.emit_tool_log(
                logging.getLogger(__name__), request_id="private-correlation", agent_id="demo", tool_name="lookup",
                effective_companies=[88], elapsed_ms=100.0, payload_bytes=40000, compacted_bytes=10000,
                compacted=True, records_found=20, error_category=None, status="success",
            )
            scrape = client.get("/metrics", headers=headers)
        self.assertEqual(scrape.status_code, 200)
        self.assertEqual(scrape.headers["content-type"], "text/plain; version=0.0.4; charset=utf-8")
        body = scrape.text
        for sample in (
            '# HELP erp_orchestrator_requests_total',
            '# TYPE erp_orchestrator_request_duration_seconds histogram',
            'erp_orchestrator_requests_total{agent_id="demo",transport="chat",status="success",status_code="200"} 1',
            'erp_orchestrator_requests_total{agent_id="unknown",transport="chat",status="error",status_code="404"} 1',
            'erp_orchestrator_llm_calls_total{agent_id="demo"} 2',
            'erp_orchestrator_llm_tokens_total{agent_id="demo",direction="input"} 15',
            'erp_orchestrator_llm_tokens_total{agent_id="demo",direction="output"} 4',
            'erp_orchestrator_llm_ttft_seconds_bucket{agent_id="demo",le="0.1"} 0',
            'erp_orchestrator_llm_ttft_seconds_bucket{agent_id="demo",le="+Inf"} 1',
            'erp_orchestrator_llm_ttft_seconds_count{agent_id="demo"} 1',
            'erp_orchestrator_llm_ttft_seconds_sum{agent_id="demo"} 0.123',
            'erp_orchestrator_tool_executions_total{agent_id="demo",tool_name="lookup",status="success",error_category="none"} 1',
            'erp_orchestrator_tool_duration_seconds_count{agent_id="demo",tool_name="lookup"} 1',
            'erp_orchestrator_tool_payload_compactions_total{agent_id="demo",tool_name="lookup"} 1',
            'erp_orchestrator_tool_payload_bytes_saved_total{agent_id="demo",tool_name="lookup"} 30000',
        ):
            self.assertIn(sample, body)
        for value in ("fixture-secret-key", "private-correlation", "private-user-name", "company_id", "user_id"):
            self.assertNotIn(value, body)

    def test_negative_counter_deltas_never_decrement_prometheus_counters(self):
        from app.core.metrics import MetricsRegistry

        registry = MetricsRegistry()
        registry.record_request(
            "demo", "chat", "success", 200, 100.0,
            llm_calls=2, input_tokens=10, output_tokens=5, ttft_ms=None,
        )
        registry.record_request(
            "demo", "chat", "success", 200, 100.0,
            llm_calls=-3, input_tokens=-20, output_tokens=-8, ttft_ms=None,
        )
        registry.record_tool(
            "demo", "lookup", "success", "none", 50.0,
            payload_bytes=500, compacted_bytes=100, compacted=True,
        )
        registry.record_tool(
            "demo", "lookup", "success", "none", 50.0,
            payload_bytes=100, compacted_bytes=500, compacted=True,
        )
        body = registry.render()
        self.assertIn('erp_orchestrator_llm_calls_total{agent_id="demo"} 2', body)
        self.assertIn('erp_orchestrator_llm_tokens_total{agent_id="demo",direction="input"} 10', body)
        self.assertIn('erp_orchestrator_llm_tokens_total{agent_id="demo",direction="output"} 5', body)
        self.assertIn('erp_orchestrator_tool_payload_bytes_saved_total{agent_id="demo",tool_name="lookup"} 400', body)
