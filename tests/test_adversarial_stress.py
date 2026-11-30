"""
Empirical Adversarial Stress Testing Suite for FastPrint ERP AI Orchestrator (Framework V2).
Stress-tests:
1. POST /api/v1/chat endpoint: high concurrency (50+ requests), malformed payloads, injection, thread isolation.
2. fetch_free_models_catalog in llm.py: event loop non-blocking verification, concurrent race stress.
"""
import asyncio
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import HTTPException

from app.core.config import settings
from app.main import app
from app.services.llm import (
    afetch_free_models_catalog,
    fetch_free_models_catalog,
)
import app.services.llm as llm_module


class TestApiChatAdversarial(unittest.IsolatedAsyncioTestCase):
    """Adversarial stress testing for POST /api/v1/chat endpoint."""

    async def asyncSetUp(self):
        self.transport = httpx.ASGITransport(app=app)
        self.enterContext(patch.object(settings, "INTERNAL_SERVICE_KEY", "stress-test-key"))
        self.client = httpx.AsyncClient(
            transport=self.transport, base_url="http://testserver",
            headers={"X-Internal-Service-Key": "stress-test-key"},
        )

    async def post_chat(self, *, json):
        return await self.client.post("/api/v1/chat", json={
            "authorized_company_ids": [json.get("company_id", 1)], **json,
        })

    async def asyncTearDown(self):
        await self.client.aclose()

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    async def test_concurrent_chat_flood_50_requests_thread_isolation(self, mock_agent):
        """50 concurrent chat requests verify thread isolation and zero cross-talk."""
        async def mock_arun_impl(spec, query, user_context=None, thread_id=None, **kwargs):
            await asyncio.sleep(0.01)
            company_id = (user_context or {}).get("company_id")
            return {
                "final_answer": f"Answer for query '{query}' in company {company_id}",
                "detected_domain": "inventory",
                "verification_status": "VALID",
                "error_message": None,
            }

        mock_agent.side_effect = mock_arun_impl

        async def send_request(idx: int):
            payload = {
                "query": f"Cek stok produk #{idx}",
                "company_id": (idx % 5) + 1,
                "user_token": f"jwt_token_worker_{idx}",
                "thread_id": f"session_thread_{idx}",
            }
            resp = await self.post_chat(json=payload)
            return idx, resp

        results = await asyncio.gather(*[send_request(i) for i in range(50)])
        self.assertEqual(len(results), 50)
        for idx, resp in results:
            self.assertEqual(resp.status_code, 200, f"Request {idx} failed with status {resp.status_code}")
            data = resp.json()
            expected_company = (idx % 5) + 1
            expected_answer = f"Answer for query 'Cek stok produk #{idx}' in company {expected_company}"
            self.assertEqual(data["final_answer"], expected_answer, f"Cross-talk detected on task {idx}!")
            self.assertEqual(data["verification_status"], "VALID")
            self.assertIsNone(data["error_message"])

        self.assertEqual(mock_agent.await_count, 50)

    async def test_invalid_payloads_422(self):
        invalid_payloads = [
            {"query": ""},
            {"query": "   \n\t  "},
            {"query": None},
            {},
            {"company_id": 1},
            {"query": "valid query", "company_id": "not_an_int"},
            {"query": "valid query", "company_id": [1, 2, 3]},
            {"query": "valid query", "company_id": {"nested": "obj"}},
            {"query": "valid query", "company_id": 3.14159},
        ]
        for payload in invalid_payloads:
            resp = await self.post_chat(json=payload)
            self.assertEqual(
                resp.status_code,
                422,
                f"Payload {payload} was expected to return 422, got {resp.status_code}: {resp.text}",
            )

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    async def test_extreme_payloads_huge_query(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Large query handled",
            "detected_domain": "general",
            "verification_status": "VALID",
        }

        huge_query = "Halo FastPrint " * 7000
        resp = await self.post_chat(json={"query": huge_query})
        self.assertEqual(resp.status_code, 422)
        mock_agent.assert_not_awaited()

        max_valid_query = "a" * 4000
        resp_ok = await self.post_chat(json={"query": max_valid_query})
        self.assertEqual(resp_ok.status_code, 200)
        self.assertEqual(resp_ok.json()["final_answer"], "Large query handled")
        mock_agent.assert_awaited_once()

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    async def test_special_characters_and_injections(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "Sanitized response",
            "detected_domain": "accounting",
            "verification_status": "VALID",
        }
        adversarial_queries = [
            "'; DROP TABLE account_move; --",
            "<script>alert('xss')</script>",
            "{{ 7 * 7 }} ${7*7}",
            "Tagihan vendor 📦🚀🔥 \u200b\ufeff",
            "SELECT * FROM res_partner WHERE name = 'CV Maju'",
        ]
        for q in adversarial_queries:
            resp = await self.post_chat(json={"query": q, "thread_id": "injection_test"})
            self.assertEqual(resp.status_code, 200, f"Query '{q}' caused status {resp.status_code}")
            self.assertEqual(resp.json()["final_answer"], "Sanitized response")

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    async def test_extra_fields_ignored(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "OK",
            "detected_domain": "general",
            "verification_status": "VALID",
        }
        resp = await self.post_chat(
            json={
                "query": "Cek saldo",
                "unexpected_field": "exploit_attempt",
                "admin_flag": True,
                "nested": {"deep": "value"},
            },
        )
        self.assertEqual(resp.status_code, 200)
        kwargs = mock_agent.await_args.kwargs
        self.assertEqual(kwargs["query"], "Cek saldo")
        self.assertEqual(kwargs["user_context"]["company_id"], 1)
        self.assertNotIn("unexpected_field", kwargs["user_context"])
        self.assertNotIn("admin_flag", kwargs["user_context"])

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    async def test_workflow_500_exception_handling(self, mock_agent):
        mock_agent.side_effect = RuntimeError("PostgreSQL connection refused on port 5432")
        resp = await self.post_chat(json={"query": "Cek kas"})
        self.assertEqual(resp.status_code, 500)
        data = resp.json()
        self.assertIn("Chat workflow failed", data["detail"])
        self.assertIn("PostgreSQL connection refused", data["detail"])

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    async def test_workflow_http_exception_preservation(self, mock_agent):
        mock_agent.side_effect = HTTPException(status_code=403, detail="Akses ditolak untuk company ini")
        resp = await self.post_chat(json={"query": "Cek kas"})
        self.assertEqual(resp.status_code, 403)
        self.assertEqual(resp.json()["detail"], "Akses ditolak untuk company ini")


class TestLlmCatalogNonBlockingAdversarial(unittest.IsolatedAsyncioTestCase):
    """Adversarial verification of fetch_free_models_catalog non-blocking and concurrency safety (R7)."""

    def setUp(self):
        with llm_module._CACHE_LOCK:
            llm_module._CACHED_FREE_MODELS = []
            llm_module._LAST_CACHE_TIME = 0.0

    async def test_fetch_free_models_catalog_in_active_loop_never_blocks(self):
        def slow_worker(*args, **kwargs):
            time.sleep(1.0)
            return ["openrouter/free", "slow-model:free"]

        with patch("app.services.llm._sync_fetch_free_models_catalog", side_effect=slow_worker):
            start = time.perf_counter()
            catalog = fetch_free_models_catalog(force_refresh=True)
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 0.1, f"fetch_free_models_catalog blocked the event loop for {elapsed:.3f}s!")
            self.assertIsInstance(catalog, list)
            self.assertIn("openrouter/free", catalog)

    async def test_afetch_free_models_catalog_concurrent_flood_50_tasks(self):
        fake_api_response = MagicMock()
        fake_api_response.status_code = 200
        fake_api_response.json.return_value = {
            "data": [
                {"id": "meta-llama/llama-3-8b:free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "google/gemma-4-31b-it:free", "pricing": {"prompt": "0", "completion": "0"}},
                {"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }

        with patch("httpx.Client.get", return_value=fake_api_response):
            tasks = [afetch_free_models_catalog(api_key="mock-key", force_refresh=True) for _ in range(50)]
            results = await asyncio.gather(*tasks)
            self.assertEqual(len(results), 50)
            for res in results:
                self.assertIsInstance(res, list)
                self.assertEqual(res[0], "openrouter/free")
                self.assertIn("google/gemma-4-31b-it:free", res)

    async def test_cache_ttl_and_thread_safety(self):
        with llm_module._CACHE_LOCK:
            llm_module._CACHED_FREE_MODELS = ["openrouter/free", "cached-test-model:free"]
            llm_module._LAST_CACHE_TIME = time.time()

        with patch("httpx.Client.get", side_effect=Exception("Should not be queried on cache hit")):
            cat = await afetch_free_models_catalog(force_refresh=False)
            self.assertEqual(cat, ["openrouter/free", "cached-test-model:free"])

        with llm_module._CACHE_LOCK:
            llm_module._LAST_CACHE_TIME = time.time() - 1000.0

        with patch("httpx.Client.get", side_effect=Exception("Simulated network down")):
            cat_refreshed = await afetch_free_models_catalog(force_refresh=False)
            self.assertIsInstance(cat_refreshed, list)
            self.assertTrue(len(cat_refreshed) >= 1)


if __name__ == "__main__":
    unittest.main()
