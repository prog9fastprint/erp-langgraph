"""
Regression test suite verifying codebase audit remediations on Framework V2 infrastructure.
"""
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.agents.fastprint_erp.branches import resolve_branch_company_id
from app.agents.fastprint_erp.django_client import (
    _CACHED_SYSTEM_TOKENS,
    DjangoCoreClient,
    aclose_shared_django_client,
)
from app.core.config import settings
from app.services.llm import (
    CircuitBreakerChatOpenAI,
    get_chat_model,
    is_provider_unhealthy,
    reset_provider_health,
)
from app.services.tool_registry_service import ToolRegistryService
from app.services.vector_service import VectorService


class TestCriticalBugFixes(unittest.TestCase):
    """Regressions for high-severity infrastructure & domain helper bugs."""

    def test_13_ambiguous_branch_aliases_and_valid_codes(self):
        """#13: SOP HR, Sandy contact, '200 ms', and 'MS Word/Excel/Office' do not trigger false branch resolution."""
        self.assertIsNone(resolve_branch_company_id("SOP HR tentang cuti"))
        self.assertIsNone(resolve_branch_company_id("detail contact Sandy"))
        self.assertIsNone(resolve_branch_company_id("latency 200 ms"))
        self.assertIsNone(resolve_branch_company_id("export laporan ke ms excel"))
        self.assertIsNone(resolve_branch_company_id("buka dokumen ms word"))
        self.assertIsNone(resolve_branch_company_id("panduan ms office"))

        self.assertIsNotNone(resolve_branch_company_id("cek stok cabang hr"))
        self.assertEqual(resolve_branch_company_id("per lokasi (MS)"), 4)
        self.assertEqual(resolve_branch_company_id("MS/SO/0585308"), 4)
        self.assertEqual(resolve_branch_company_id("stok sby"), 7)

class TestSecurityAndLLMFixes(unittest.IsolatedAsyncioTestCase):
    """Regressions for security, auth, LLM failover, vector DB, and token isolation."""

    async def asyncTearDown(self):
        await aclose_shared_django_client()
        reset_provider_health()

    async def test_9_ingest_document_transactional_no_wipe_on_embed_failure(self):
        """#9: If Gemini embedding fails, DELETE is never executed against PGVector."""
        from scripts.ingest_knowledge import ingest_document

        fake_conn = AsyncMock()
        fake_conn.execute = AsyncMock()
        fake_conn.close = AsyncMock()
        fake_genai = MagicMock()
        fake_genai.models.embed_content.side_effect = RuntimeError("429 Quota Exceeded")

        tmp_doc = Path(__file__).resolve().parent / "_tmp_ingest_test.md"
        tmp_doc.write_text("Paragraf satu SOP retur.", encoding="utf-8")
        try:
            with patch("asyncpg.connect", new_callable=AsyncMock, return_value=fake_conn), \
                 patch("pgvector.asyncpg.register_vector", new_callable=AsyncMock), \
                 patch("google.genai.Client", return_value=fake_genai):
                with self.assertRaises(RuntimeError):
                    await ingest_document(
                        file_path=str(tmp_doc),
                        db_url="postgresql://user:pass@localhost/db",
                        gemini_api_key="test-key",
                    )
            fake_conn.execute.assert_not_awaited()
        finally:
            if tmp_doc.exists():
                tmp_doc.unlink()

    async def test_10_vector_service_per_loop_pool_and_ddl(self):
        """#10: VectorService isolates pools per event loop and DDL sets NOT NULL embedding."""
        svc = VectorService(db_url="postgresql://user:pass@localhost/db")
        mock_pool = MagicMock(_closed=False)
        mock_conn = AsyncMock()
        mock_acm = AsyncMock()
        mock_acm.__aenter__.return_value = mock_conn
        mock_pool.acquire.return_value = mock_acm

        with patch("asyncpg.create_pool", new_callable=AsyncMock, return_value=mock_pool):
            p1 = await svc.get_pool()
            self.assertIs(p1, mock_pool)
            ok = await svc.initialize_table()
            self.assertTrue(ok)
            ddl_executed = mock_conn.execute.call_args[0][0]
            self.assertIn("CREATE EXTENSION IF NOT EXISTS vector", ddl_executed)
            self.assertIn("embedding vector(768) NOT NULL", ddl_executed)

    async def test_20_token_cache_isolated_by_host_and_username(self):
        """#20: _CACHED_SYSTEM_TOKENS keeps separate tokens per (base_url, username)."""
        await aclose_shared_django_client()
        c_a = DjangoCoreClient(base_url="http://erp-a:8000", username="alice", password="pw1")
        c_b = DjangoCoreClient(base_url="http://erp-b:8000", username="bob", password="pw2")

        async def _handler_a(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"access": "jwt-alice"})

        async def _handler_b(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"access": "jwt-bob"})

        with patch.object(settings, "ERP_LOGIN_SECRET", "sec"):
            c_a.client._transport = httpx.MockTransport(_handler_a)
            tok_a = await c_a.login()
            c_b.client._transport = httpx.MockTransport(_handler_b)
            tok_b = await c_b.login()

        self.assertEqual(tok_a, "jwt-alice")
        self.assertEqual(tok_b, "jwt-bob")
        self.assertNotEqual(
            _CACHED_SYSTEM_TOKENS[("http://erp-a:8000", "alice")],
            _CACHED_SYSTEM_TOKENS[("http://erp-b:8000", "bob")],
        )

    async def test_21_openrouter_uses_circuit_breaker_and_astream_trips(self):
        """#21: get_chat_model('openrouter') uses CircuitBreakerChatOpenAI and astream failure trips breaker."""
        reset_provider_health()
        with patch.object(settings, "OPENROUTER_API_KEY", "or-test-key"):
            m = get_chat_model(provider="openrouter", enable_fallback=False)
            self.assertIsInstance(m, CircuitBreakerChatOpenAI)

            async def _boom(*args, **kwargs):
                raise RuntimeError("401 AuthenticationError invalid api key")
                yield  # pragma: no cover

            with patch("langchain_openai.ChatOpenAI.astream", side_effect=_boom):
                with self.assertRaises(RuntimeError):
                    async for _ in m.astream("hi"):
                        pass
            self.assertTrue(is_provider_unhealthy("openrouter"))

    async def test_22_tool_registry_sql_identifier_and_desc_update(self):
        """#22: ToolRegistryService rejects unsafe table_name and updates tools when description changes."""
        with self.assertRaises(ValueError):
            ToolRegistryService(table_name="ai_tools; DROP TABLE users;--")

        mock_vec = MagicMock(spec=VectorService)
        mock_vec.get_embedding = AsyncMock(return_value=[0.1] * 768)
        mock_conn = AsyncMock()
        mock_conn.fetch.return_value = [{"tool_name": "get_stock_level", "description": "Old description"}]
        mock_acm = AsyncMock()
        mock_acm.__aenter__.return_value = mock_conn
        mock_pool = MagicMock()
        mock_pool.acquire.return_value = mock_acm
        mock_vec.get_pool = AsyncMock(return_value=mock_pool)

        svc = ToolRegistryService(
            vector_service=mock_vec,
            table_name="ai_tool_catalog",
            default_definitions=[{
                "tool_name": "get_stock_level",
                "domain": "inventory",
                "description": "Updated description",
                "params_schema": {},
            }],
        )
        res = await svc.initialize_catalog(force_update=False)
        self.assertEqual(res["updated"], 1)
        self.assertEqual(res["skipped"], 0)


if __name__ == "__main__":
    unittest.main()
