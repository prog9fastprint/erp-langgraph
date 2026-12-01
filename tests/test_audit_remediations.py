"""
Regression test suite verifying codebase audit remediations on Framework V2 infrastructure.
"""
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, resolve_branch_company_id
from app.agents.fastprint_erp.django_client import (
    _CACHED_SYSTEM_TOKENS,
    DjangoAuthError,
    DjangoCoreClient,
    aclose_shared_django_client,
)
from app.agents.fastprint_erp.catalog import TOOL_DOMAIN_MAP
from app.agents.fastprint_erp.text_utils import resolve_tool_record_count
from app.core.config import settings
import app.main as main_module
from app.services.llm import (
    CircuitBreakerChatOpenAI,
    _sync_fetch_free_models_catalog,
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

    def test_16_legacy_v1_and_react_stacks_deleted(self):
        """#16: Deprecated ReAct and legacy V1 app/graph 7-node pipelines are removed."""
        root = Path(__file__).resolve().parent.parent
        self.assertFalse(list((root / "app/graph").rglob("*.py")), "Legacy graph sources should be deleted")
        for rel_path in (
            "app/tools/static.py",
            "app/tools/dynamic.py",
            "app/services/erp_client.py",
            "prompts/erp_system_prompt.md",
        ):
            self.assertFalse((root / rel_path).exists(), f"{rel_path} should be deleted")
        dockerfile_txt = (root / "Dockerfile").read_text(encoding="utf-8")
        self.assertNotIn("COPY prompts", dockerfile_txt)

    def test_24_modular_plugin_architecture(self):
        """#24: FastPrint domain modules live under app/agents/fastprint_erp/ with declarative client methods."""
        self.assertIn(1, COMPANY_NAME_MAP)
        for t_name in TOOL_DOMAIN_MAP:
            method_name = f"fetch_{t_name[4:]}" if t_name.startswith("get_") else t_name
            self.assertTrue(hasattr(DjangoCoreClient, method_name), f"Missing DjangoCoreClient.{method_name}")

    def test_26_and_28_hermetic_test_settings_and_ci_lint(self):
        """#26 & #28: Test runtime isolates .env secrets and CI workflow runs ruff check."""
        from app.core.config import _is_test_runtime

        self.assertTrue(_is_test_runtime())
        root = Path(__file__).resolve().parent.parent
        self.assertTrue((root / "pyproject.toml").exists())
        ci_txt = (root / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        self.assertIn("ruff check", ci_txt)

    def test_ci_runs_on_pull_request_and_docker_checks_readiness(self):
        """CI lint-and-test triggers on pull_request without deploying, and Docker checks /health/ready."""
        root = Path(__file__).resolve().parent.parent
        ci_txt = (root / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        self.assertIn("pull_request:", ci_txt)
        self.assertIn("github.event_name == 'push'", ci_txt)
        dockerfile_txt = (root / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("http://localhost:8002/health/ready", dockerfile_txt)
        compose_txt = (root / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("http://127.0.0.1:8002/health/ready", compose_txt)

    def test_17_unified_record_counter_handles_errors(self):
        """#17: Error envelopes count 0 in resolve_tool_record_count."""
        err_payload = {"success": False, "error": "denied"}
        self.assertEqual(resolve_tool_record_count(err_payload), 0)
        self.assertEqual(resolve_tool_record_count({"stocks": [{"id": 1}]}), 1)

    def test_25_production_hides_swagger_docs(self):
        """#25: Production config disables /docs and /redoc on app construction."""
        main_src = Path(__file__).resolve().parent.parent / "app" / "main.py"
        txt = main_src.read_text(encoding="utf-8")
        self.assertIn('docs_url=None if _is_prod_env else "/docs"', txt)
        self.assertIn('redoc_url=None if _is_prod_env else "/redoc"', txt)


class TestSecurityAndLLMFixes(unittest.IsolatedAsyncioTestCase):
    """Regressions for security, auth, LLM failover, vector DB, and token isolation."""

    async def asyncTearDown(self):
        await aclose_shared_django_client()
        reset_provider_health()

    def test_2_openai_key_never_leaks_to_openrouter(self):
        """#2: OpenRouter catalog & factory refuse to fall back to OPENAI_API_KEY."""
        with patch.object(settings, "OPENROUTER_API_KEY", None), \
             patch.object(settings, "OPENAI_API_KEY", "sk-openai-secret"), \
             patch("app.services.llm.httpx.Client") as mock_client, \
             patch("app.services.llm.time.time", return_value=9999999.0):
            with patch("app.services.llm._CACHED_FREE_MODELS", []), \
                 patch("app.services.llm._LAST_CACHE_TIME", 0.0):
                _sync_fetch_free_models_catalog(force_refresh=True)
            mock_client.assert_not_called()

            with self.assertRaises(ValueError):
                get_chat_model(provider="openrouter")

    async def test_3_unverified_user_roles_stripped_and_staging_enforced(self):
        """#3: Client user_roles requires verified X-Internal-Service-Key; staging enforces bearer token."""
        transport = httpx.ASGITransport(app=main_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            with patch.object(settings, "INTERNAL_SERVICE_KEY", "srv-secret"), \
                 patch.object(settings, "APP_ENV", "development"), \
                 patch("app.main.arun_agent", new_callable=AsyncMock) as mock_run:
                mock_run.return_value = {"final_answer": "OK", "verification_status": "VALID"}

                resp_unauth = await client.post(
                    "/api/v1/chat",
                    json={"query": "Halo", "user_roles": ["admin", "super_user"]},
                )
                self.assertEqual(resp_unauth.status_code, 403)
                mock_run.assert_not_awaited()

                resp_trusted = await client.post(
                    "/api/v1/chat",
                    json={"query": "Halo", "user_roles": ["accounting.viewer"], "authorized_company_ids": [1]},
                    headers={"X-Internal-Service-Key": "srv-secret"},
                )
                self.assertEqual(resp_trusted.status_code, 200)
                self.assertEqual(mock_run.call_args.kwargs["user_context"]["user_roles"], ["accounting.viewer"])

            with patch.object(settings, "APP_ENV", "staging"), \
                 patch.object(settings, "REQUIRE_USER_TOKEN", False):
                resp_staging = await client.post("/api/v1/chat", json={"query": "Halo"})
                self.assertEqual(resp_staging.status_code, 401)

    def test_4_erp_login_secret_required(self):
        """#4: Hardcoded fallback removed; missing ERP_LOGIN_SECRET raises DjangoAuthError."""
        client = DjangoCoreClient(base_url="http://test-erp:8000", username="admin", password="pw")
        with patch.object(settings, "ERP_LOGIN_SECRET", None), \
             self.assertRaises(DjangoAuthError):
            client._generate_secret_key()

        with patch.object(settings, "ERP_LOGIN_SECRET", "prod_secret"):
            key = client._generate_secret_key()
            self.assertEqual(len(key), 32)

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
