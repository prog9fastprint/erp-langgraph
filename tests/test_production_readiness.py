"""
Production Readiness Test Suite (Framework V2):
  - API auth policy (Bearer JWT, strict user token, INTERNAL_SERVICE_KEY, 500 error masking)
  - DjangoCoreClient user_token guard & shared httpx pool + system token caching
  - FastAPI lifespan cleanup (checkpointer, connectors, VectorService pool, shared httpx client)
  - Timezone WIB consistency across UTC midnight boundary
  - Non-blocking Gemini vector embedding via asyncio.to_thread
  - Observability headers (X-Request-ID, X-Process-Time-Ms) & /health/ready without secret leakage
"""
import asyncio
from datetime import date, datetime, timezone
import hashlib
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfoNotFoundError

from fastapi.testclient import TestClient
import httpx

import app.agents.fastprint_erp.django_client as django_client_module
from app.agents.fastprint_erp.django_client import (
    DjangoAuthError,
    DjangoCoreClient,
    aclose_shared_django_client,
)
from app.agents.fastprint_erp.helpers import resolve_relative_dates
from app.core.config import settings
import app.core.context as context_module
import app.main as main_module
from app.main import app
from app.services.vector_service import VectorService


class TestD2ApiAuthenticationPolicy(unittest.TestCase):
    """Verify D2: strict user JWT enforcement, Bearer header extraction, and service key guard."""

    def setUp(self):
        self.client = TestClient(app)

    def test_auth_policy_config_defaults(self):
        self.assertFalse(settings.REQUIRE_USER_TOKEN)
        self.assertFalse(settings.REQUIRE_SERVICE_KEY)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_production_strict_user_token_and_bearer_header(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "OK",
            "detected_domain": "general",
            "verification_status": "VALID",
            "error_message": None,
        }

        with patch.multiple(settings, APP_ENV="production", INTERNAL_SERVICE_KEY="auth-test-key"):
            resp_no_auth = self.client.post("/api/v1/chat", json={"query": "Cek saldo kas"})
            self.assertEqual(resp_no_auth.status_code, 401)
            mock_agent.assert_not_awaited()

            resp_bad_scheme = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek saldo kas", "user_token": "   "},
                headers={"Authorization": "Basic abc123"},
            )
            self.assertEqual(resp_bad_scheme.status_code, 401)
            mock_agent.assert_not_awaited()

            resp_bearer = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek saldo kas", "authorized_company_ids": [1]},
                headers={"Authorization": "Bearer jwt_from_bearer_header", "X-Internal-Service-Key": "auth-test-key"},
            )
            self.assertEqual(resp_bearer.status_code, 200)
            self.assertEqual(mock_agent.await_args.kwargs["user_context"].get("user_token"), "jwt_from_bearer_header")

            resp_body = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek saldo kas", "user_token": "jwt_from_body", "authorized_company_ids": [1]},
                headers={"Authorization": "Bearer jwt_from_bearer_header", "X-Internal-Service-Key": "auth-test-key"},
            )
            self.assertEqual(resp_body.status_code, 200)
            self.assertEqual(mock_agent.await_args.kwargs["user_context"].get("user_token"), "jwt_from_body")

        mock_agent.reset_mock()
        with patch.object(settings, "APP_ENV", "development"), \
             patch.object(settings, "REQUIRE_USER_TOKEN", True):
            resp_flag = self.client.post("/api/v1/chat", json={"query": "Cek saldo kas"})
            self.assertEqual(resp_flag.status_code, 401)
            mock_agent.assert_not_awaited()

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_production_masks_internal_500_details(self, mock_agent):
        mock_agent.side_effect = RuntimeError("postgresql://secret-internal-host/db failed")
        with patch.multiple(settings, APP_ENV="production", INTERNAL_SERVICE_KEY="auth-test-key"):
            resp = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek saldo kas", "user_token": "valid_jwt", "authorized_company_ids": [1]},
                headers={"X-Internal-Service-Key": "auth-test-key"},
            )
        self.assertEqual(resp.status_code, 500)
        detail = resp.json().get("detail", "")
        self.assertEqual(detail, "Chat workflow failed due to an internal server error.")
        self.assertNotIn("secret-internal-host", detail)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_service_key_enforcement_when_enabled(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "OK",
            "detected_domain": "general",
            "verification_status": "VALID",
            "error_message": None,
        }

        with patch.object(settings, "REQUIRE_SERVICE_KEY", True), \
             patch.object(settings, "INTERNAL_SERVICE_KEY", "internal-secret-123"):
            self.assertEqual(self.client.post("/api/v1/chat", json={"query": "Halo"}).status_code, 403)
            self.assertEqual(
                self.client.post(
                    "/api/v1/chat",
                    json={"query": "Halo"},
                    headers={"X-Internal-Service-Key": "wrong-key"},
                ).status_code,
                403,
            )
            self.assertEqual(
                self.client.post(
                    "/api/v1/chat",
                    json={"query": "Halo", "authorized_company_ids": [1]},
                    headers={"X-Internal-Service-Key": "internal-secret-123"},
                ).status_code,
                200,
            )

        with patch.object(settings, "REQUIRE_SERVICE_KEY", True), \
             patch.object(settings, "INTERNAL_SERVICE_KEY", None), \
             patch.object(settings, "ERP_API_TOKEN", "legacy-erp-token"):
            resp_fallback = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo"},
                headers={"X-Internal-Service-Key": "legacy-erp-token"},
            )
            self.assertEqual(resp_fallback.status_code, 403)


class TestD2DjangoClientUserTokenGuard(unittest.IsolatedAsyncioTestCase):
    """Verify D2: DjangoCoreClient(require_user_token=True) blocks fallback to admin/system auth."""

    async def test_require_user_token_rejects_missing_token_without_fallback(self):
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        client = DjangoCoreClient(
            base_url="http://erp.local",
            token="system_admin_token",
            username="admin",
            password="secret",
            client=mock_http,
            require_user_token=True,
        )
        client.login = AsyncMock()

        with self.assertRaises(DjangoAuthError) as ctx:
            await client.fetch_account_balance(params={}, user_token=None, company_id=1)
        self.assertEqual(ctx.exception.status_code, 401)
        client.login.assert_not_awaited()
        mock_http.request.assert_not_called()

        with self.assertRaises(DjangoAuthError):
            await client.fetch_account_balance(params={}, user_token="   ", company_id=1)
        client.login.assert_not_awaited()
        mock_http.request.assert_not_called()

    async def test_require_user_token_forwards_valid_jwt_and_never_falls_back_on_401(self):
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 401
        mock_resp.text = "Token expired"
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_http.request = AsyncMock(return_value=mock_resp)

        client = DjangoCoreClient(
            base_url="http://erp.local",
            token="system_admin_token",
            username="admin",
            password="secret",
            client=mock_http,
            require_user_token=True,
        )
        client.login = AsyncMock()

        with self.assertRaises(DjangoAuthError):
            await client.fetch_account_balance(params={}, user_token="user_jwt_999", company_id=1)

        client.login.assert_not_awaited()
        called_headers = mock_http.request.call_args.kwargs["headers"]
        self.assertEqual(called_headers["Authorization"], "Bearer user_jwt_999")


class TestLifespanCleanupAndSharedHttpPool(unittest.IsolatedAsyncioTestCase):
    """Verify FastAPI V2 lifespan cleanup, shared httpx pool, and system token cache."""

    async def asyncTearDown(self):
        await aclose_shared_django_client()
        main_module._BACKGROUND_TASKS.clear()

    async def test_shared_httpx_pool_system_token_cache_and_shutdown(self):
        await aclose_shared_django_client()

        c1 = DjangoCoreClient(base_url="http://test-erp:8000", username="admin", password="secret", token=None)
        c2 = DjangoCoreClient(base_url="http://test-erp:8000", username="admin", password="secret", token=None)
        self.assertIs(c1.client, c2.client)
        self.assertFalse(c1.client.is_closed)

        shared_http = c1.client
        login_calls = 0

        async def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal login_calls
            if request.url.path == "/external_api/get_token/":
                login_calls += 1
                await asyncio.sleep(0.02)
                return httpx.Response(200, json={"access": f"sys-jwt-{login_calls}"})
            auth_header = request.headers.get("Authorization")
            if auth_header == "Bearer sys-jwt-1":
                return httpx.Response(401, text="Expired")
            return httpx.Response(200, json={"success": True, "data": {"ok": True, "token": auth_header}})

        shared_http._transport = httpx.MockTransport(_handler)

        cache_key = ("http://test-erp:8000", "admin")
        with patch.object(settings, "ERP_LOGIN_SECRET", "test-login-secret"):
            t1, t2 = await asyncio.gather(c1.login(), c2.login())
            self.assertEqual(t1, "sys-jwt-1")
            self.assertEqual(t2, "sys-jwt-1")
            self.assertEqual(login_calls, 1)
            self.assertEqual(django_client_module._CACHED_SYSTEM_TOKENS.get(cache_key), "sys-jwt-1")

            await c1.aclose()
            await c2.aclose()
            self.assertFalse(shared_http.is_closed)

            with patch.object(settings, "ERP_API_TOKEN", ""):
                c3 = DjangoCoreClient(base_url="http://test-erp:8000", username="admin", password="secret", token=None)
                res = await c3._request("GET", "/external_api/ai_tools/test/")
                self.assertEqual(res["ok"], True)
                self.assertEqual(res["token"], "Bearer sys-jwt-2")
                self.assertEqual(login_calls, 2)
                self.assertEqual(django_client_module._CACHED_SYSTEM_TOKENS.get(cache_key), "sys-jwt-2")

        await aclose_shared_django_client()
        self.assertTrue(shared_http.is_closed)
        self.assertEqual(django_client_module._CACHED_SYSTEM_TOKENS, {})

    def test_fastapi_lifespan_initializes_v2_state_and_closes_all_resources(self):
        with patch("app.main.vector_service.close_pool", new_callable=AsyncMock) as mock_close_pool, \
             patch("app.agents.fastprint_erp.connector.aclose_shared_django_client", new_callable=AsyncMock) as mock_aclose_http:
            with TestClient(app) as test_client:
                self.assertEqual(test_client.get("/health").status_code, 200)
                self.assertIn("fastprint_erp", app.state.agent_registry.list_agents())
                self.assertIsNotNone(app.state.agent_checkpointer)

            mock_close_pool.assert_awaited_once()
            mock_aclose_http.assert_awaited_once()
            self.assertEqual(len(main_module._BACKGROUND_TASKS), 0)

        # Shutdown resilience: failure in close_pool still closes shared Django httpx client via connector.aclose()
        with patch("app.main.vector_service.close_pool", new_callable=AsyncMock, side_effect=RuntimeError("pg boom")), \
             patch("app.agents.fastprint_erp.connector.aclose_shared_django_client", new_callable=AsyncMock) as mock_aclose_http:
            with TestClient(app) as test_client:
                self.assertEqual(test_client.get("/health").status_code, 200)
            mock_aclose_http.assert_awaited_once()

        # Shutdown resilience: failure in one connector.aclose() still closes remaining resources
        with patch("app.main.vector_service.close_pool", new_callable=AsyncMock) as mock_close_pool, \
             patch("app.agents.fastprint_erp.connector.aclose_shared_django_client", new_callable=AsyncMock, side_effect=RuntimeError("http boom")):
            with TestClient(app) as test_client:
                self.assertEqual(test_client.get("/health").status_code, 200)
            mock_close_pool.assert_awaited_once()


class TestTimezoneWibConsistency(unittest.TestCase):
    """Timezone Drift UTC vs WIB (Asia/Jakarta) verification."""

    def test_app_timezone_default_config(self):
        self.assertEqual(settings.APP_TIMEZONE, "Asia/Jakarta")

    def test_get_current_erp_datetime_and_date_across_utc_midnight_boundary(self):
        utc_instant = datetime(2026, 11, 13, 17, 30, 0, tzinfo=timezone.utc)

        class _FrozenDatetime:
            @classmethod
            def now(cls, tz=None):
                return utc_instant.astimezone(tz) if tz is not None else utc_instant.replace(tzinfo=None)

        with patch.object(context_module, "datetime", _FrozenDatetime), \
             patch.object(context_module, "ZoneInfo", side_effect=ZoneInfoNotFoundError("no tzdata")):
            erp_dt = context_module.get_current_erp_datetime()
            erp_date = context_module.get_current_erp_date()

        self.assertEqual(erp_dt.strftime("%Y-%m-%d-%H:%M"), "2026-11-14-00:30")
        self.assertEqual(erp_date, date(2026, 11, 14))

    def test_resolve_relative_dates_uses_wib_date_at_utc_boundary(self):
        utc_instant = datetime(2026, 10, 31, 18, 0, 0, tzinfo=timezone.utc)

        class _FrozenDatetime:
            @classmethod
            def now(cls, tz=None):
                return utc_instant.astimezone(tz) if tz is not None else utc_instant.replace(tzinfo=None)

        with patch.object(context_module, "datetime", _FrozenDatetime):
            today_range = resolve_relative_dates("transaksi hari ini")
            month_range = resolve_relative_dates("laporan bulan ini")

        self.assertEqual(today_range, ("2026-11-01", "2026-11-01"))
        self.assertEqual(month_range, ("2026-11-01", "2026-11-30"))

    def test_resolve_relative_dates_supports_trailing_months(self):
        self.assertEqual(resolve_relative_dates("3 bulan terakhir", date(2026, 12, 4)), ("2026-10-01", "2026-12-04"))

    def test_clients_generate_secret_key_uses_wib_timestamp(self):
        utc_instant = datetime(2026, 11, 13, 17, 30, 0, tzinfo=timezone.utc)

        class _FrozenDatetime:
            @classmethod
            def now(cls, tz=None):
                return utc_instant.astimezone(tz) if tz is not None else utc_instant.replace(tzinfo=None)

        expected_hash = hashlib.md5(b"test_erp_secret-2026-11-14-00:30").hexdigest()

        with patch.object(context_module, "datetime", _FrozenDatetime), \
             patch.object(settings, "ERP_LOGIN_SECRET", "test_erp_secret"):
            django_secret = DjangoCoreClient()._generate_secret_key()

        self.assertEqual(django_secret, expected_hash)

        with patch.object(settings, "ERP_LOGIN_SECRET", None), \
             self.assertRaises(DjangoAuthError):
            DjangoCoreClient()._generate_secret_key()


class TestNonBlockingVectorEmbedding(unittest.TestCase):
    """Non-blocking Gemini embedding execution via asyncio.to_thread."""

    def test_get_embedding_runs_sync_sdk_in_worker_thread_without_blocking_event_loop(self):
        loop_thread_id = None
        embed_thread_id = None
        concurrent_ticks = 0

        def _blocking_embed_content(**kwargs):
            nonlocal embed_thread_id
            embed_thread_id = threading.get_ident()
            time.sleep(0.08)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])

        fake_client = SimpleNamespace(models=SimpleNamespace(embed_content=_blocking_embed_content))
        svc = VectorService(gemini_api_key="test-key", embedding_model="gemini-embedding-001")
        svc._genai_client = fake_client

        async def _run():
            nonlocal loop_thread_id, concurrent_ticks
            loop_thread_id = threading.get_ident()

            async def _ticker():
                nonlocal concurrent_ticks
                for _ in range(3):
                    await asyncio.sleep(0.01)
                    concurrent_ticks += 1

            vec, _ = await asyncio.gather(svc.get_embedding("cek stok kertas"), _ticker())
            return vec

        result = asyncio.run(_run())
        self.assertEqual(result, [0.1, 0.2, 0.3])
        self.assertIsNotNone(embed_thread_id)
        self.assertNotEqual(embed_thread_id, loop_thread_id)
        self.assertEqual(concurrent_ticks, 3)


class TestDedicatedInternalServiceKeyAndObservability(unittest.TestCase):
    """Verify INTERNAL_SERVICE_KEY precedence, X-Request-ID/X-Process-Time-Ms headers, and /health/ready."""

    def setUp(self):
        self.client = TestClient(app)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_internal_service_key_precedence_over_erp_api_token(self, mock_agent):
        mock_agent.return_value = {
            "final_answer": "OK",
            "detected_domain": "general",
            "verification_status": "VALID",
            "error_message": None,
        }

        with patch.object(settings, "REQUIRE_SERVICE_KEY", True), \
             patch.object(settings, "INTERNAL_SERVICE_KEY", "dedicated-service-secret"), \
             patch.object(settings, "ERP_API_TOKEN", "legacy-jwt-token"):
            resp_legacy = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo"},
                headers={"X-Internal-Service-Key": "legacy-jwt-token"},
            )
            self.assertEqual(resp_legacy.status_code, 403)

            resp_dedicated = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo", "authorized_company_ids": [1]},
                headers={"X-Internal-Service-Key": "dedicated-service-secret"},
            )
            self.assertEqual(resp_dedicated.status_code, 200)

    def test_request_id_and_process_time_headers(self):
        resp_auto = self.client.get("/health")
        self.assertEqual(resp_auto.status_code, 200)
        self.assertTrue(resp_auto.headers.get("X-Request-ID"))
        self.assertIsNotNone(resp_auto.headers.get("X-Process-Time-Ms"))
        self.assertGreaterEqual(float(resp_auto.headers["X-Process-Time-Ms"]), 0.0)

        resp_echo = self.client.get("/health", headers={"X-Request-ID": "req-abc_123"})
        self.assertEqual(resp_echo.headers.get("X-Request-ID"), "req-abc_123")

    def test_health_ready_boolean_status_without_secret_leakage(self):
        with patch.object(settings, "V2_AGENT_PROVIDER", "openai"), \
             patch.object(settings, "OPENAI_API_KEY", "sk-secret-key"), \
             patch.object(settings, "ERP_BASE_URL", "http://internal-erp.local:8000"), \
             patch.object(settings, "VECTOR_DB_URL", "postgresql://postgres:supersecret@db.internal:5432/vec"), \
             patch.object(main_module.vector_service, "db_url", "postgresql://postgres:supersecret@db.internal:5432/vec"):
            resp_ready = self.client.get("/health/ready")
            self.assertEqual(resp_ready.status_code, 200)
            body = resp_ready.json()
            self.assertEqual(body["status"], "ready")
            self.assertEqual(body["checks"]["llm_provider"], "openai")
            self.assertTrue(body["checks"]["llm_configured"])
            self.assertTrue(body["checks"]["erp_configured"])
            self.assertTrue(body["checks"]["vector_db_configured"])
            self.assertIn("fastprint_erp", body["checks"]["agents_registered"])
            raw_text = resp_ready.text
            self.assertNotIn("supersecret", raw_text)
            self.assertNotIn("sk-secret-key", raw_text)
            self.assertNotIn("internal-erp.local", raw_text)
            self.assertNotIn("db.internal", raw_text)

        with patch.object(settings, "V2_AGENT_PROVIDER", "openai"), \
             patch.object(settings, "OPENAI_API_KEY", ""), \
             patch.object(settings, "ERP_BASE_URL", "http://internal-erp.local:8000"):
            resp_degraded = self.client.get("/health/ready")
            self.assertEqual(resp_degraded.status_code, 503)
            self.assertEqual(resp_degraded.json()["status"], "degraded")


if __name__ == "__main__":
    unittest.main()
