"""
Security hardening unit & integration tests for P0-1 (Framework V2):
  - Dedicated inbound INTERNAL_SERVICE_KEY separation (no ERP_API_TOKEN fallback)
  - authorized_company_ids fail-closed gating on /api/v1/chat and /api/v1/chat/stream
  - Strict user_token policy alignment across staging/production
  - ChatRequest payload caps (HTTP 422) & safe history truncation
  - In-process sliding-window rate limiter (per-user/token/IP keying, anti-bypass, Retry-After)
"""
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.rate_limit import (
    SlidingWindowRateLimiter,
    build_rate_limit_key,
    chat_rate_limiter,
)
from app.main import app
from app.schemas.chat import (
    MAX_COMPANY_IDS_COUNT,
    MAX_HISTORY_ITEM_CONTENT_LENGTH,
    MAX_HISTORY_ITEMS,
    MAX_QUERY_LENGTH,
    MAX_THREAD_ID_LENGTH,
)


def _ok_agent_state() -> dict:
    return {
        "final_answer": "OK",
        "detected_domain": "general",
        "verification_status": "VALID",
        "error_message": None,
    }


async def _ok_stream_events(**kwargs):
    yield ("token", {"content": "OK"})
    yield ("complete", _ok_agent_state())


class TestP0InboundAuthAndCompanyGating(unittest.TestCase):
    """Verify inbound INTERNAL_SERVICE_KEY isolation and fail-closed authorized_company_ids gating."""

    def setUp(self):
        self.client = TestClient(app)
        chat_rate_limiter.reset()

    def tearDown(self):
        chat_rate_limiter.reset()

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_erp_api_token_rejected_as_inbound_service_key(self, mock_agent):
        mock_agent.return_value = _ok_agent_state()
        with patch.object(settings, "INTERNAL_SERVICE_KEY", None), \
             patch.object(settings, "ERP_API_TOKEN", "erp-master-jwt"):
            # Unverified authorized_company_ids is stripped to [] and rejected fail-closed (403)
            resp_denied = self.client.post(
                "/api/v1/chat",
                json={
                    "query": "Cek stok",
                    "user_roles": ["admin"],
                    "authorized_company_ids": [3, 4, 7],
                },
                headers={"X-Internal-Service-Key": "erp-master-jwt"},
            )
            self.assertEqual(resp_denied.status_code, 403)
            mock_agent.assert_not_awaited()

            # Without authorized_company_ids, unverified user_roles is still stripped to []
            resp_roles = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek stok", "user_roles": ["admin"]},
                headers={"X-Internal-Service-Key": "erp-master-jwt"},
            )
            self.assertEqual(resp_roles.status_code, 403)
            mock_agent.assert_not_awaited()

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_require_service_key_fails_closed_when_internal_key_unset(self, mock_agent):
        with patch.object(settings, "REQUIRE_SERVICE_KEY", True), \
             patch.object(settings, "INTERNAL_SERVICE_KEY", ""), \
             patch.object(settings, "ERP_API_TOKEN", "erp-master-jwt"):
            resp = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo"},
                headers={"X-Internal-Service-Key": "erp-master-jwt"},
            )
            self.assertEqual(resp.status_code, 403)
            mock_agent.assert_not_awaited()

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_authorized_company_ids_gating_on_chat_endpoint(self, mock_agent):
        mock_agent.return_value = _ok_agent_state()
        with patch.object(settings, "INTERNAL_SERVICE_KEY", "srv-secret"):
            resp_unverified = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek omzet", "company_id": 3, "authorized_company_ids": [3, 4, 7]},
            )
            self.assertEqual(resp_unverified.status_code, 403)
            mock_agent.assert_not_awaited()

            resp_verified = self.client.post(
                "/api/v1/chat",
                json={"query": "Cek omzet", "company_id": 3, "authorized_company_ids": [3, 4, 7]},
                headers={"X-Internal-Service-Key": "srv-secret"},
            )
            self.assertEqual(resp_verified.status_code, 200)
            self.assertEqual(mock_agent.await_args.kwargs["user_context"]["authorized_company_ids"], [3, 4, 7])

    @patch("app.main.astream_agent_events", side_effect=_ok_stream_events)
    def test_authorized_company_ids_gating_on_stream_endpoint(self, mock_stream):
        with patch.object(settings, "INTERNAL_SERVICE_KEY", "srv-secret"):
            resp_unverified = self.client.post(
                "/api/v1/chat/stream",
                json={"query": "Cek omzet", "company_id": 3, "authorized_company_ids": [3, 4, 7]},
            )
            self.assertEqual(resp_unverified.status_code, 403)
            mock_stream.assert_not_called()

            resp_verified = self.client.post(
                "/api/v1/chat/stream",
                json={"query": "Cek omzet", "company_id": 3, "authorized_company_ids": [3, 4, 7]},
                headers={"X-Internal-Service-Key": "srv-secret"},
            )
            self.assertEqual(resp_verified.status_code, 200)
            self.assertEqual(mock_stream.call_args.kwargs["user_context"]["authorized_company_ids"], [3, 4, 7])


class TestP0StrictUserTokenAlignment(unittest.TestCase):
    """Verify strict user_token policy across development/staging/production."""

    def test_settings_is_strict_user_token_required(self):
        with patch.object(settings, "APP_ENV", "development"), \
             patch.object(settings, "REQUIRE_USER_TOKEN", False):
            self.assertFalse(settings.is_strict_user_token_required())

        with patch.object(settings, "APP_ENV", "staging"), \
             patch.object(settings, "REQUIRE_USER_TOKEN", False):
            self.assertTrue(settings.is_strict_user_token_required())

        with patch.object(settings, "APP_ENV", "production"), \
             patch.object(settings, "REQUIRE_USER_TOKEN", False):
            self.assertTrue(settings.is_strict_user_token_required())

        with patch.object(settings, "APP_ENV", "development"), \
             patch.object(settings, "REQUIRE_USER_TOKEN", True):
            self.assertTrue(settings.is_strict_user_token_required())


class TestP0PayloadBoundsAndHistoryTruncation(unittest.TestCase):
    """Verify ChatRequest hard 422 caps and safe history acceptance."""

    def setUp(self):
        self.client = TestClient(app)

    def test_query_over_max_length_rejected_422(self):
        resp = self.client.post("/api/v1/chat", json={"query": "a" * (MAX_QUERY_LENGTH + 1)})
        self.assertEqual(resp.status_code, 422)

    def test_thread_id_over_max_length_rejected_422(self):
        resp = self.client.post(
            "/api/v1/chat",
            json={"query": "Halo", "thread_id": "t" * (MAX_THREAD_ID_LENGTH + 1)},
        )
        self.assertEqual(resp.status_code, 422)

    def test_company_lists_over_max_count_rejected_422(self):
        resp_cids = self.client.post(
            "/api/v1/chat",
            json={"query": "Cek stok", "company_ids": list(range(1, MAX_COMPANY_IDS_COUNT + 2))},
        )
        self.assertEqual(resp_cids.status_code, 422)

        resp_auth = self.client.post(
            "/api/v1/chat",
            json={"query": "Cek stok", "authorized_company_ids": list(range(1, MAX_COMPANY_IDS_COUNT + 2))},
        )
        self.assertEqual(resp_auth.status_code, 422)

    def test_extreme_history_rejected_422(self):
        too_many = [{"role": "user", "content": "hi"} for _ in range(MAX_HISTORY_ITEMS + 1)]
        resp_count = self.client.post("/api/v1/chat", json={"query": "Halo", "history": too_many})
        self.assertEqual(resp_count.status_code, 422)

        too_long_msg = [{"role": "assistant", "content": "x" * (MAX_HISTORY_ITEM_CONTENT_LENGTH + 1)}]
        resp_content = self.client.post("/api/v1/chat", json={"query": "Halo", "history": too_long_msg})
        self.assertEqual(resp_content.status_code, 422)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_valid_long_history_accepted(self, mock_agent):
        mock_agent.return_value = _ok_agent_state()
        history_45 = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i}"}
            for i in range(45)
        ]
        with patch.object(settings, "INTERNAL_SERVICE_KEY", "srv-secret"):
            resp = self.client.post("/api/v1/chat", headers={"X-Internal-Service-Key": "srv-secret"}, json={
                "query": "pertanyaan terbaru", "history": history_45, "authorized_company_ids": [1],
            })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(mock_agent.await_args.kwargs["history"]), 45)


class TestP0RateLimiter(unittest.TestCase):
    """Verify sliding-window rate limiter behavior, user isolation, anti-bypass, and LRU eviction."""

    def setUp(self):
        self.client = TestClient(app)
        chat_rate_limiter.reset()

    def tearDown(self):
        chat_rate_limiter.reset()

    def test_sliding_window_unit_expiry_and_bounded_buckets(self):
        now = [100.0]
        limiter = SlidingWindowRateLimiter(max_buckets=3, clock=lambda: now[0])

        self.assertEqual(limiter.check("u1", limit=2, window_seconds=10), (True, 0))
        now[0] = 102.0
        self.assertEqual(limiter.check("u1", limit=2, window_seconds=10), (True, 0))
        allowed, retry_after = limiter.check("u1", limit=2, window_seconds=10)
        self.assertFalse(allowed)
        self.assertEqual(retry_after, 8)

        now[0] = 110.5
        self.assertEqual(limiter.check("u1", limit=2, window_seconds=10), (True, 0))

        for key in ("u2", "u3", "u4", "u5"):
            limiter.check(key, limit=2, window_seconds=10)
        self.assertEqual(limiter.bucket_count(), 3)

    def test_build_rate_limit_key_priority_and_anti_spoofing(self):
        k_unverified_a = build_rate_limit_key(
            user_id="spoof-1",
            effective_token="jwt-same",
            client_host="10.0.0.1",
            service_key_verified=False,
        )
        k_unverified_b = build_rate_limit_key(
            user_id="spoof-2",
            effective_token="jwt-same",
            client_host="10.0.0.1",
            service_key_verified=False,
        )
        self.assertEqual(k_unverified_a, k_unverified_b)
        self.assertTrue(k_unverified_a.startswith("tok:"))

        k_verified = build_rate_limit_key(
            user_id="user-42",
            effective_token="jwt-same",
            client_host="10.0.0.1",
            service_key_verified=True,
        )
        self.assertEqual(k_verified, "uid:user-42")

        k_untrusted_xff = build_rate_limit_key(
            client_host="127.0.0.1",
            forwarded_for="203.0.113.9, 10.0.0.1",
            service_key_verified=False,
            trust_proxy_headers=False,
        )
        self.assertEqual(k_untrusted_xff, "ip:127.0.0.1")

        k_trusted_xff = build_rate_limit_key(
            client_host="127.0.0.1",
            forwarded_for="203.0.113.9, 10.0.0.1",
            service_key_verified=False,
            trust_proxy_headers=True,
        )
        self.assertEqual(k_trusted_xff, "ip:203.0.113.9")

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    @patch("app.main.astream_agent_events", side_effect=_ok_stream_events)
    def test_chat_and_stream_return_429_with_retry_after_and_health_bypassed(self, _mock_stream, mock_agent):
        mock_agent.return_value = _ok_agent_state()
        with patch.object(settings, "INTERNAL_SERVICE_KEY", "srv-secret"), \
             patch.object(settings, "RATE_LIMIT_ENABLED", True), \
             patch.object(settings, "RATE_LIMIT_MAX_REQUESTS", 2), \
             patch.object(settings, "RATE_LIMIT_WINDOW_SECONDS", 60):
            headers = {"X-Internal-Service-Key": "srv-secret"}
            payload = {"query": "Halo", "user_token": "tok-user-a", "authorized_company_ids": [1]}
            r1 = self.client.post("/api/v1/chat", headers=headers, json=payload)
            r2 = self.client.post("/api/v1/chat/stream", headers=headers, json=payload)
            r3 = self.client.post("/api/v1/chat", headers=headers, json=payload)
            r4 = self.client.post("/api/v1/chat/stream", headers=headers, json=payload)

            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r3.status_code, 429)
            self.assertIn("Retry-After", r3.headers)
            self.assertGreaterEqual(int(r3.headers["Retry-After"]), 1)
            self.assertEqual(r4.status_code, 429)
            self.assertIn("Retry-After", r4.headers)

            r_other_user = self.client.post(
                "/api/v1/chat", headers=headers, json={**payload, "user_token": "tok-user-b"},
            )
            self.assertEqual(r_other_user.status_code, 200)

            r_spoof = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo spoof", "user_token": "tok-user-a", "user_id": "random-id-999"},
            )
            self.assertEqual(r_spoof.status_code, 429)

            for _ in range(5):
                self.assertEqual(self.client.get("/health").status_code, 200)

    @patch("app.main.arun_agent", new_callable=AsyncMock)
    def test_verified_user_id_isolates_users_behind_bff(self, mock_agent):
        mock_agent.return_value = _ok_agent_state()
        with patch.object(settings, "INTERNAL_SERVICE_KEY", "srv-secret"), \
             patch.object(settings, "RATE_LIMIT_ENABLED", True), \
             patch.object(settings, "RATE_LIMIT_MAX_REQUESTS", 1), \
             patch.object(settings, "RATE_LIMIT_WINDOW_SECONDS", 60):
            r_u1_a = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo", "user_id": "emp-1", "authorized_company_ids": [1]},
                headers={"X-Internal-Service-Key": "srv-secret"},
            )
            r_u1_b = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo lagi", "user_id": "emp-1", "authorized_company_ids": [1]},
                headers={"X-Internal-Service-Key": "srv-secret"},
            )
            r_u2 = self.client.post(
                "/api/v1/chat",
                json={"query": "Halo", "user_id": "emp-2", "authorized_company_ids": [1]},
                headers={"X-Internal-Service-Key": "srv-secret"},
            )
            self.assertEqual(r_u1_a.status_code, 200)
            self.assertEqual(r_u1_b.status_code, 429)
            self.assertEqual(r_u2.status_code, 200)


if __name__ == "__main__":
    unittest.main()
