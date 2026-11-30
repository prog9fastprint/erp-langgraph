"""Exercise deployment smoke checks without contacting a live service."""

import unittest
from unittest.mock import patch

import httpx

from scripts.smoke_staging import SmokeError, check_staging


SHA = "a" * 40


class StagingSmokeTests(unittest.TestCase):
    def transport(self, *, revision=SHA, ready=True, chat_status=200, missing_key_status=403):
        self.requests = []

        def handle(request):
            self.requests.append(request)
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "healthy", "revision": revision})
            if request.url.path == "/health/ready":
                return httpx.Response(200 if ready else 503, json={"status": "ready" if ready else "degraded"})
            if not request.headers.get("x-internal-service-key"):
                return httpx.Response(missing_key_status)
            if not request.headers.get("authorization"):
                return httpx.Response(401)
            return httpx.Response(chat_status, json={"final_answer": "Fixture", "verification_status": "VALID"})

        return httpx.Client(base_url="https://staging.invalid", transport=httpx.MockTransport(handle))

    def test_health_readiness_and_both_auth_boundaries(self):
        with self.transport() as client:
            check_staging(client, expected_revision=SHA, service_key="test-key")
        self.assertEqual([request.url.path for request in self.requests], [
            "/health", "/health/ready", "/api/v1/chat", "/api/v1/chat",
            "/api/v1/chat/stream", "/api/v1/chat/stream",
        ])
        self.assertTrue(all("authorization" not in request.headers for request in self.requests))

    def test_fails_on_wrong_revision_or_degraded_readiness(self):
        for options, reason in (({"revision": "b" * 40}, "revision"), ({"ready": False}, "readiness")):
            with self.subTest(options=options), self.transport(**options) as client:
                with self.assertRaisesRegex(SmokeError, reason):
                    check_staging(client, expected_revision=SHA, service_key="test-key")
                self.assertTrue(all(request.method == "GET" for request in self.requests))

    def test_requires_service_key_rejection_to_precede_token_rejection(self):
        with self.transport(missing_key_status=401) as client:
            with self.assertRaisesRegex(SmokeError, "missing service key"):
                check_staging(client, expected_revision=SHA, service_key="test-key")

    def test_optional_authorized_read_checks_scope_and_does_not_print_body(self):
        with self.transport() as client, patch("builtins.print") as printer:
            check_staging(
                client, expected_revision=SHA, service_key="test-key",
                read_query="Cek stok", user_token="test-token", company_id=3, user_roles=("inventory.view",),
            )
        request = self.requests[-1]
        self.assertEqual(request.headers["authorization"], "Bearer test-token")
        self.assertIn(b'"authorized_company_ids":[3]', request.content)
        self.assertIn(b'"user_roles":["inventory.view"]', request.content)
        printer.assert_not_called()
