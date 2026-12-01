"""Exercise deployment smoke checks without contacting a live service."""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import httpx

from scripts.smoke_staging import SmokeError, check_staging


SHA = "a" * 40


class StagingSmokeTests(unittest.TestCase):
    def transport(self, *, revision=SHA, ready=True, chat_status=200, missing_key_status=403, sse_scope=3, sse_answer="Fixture"):
        self.requests = []

        def handle(request):
            self.requests.append(request)
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "healthy", "revision": revision})
            if request.url.path == "/health/ready":
                return httpx.Response(200 if ready else 503, json={"status": "ready" if ready else "degraded"})
            if not request.headers.get("x-internal-service-key"):
                return httpx.Response(missing_key_status)
            if request.url.path == "/metrics":
                return httpx.Response(200, text="# TYPE erp_orchestrator_requests_total counter\n")
            if not request.headers.get("authorization"):
                return httpx.Response(401)
            if request.url.path.endswith("/stream"):
                return httpx.Response(
                    chat_status, headers={"content-type": "text/event-stream"},
                    text=(
                        ": ping\n\nevent: token\ndata: " + json.dumps({"content": sse_answer})
                        + "\n\nevent: complete\ndata: " + json.dumps({
                            "final_answer": sse_answer, "verification_status": "VALID",
                            "resolved_company_id": sse_scope,
                        }) + "\n\n"
                    ),
                )
            return httpx.Response(chat_status, json={
                "final_answer": "Fixture", "verification_status": "VALID", "resolved_company_id": 3,
            })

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
                check_metrics=True,
            )
        metrics_request = next(request for request in self.requests if request.url.path == "/metrics")
        self.assertEqual(metrics_request.headers["x-internal-service-key"], "test-key")
        self.assertNotIn("authorization", metrics_request.headers)
        request = self.requests[-1]
        self.assertEqual(request.url.path, "/api/v1/chat/stream")
        self.assertEqual(request.headers["authorization"], "Bearer test-token")
        self.assertIn(b'"authorized_company_ids":[3]', request.content)
        self.assertIn(b'"user_roles":["inventory.view"]', request.content)
        printer.assert_not_called()


    def test_fails_when_sse_and_chat_disagree_on_scope(self):
        with self.transport(sse_scope=4) as client, self.assertRaisesRegex(SmokeError, "parity"):
            check_staging(
                client, expected_revision=SHA, service_key="test-key",
                read_query="Cek stok", user_token="test-token", company_id=3,
            )


    def test_fails_when_deterministic_answers_disagree(self):
        with self.transport(sse_answer="Different result") as client, self.assertRaisesRegex(SmokeError, "answer parity"):
            check_staging(
                client, expected_revision=SHA, service_key="test-key",
                read_query="Cek stok", user_token="test-token", company_id=3,
            )


class DeployCommonShellTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "POSIX bash is required")
    def test_image_revision_handles_large_env_and_duplicate_sha_under_pipefail(self):
        repo_root = Path(__file__).resolve().parents[2]
        common = repo_root / "scripts" / "deploy_common.sh"
        first_sha = "1" * 40
        second_sha = "2" * 40
        with tempfile.TemporaryDirectory() as tmp:
            fake_docker = Path(tmp) / "docker"
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                f"echo 'APP_GIT_SHA={first_sha}'\n"
                "for i in $(seq 1 4000); do echo \"PADDING_VAR_${i}=0123456789abcdef0123456789abcdef\"; done\n"
                f"echo 'APP_GIT_SHA={second_sha}'\n",
                encoding="utf-8",
            )
            fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IXUSR)
            env = {**os.environ, "PATH": f"{tmp}:{os.environ.get('PATH', '')}"}
            proc = subprocess.run(
                ["bash", "-c", f'set -euo pipefail; source "{common}"; image_revision dummy'],
                env=env, capture_output=True, text=True, check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), second_sha)
