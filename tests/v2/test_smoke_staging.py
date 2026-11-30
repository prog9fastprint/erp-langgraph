"""Exercise deployment smoke checks without contacting a live service."""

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
