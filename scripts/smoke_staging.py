"""Check a staged FastPrint API revision, readiness, and its auth boundary."""

import argparse
import json
import os
import re
from urllib.parse import urlsplit

import httpx


class SmokeError(Exception):
    """A smoke check failed with a message safe to print."""


def _json_object(response: httpx.Response, check: str) -> dict:
    if response.status_code != 200:
        raise SmokeError(f"{check} returned HTTP {response.status_code}")
    try:
        result = response.json()
    except ValueError:
        raise SmokeError(f"{check} returned invalid JSON") from None
    if not isinstance(result, dict):
        raise SmokeError(f"{check} did not return an object")
    return result


def _stream_answer(client: httpx.Client, headers: dict, payload: dict) -> dict:
    with client.stream("POST", "/api/v1/chat/stream", headers=headers, json=payload) as response:
        if response.status_code != 200:
            raise SmokeError(f"authorized SSE read returned HTTP {response.status_code}")
        if response.headers.get("content-type", "").split(";", 1)[0] != "text/event-stream":
            raise SmokeError("authorized SSE read did not return an event stream")
        event, lines, tokens = "", [], []
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                lines.append(line[5:].lstrip(" "))
            elif not line:
                if event == "error":
                    raise SmokeError("authorized SSE read emitted an error")
                if event in {"token", "complete"}:
                    try:
                        data = json.loads("\n".join(lines))
                    except ValueError:
                        raise SmokeError("authorized SSE read emitted invalid JSON") from None
                    if not isinstance(data, dict):
                        raise SmokeError("authorized SSE read emitted an invalid event")
                    if event == "complete":
                        if not tokens or "".join(tokens) != data.get("final_answer"):
                            raise SmokeError("SSE token parity with the completed answer failed")
                        return data
                    content = data.get("content")
                    if not isinstance(content, str):
                        raise SmokeError("authorized SSE read emitted an invalid token")
                    tokens.append(content)
                event, lines = "", []
    raise SmokeError("authorized SSE read did not complete")


def check_staging(
    client: httpx.Client,
    *,
    expected_revision: str,
    service_key: str,
    read_query: str = "",
    user_token: str = "",
    company_id: int | None = None,
    user_roles: tuple[str, ...] = (),
    check_metrics: bool = False,
) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", expected_revision):
        raise SmokeError("Expected revision must be a full Git SHA")
    if not service_key:
        raise SmokeError("Set SMOKE_SERVICE_KEY to check the user-token boundary")
    if read_query and (not user_token or type(company_id) is not int or company_id < 1):
        raise SmokeError("Optional read requires SMOKE_USER_TOKEN and a positive SMOKE_COMPANY_ID")

    health = _json_object(client.get("/health"), "liveness")
    if health.get("status") != "healthy":
        raise SmokeError("liveness did not report healthy")
    if health.get("revision") != expected_revision:
        raise SmokeError("liveness revision does not match the expected commit")
    readiness = _json_object(client.get("/health/ready"), "readiness")
    if readiness.get("status") != "ready":
        raise SmokeError("readiness did not report ready")

    headers = {"X-Internal-Service-Key": service_key}
    for path in ("/api/v1/chat", "/api/v1/chat/stream"):
        payload = {"query": "Halo"}
        missing_key = client.post(path, json=payload)
        if missing_key.status_code != 403:
            raise SmokeError(f"{path} did not reject the missing service key with HTTP 403")
        missing_token = client.post(path, headers=headers, json=payload)
        if missing_token.status_code != 401:
            raise SmokeError(f"{path} did not reject the missing user token with HTTP 401")

    if check_metrics:
        response = client.get("/metrics", headers=headers)
        if response.status_code != 200:
            raise SmokeError(f"metrics returned HTTP {response.status_code}")
        if "# TYPE erp_orchestrator_requests_total counter" not in response.text.splitlines():
            raise SmokeError("metrics did not expose the request counter")

    if read_query:
        read_headers = {**headers, "Authorization": f"Bearer {user_token}"}
        payload = {
            "query": read_query,
            "company_id": company_id,
            "authorized_company_ids": [company_id],
            "user_roles": list(user_roles),
        }
        response = client.post("/api/v1/chat", headers=read_headers, json=payload)
        result = _json_object(response, "authorized read")
        if result.get("verification_status") not in {"VALID", "EMPTY"} or not result.get("final_answer"):
            raise SmokeError("authorized read did not return a verified answer")
        streamed = _stream_answer(client, read_headers, payload)
        for key in ("verification_status", "resolved_company_id", "resolved_company_ids"):
            if result.get(key) != streamed.get(key):
                raise SmokeError("SSE parity with chat verification or company scope failed")
        if result["final_answer"] != streamed["final_answer"]:
            raise SmokeError("SSE and chat answer parity failed for the deterministic read")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Staging orchestrator URL")
    parser.add_argument("revision", help="Full SHA of the tested commit")
    parser.add_argument(
        "--check-metrics", action=argparse.BooleanOptionalAction, default=True,
        help="Check authenticated Prometheus exposition (enabled by default)",
    )
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error("base_url must be a service URL without credentials, query, or fragment")

    try:
        raw_company = os.getenv("SMOKE_COMPANY_ID", "")
        with httpx.Client(base_url=args.base_url, timeout=30, follow_redirects=False) as client:
            check_staging(
                client,
                expected_revision=args.revision,
                service_key=os.getenv("SMOKE_SERVICE_KEY", ""),
                read_query=os.getenv("SMOKE_READ_QUERY", ""),
                user_token=os.getenv("SMOKE_USER_TOKEN", ""),
                company_id=int(raw_company) if raw_company else None,
                user_roles=tuple(os.getenv("SMOKE_USER_ROLES", "").split()),
                check_metrics=args.check_metrics,
            )
    except ValueError:
        print("FAIL: Invalid smoke configuration")
        return 1
    except httpx.HTTPError:
        print("FAIL: Could not complete the staging HTTP checks")
        return 1
    except SmokeError as exc:
        print(f"FAIL: {exc}")
        return 1
    print("Staging smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
