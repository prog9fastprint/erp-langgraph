"""HTTP authentication, rate limiting, trust boundary, and agent ACL helpers."""

import hmac
import logging
import re
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException, Request, status

from app.core.config import settings
from app.core.rate_limit import build_rate_limit_key, chat_rate_limiter
from app.framework.spec import AgentSpec
from app.schemas.chat import ChatRequest

logger = logging.getLogger("api_main")


def extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    """Extract JWT token from an Authorization: Bearer <token> header."""
    if not authorization or not isinstance(authorization, str):
        return None
    match = re.match(r"^\s*Bearer\s+(.+?)\s*$", authorization, re.IGNORECASE)
    if not match:
        return None
    token = match.group(1).strip()
    return token or None


def verify_service_key(x_internal_service_key: str | None) -> bool:
    """Verify X-Internal-Service-Key in constant time and reject when required."""
    expected_key = (settings.INTERNAL_SERVICE_KEY or "").strip()
    provided_key = (x_internal_service_key or "").strip()
    service_key_verified = bool(
        expected_key and provided_key and hmac.compare_digest(provided_key.encode(), expected_key.encode())
    )

    if settings.REQUIRE_SERVICE_KEY and not service_key_verified:
        if not expected_key:
            logger.error(
                "REQUIRE_SERVICE_KEY is enabled but INTERNAL_SERVICE_KEY is not configured; denying request."
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: invalid or missing X-Internal-Service-Key.",
        )
    return service_key_verified


def resolve_and_validate_auth(
    payload: ChatRequest,
    authorization: Optional[str] = None,
    x_internal_service_key: Optional[str] = None,
) -> Tuple[Optional[str], bool]:
    """
    Resolve user JWT from body user_token or Authorization Bearer header,
    enforce dedicated INTERNAL_SERVICE_KEY trust (no ERP_API_TOKEN fallback),
    and reject missing user tokens in production/staging or when REQUIRE_USER_TOKEN is enabled.
    """
    service_key_verified = verify_service_key(x_internal_service_key)

    body_token = (payload.user_token or payload.auth_token or "").strip() or None
    header_token = extract_bearer_token(authorization)
    effective_token = body_token or header_token

    if settings.is_strict_user_token_required() and not effective_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required: valid user_token or Authorization Bearer header must be provided.",
        )

    return effective_token, service_key_verified


def enforce_chat_rate_limit(
    request: Request,
    payload: ChatRequest,
    effective_token: Optional[str],
    service_key_verified: bool,
) -> None:
    """Enforce per-user/token/IP sliding-window rate limit on chat endpoints."""
    if not settings.RATE_LIMIT_ENABLED:
        return

    client_host = request.client.host if request.client else None
    forwarded_for = request.headers.get("X-Forwarded-For")
    bucket_key = build_rate_limit_key(
        user_id=payload.user_id,
        effective_token=effective_token,
        client_host=client_host,
        forwarded_for=forwarded_for,
        service_key_verified=service_key_verified,
        trust_proxy_headers=bool(settings.TRUST_PROXY_HEADERS),
    )
    allowed, retry_after = chat_rate_limiter.check(
        key=bucket_key,
        limit=settings.RATE_LIMIT_MAX_REQUESTS,
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


def build_workflow_kwargs(
    payload: ChatRequest,
    effective_token: Optional[str],
    service_key_verified: bool = False,
) -> Dict[str, Any]:
    """Construct keyword arguments forwarded to the agent execution layer."""
    kwargs: Dict[str, Any] = {
        "user_query": payload.query,
        "user_token": effective_token,
        "company_id": payload.company_id,
        "thread_id": payload.thread_id,
        "company_id_explicit": ("company_id" in payload.model_fields_set),
    }
    if payload.company_ids is not None:
        kwargs["company_ids"] = payload.company_ids
    kwargs["service_key_verified"] = service_key_verified
    if service_key_verified:
        if payload.authorized_company_ids is not None:
            kwargs["authorized_company_ids"] = payload.authorized_company_ids
        if payload.user_roles is not None:
            kwargs["user_roles"] = payload.user_roles
    else:
        if payload.authorized_company_ids is not None or payload.user_roles is not None:
            logger.warning("Stripping unverified company grants and roles without verified X-Internal-Service-Key.")
        kwargs.update(authorized_company_ids=[], user_roles=[])
    if payload.history is not None:
        kwargs["history"] = payload.history
    if payload.auth_token is not None:
        kwargs["auth_token"] = payload.auth_token
    if payload.user_id is not None:
        kwargs["user_id"] = payload.user_id
    if payload.attachments is not None:
        kwargs["attachments"] = [a.model_dump() for a in payload.attachments]
    if payload.thread_attachments is not None:
        kwargs["thread_attachments"] = [a.model_dump() for a in payload.thread_attachments]
    return kwargs


def safe_company_ids(*sources: Any) -> list[int]:
    """Return deduplicated positive integer company IDs from the first populated source."""
    for source in sources:
        if isinstance(source, (list, tuple)):
            ids = list(dict.fromkeys(v for v in source if type(v) is int and v > 0))
            if ids:
                return ids
        elif type(source) is int and source > 0:
            return [source]
    return []


def enforce_agent_access_policy(spec: AgentSpec, context: dict, service_key_verified: bool) -> None:
    """Enforce declarative agent role and default-deny company scope policies."""
    if spec.required_roles:
        roles = set(context.get("user_roles") or ())
        if not service_key_verified or roles.isdisjoint({"admin", *spec.required_roles}):
            raise HTTPException(status_code=403, detail="Forbidden: missing required role for this agent.")

    if spec.preflight_hooks or spec.allow_unscoped_access is True:
        return
    granted = set(safe_company_ids(context.get("authorized_company_ids")))
    company_id = context.get("company_id")
    requested = list(context.get("company_ids") or ())
    if requested and (company_id is None or not context.get("company_id_explicit")):
        company_id = requested[0]
    if company_id is not None:
        requested.append(company_id)
    if (
        not service_key_verified or not requested
        or any(type(item) is not int or item <= 0 or item not in granted for item in requested)
    ):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: agent requires verified company scope or explicit preflight policy.",
        )
    context["company_id"] = company_id
