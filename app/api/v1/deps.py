"""Shared FastAPI dependencies for authentication, DB sessions, and rate limiting."""
from __future__ import annotations

import uuid
import ipaddress

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import ForbiddenError, UnauthorizedError
from app.core.middleware import SlidingWindowRateLimiter
from app.core.security import decode_access_token
from app.db.session import get_db
from app.models.user import User
from app.services.user_service import get_user_by_id

bearer_scheme = HTTPBearer(auto_error=False)

auth_rate_limiter = SlidingWindowRateLimiter(
    max_requests=settings.AUTH_RATE_LIMIT_PER_MINUTE,
    window_seconds=60,
)
analyze_rate_limiter = SlidingWindowRateLimiter(
    max_requests=settings.ANALYZE_RATE_LIMIT_PER_MINUTE,
    window_seconds=60,
)


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    trusted_networks = [
        ipaddress.ip_network(network.strip(), strict=False)
        for network in settings.TRUSTED_PROXY_IPS.split(",")
        if network.strip()
    ]
    try:
        peer_ip = ipaddress.ip_address(peer)
        trusted = any(peer_ip in network for network in trusted_networks)
    except ValueError:
        trusted = False
    forwarded = request.headers.get("X-Forwarded-For")
    if not trusted or not forwarded:
        return peer

    # Proxies append addresses to X-Forwarded-For. Walk from the proxy side and
    # use the first untrusted hop, ignoring any client-supplied left-hand values.
    hops = [part.strip() for part in forwarded.split(",") if part.strip()]
    for hop in reversed(hops):
        try:
            hop_ip = ipaddress.ip_address(hop)
        except ValueError:
            continue
        if not any(hop_ip in network for network in trusted_networks):
            return str(hop_ip)
    return peer


def rate_limit_auth(request: Request) -> None:
    auth_rate_limiter.check(f"auth:{_client_ip(request)}")


def rate_limit_analyze(request: Request) -> None:
    analyze_rate_limiter.check(f"analyze:{_client_ip(request)}")


def get_authenticated_account(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise UnauthorizedError(
            message="Missing Bearer authentication token.",
            code="MISSING_TOKEN",
        )

    payload = decode_access_token(credentials.credentials)
    try:
        user_id = uuid.UUID(str(payload["sub"]))
        session_id = uuid.UUID(str(payload["sid"])) if "sid" in payload else None
    except (ValueError, KeyError) as exc:
        raise UnauthorizedError(
            message="Invalid token subject.",
            code="INVALID_TOKEN",
        ) from exc

    user = get_user_by_id(db, user_id, session_id)
    if user is None or not user.is_active:
        raise UnauthorizedError(
            message="User account not found or inactive.",
            code="ACCOUNT_UNAVAILABLE",
        )
    # Older tokens have no session ID. Reject them after an account change.
    if session_id is None and user.updated_at > user.created_at and payload.get("iat", 0) <= user.updated_at.timestamp():
        raise UnauthorizedError("Please sign in again.")
    # A change in privileges always requires a fresh login.
    if set(payload.get("roles", [])) != {link.role.code for link in user.role_links}:
        raise ForbiddenError("Account permissions changed. Sign in again.")
    return user


def get_current_user(user: User = Depends(get_authenticated_account)) -> User:
    if not user.has_only_role("USER"):
        raise ForbiddenError("Mobile user account required.")
    return user
