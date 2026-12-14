"""Authentication middleware for the local agent API.

Token verification is `fast-fail closed` when auth is enabled:
1. service-to-service ``X-Internal-Key`` (constant-time comparison with INTERNAL_API_KEY)
2. bearer token, accepted only when one of:
   a. explicitly listed in ALLOWED_BEARER_TOKENS (or ``*``)
   b. a live Sa-Token session in the shared Redis (``satoken:login:token:<token>``)
   c. an HMAC-signed, expiring token issued by ``create_agent_token``
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.middleware.base import BaseHTTPMiddleware

from src.config import settings
from src.utils import logger

_SA_TOKEN_KEY_PREFIX = "satoken:login:token:"


def _b64url_decode(raw: str) -> bytes:
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def create_agent_token(subject: str, ttl_seconds: int = 3600) -> str:
    """Issue an expiring signed token (used by scripts / tests / internal callers)."""
    secret = str(getattr(settings, "INTERNAL_API_KEY", "") or settings.INTERNAL_SERVICE_TOKEN or "")
    if not secret:
        raise RuntimeError("INTERNAL_API_KEY or INTERNAL_SERVICE_TOKEN must be set to issue tokens")
    payload = {"sub": subject, "exp": int(time.time()) + ttl_seconds, "iat": int(time.time())}
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = _b64url_encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{signature}"


class AuthMiddleware(BaseHTTPMiddleware):
    """Require a verified bearer token unless the request is explicitly public."""

    PUBLIC_PATHS = {
        "/",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/api/v1/health",
        "/api/v1/health/ready",
        "/api/v1/health/live",
    }

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        if path in self.PUBLIC_PATHS or path.startswith("/api/v1/health"):
            return await call_next(request)

        if not settings.AUTH_REQUIRED_IN_PRODUCTION or settings.DEBUG:
            return await call_next(request)

        auth_header = request.headers.get("Authorization")
        if not auth_header:
            internal_key = request.headers.get("X-Internal-Key")
            if internal_key and self._verify_internal_key(internal_key):
                return await call_next(request)
            raise HTTPException(status_code=401, detail="Missing authorization header")

        try:
            scheme, token = auth_header.split()
        except ValueError as exc:
            raise HTTPException(status_code=401, detail="Invalid authorization header") from exc

        if scheme.lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid authentication scheme")

        if not self._verify_token(token):
            raise HTTPException(status_code=401, detail="Invalid token")

        return await call_next(request)

    def _verify_token(self, token: str) -> bool:
        if self._verify_whitelist(token):
            return True
        if self._verify_sa_token(token):
            return True
        return self._verify_signed_token(token)

    @staticmethod
    def _verify_whitelist(token: str) -> bool:
        allowed = settings.allowed_bearer_tokens
        if "*" in allowed:
            return True
        return any(hmac.compare_digest(token, candidate) for candidate in allowed)

    @staticmethod
    def _verify_sa_token(token: str) -> bool:
        """Check the shared Sa-Token Redis session used by the Java auth service."""
        try:
            import redis

            client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD or None,
                socket_connect_timeout=1,
                socket_timeout=1,
            )
            alive = client.exists(_SA_TOKEN_KEY_PREFIX + token) > 0
            client.close()
            return alive
        except Exception as exc:  # noqa: BLE001 - Redis down means Sa-Token cannot be verified
            logger.debug("Sa-Token verification skipped: {}", exc)
            return False

    @staticmethod
    def _verify_signed_token(token: str) -> bool:
        secret = str(
            getattr(settings, "INTERNAL_API_KEY", "")
            or settings.INTERNAL_SERVICE_TOKEN
            or ""
        )
        if not secret:
            return False
        parts = token.split(".")
        if len(parts) != 2:
            return False
        body, signature = parts
        try:
            expected = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
            if not hmac.compare_digest(expected, _b64url_decode(signature)):
                return False
            payload = json.loads(_b64url_decode(body))
            exp = payload.get("exp")
            if exp is not None and float(exp) < time.time():
                return False
            return bool(payload.get("sub"))
        except Exception:  # noqa: BLE001 - malformed token is simply invalid
            return False

    @staticmethod
    def _verify_internal_key(key: str) -> bool:
        expected = getattr(settings, "INTERNAL_API_KEY", None)
        return bool(expected) and hmac.compare_digest(str(key), str(expected))


class OptionalAuthBearer(HTTPBearer):
    """Optional bearer auth dependency for route-level use."""

    def __init__(self, auto_error: bool = False):
        super().__init__(auto_error=auto_error)

    async def __call__(self, request: Request) -> Optional[HTTPAuthorizationCredentials]:
        try:
            return await super().__call__(request)
        except HTTPException:
            return None


optional_auth = OptionalAuthBearer()
