"""HttpOnly signed cookie authentication for private SSH-tunnel / live SSE endpoints."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request, Response

SESSION_COOKIE_NAME = "quat_session"
DEFAULT_COOKIE_MAX_AGE_SECONDS = 12 * 3600


@dataclass(frozen=True)
class LiveAuthConfig:
    """Configuration for HttpOnly cookie auth on ``/live/*`` (and SSE ``EventSource``)."""

    token: str | None
    cookie_secure: bool = False
    cookie_max_age_seconds: int = DEFAULT_COOKIE_MAX_AGE_SECONDS

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    @classmethod
    def from_env(cls) -> LiveAuthConfig:
        raw_token = os.environ.get("QUAT_API_AUTH_TOKEN", "").strip()
        raw_secure = os.environ.get("QUAT_API_COOKIE_SECURE", "0").strip().lower()
        return cls(
            token=raw_token or None,
            cookie_secure=raw_secure in {"1", "true", "yes"},
        )


def _sign_session(token: str, expires_at: int) -> str:
    payload = str(expires_at).encode("utf-8")
    digest = hmac.new(token.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"{expires_at}.{digest}"


def verify_session_cookie(cookie_value: str | None, *, token: str) -> bool:
    """Constant-time validation of HMAC-signed ``expires_at.hmac`` cookie value."""
    if not cookie_value or "." not in cookie_value:
        return False
    exp_str, _sig = cookie_value.split(".", 1)
    if not exp_str.isdigit():
        return False
    expires_at = int(exp_str)
    if expires_at <= int(time.time()):
        return False
    expected = _sign_session(token, expires_at)
    return hmac.compare_digest(cookie_value, expected)


def set_session_cookie(response: Response, cfg: LiveAuthConfig) -> None:
    """Attach an ``HttpOnly; SameSite=Strict`` cookie compatible with browser EventSource."""
    if not cfg.token:
        raise RuntimeError("Cannot issue session cookie when QUAT_API_AUTH_TOKEN is unset.")
    expires_at = int(time.time()) + cfg.cookie_max_age_seconds
    value = _sign_session(cfg.token, expires_at)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=value,
        max_age=cfg.cookie_max_age_seconds,
        httponly=True,
        samesite="strict",
        secure=cfg.cookie_secure,
        path="/",
    )


def clear_session_cookie(response: Response, cfg: LiveAuthConfig) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="strict",
        secure=cfg.cookie_secure,
    )


def verify_login_token(provided: str, cfg: LiveAuthConfig) -> bool:
    if not cfg.token:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), cfg.token.encode("utf-8"))


def is_request_authenticated(request: Request, cfg: LiveAuthConfig) -> bool:
    if not cfg.enabled or cfg.token is None:
        return False
    return verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME), token=cfg.token)


def require_live_auth(request: Request, cfg: LiveAuthConfig) -> None:
    """Fail-closed guard for ``/live/*`` routes (always requires valid HttpOnly cookie)."""
    if not cfg.enabled:
        raise HTTPException(
            status_code=503,
            detail="Live endpoints disabled: set QUAT_API_AUTH_TOKEN to enable private access.",
        )
    if not is_request_authenticated(request, cfg):
        raise HTTPException(
            status_code=401,
            detail="Authentication required (missing or expired HttpOnly session cookie).",
        )
