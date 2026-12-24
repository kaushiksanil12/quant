"""Strictly read-only market-data wrapper around the official ``kotakneoapi`` SDK.

This module intentionally exposes ONLY market-data, scrip-master, quote, option-chain,
historical-candle, authentication (2FA), and WebSocket feed streaming interfaces.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr

from backend.broker.kotak.config import (
    AuthCheckItem,
    AuthDiagnosticReport,
    KotakCredentialError,
    KotakCredentials,
    inspect_credentials_format,
    parse_dotenv_file,
    prompt_totp,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KotakSessionMetadata:
    """Non-secret 2FA session routing metadata populated after ``totp_validate``."""

    authenticated_2fa: bool = False
    data_center: str | None = None
    base_url: str | None = None
    feed_url: str | None = None
    expires_at_epoch: int | None = None
    has_trading_token: bool = False
    has_trading_sid: bool = False


class _PersistedTradingSession(BaseModel):
    """Git-ignored cached Step 2b session credentials (TRADING_TOKEN, TRADING_SID, BASE_URL)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trading_token: SecretStr
    trading_sid: SecretStr
    base_url: str | None = None
    feed_url: str | None = None
    data_center: str | None = None
    expires_at_epoch: int | None = None
    ucc: str | None = None


def _extract_jwt_exp(token: str) -> int | None:
    """Decode JWT payload without signature check to inspect ``exp`` epoch if present."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload_b64 = parts[1]
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(decoded.decode("utf-8"))
    except Exception:
        return None
    raw_exp = payload.get("exp") if isinstance(payload, dict) else None
    if isinstance(raw_exp, (int, float)):
        return int(raw_exp)
    return None


@dataclass(frozen=True)
class SdkAuthRequirement:
    """Documents SDK-level authentication requirements verified from ``kotakneoapi==3.0.13``."""

    method_name: str
    auth_tier: Literal["token_only", "totp_mpin_2fa"]
    notes: str


AUTH_REQUIREMENTS: tuple[SdkAuthRequirement, ...] = (
    SdkAuthRequirement(
        method_name="scrip_master",
        auth_tier="token_only",
        notes=(
            "Uses Authorization=consumer_key in SDK; cluster accounts (e.g. E43) require "
            "2FA first to resolve BASE_URL."
        ),
    ),
    SdkAuthRequirement(
        method_name="search_scrip",
        auth_tier="token_only",
        notes="Registered in SDK with Authorization=consumer_key only.",
    ),
    SdkAuthRequirement(
        method_name="quotes",
        auth_tier="token_only",
        notes="Calls /script-details/1.0/quotes/neosymbol with consumer_key (max 50 tokens/call).",
    ),
    SdkAuthRequirement(
        method_name="expiries",
        auth_tier="token_only",
        notes="Calls option/expiry endpoint with Authorization=consumer_key.",
    ),
    SdkAuthRequirement(
        method_name="option_chain",
        auth_tier="token_only",
        notes="Calls option/chain endpoint with Authorization=consumer_key.",
    ),
    SdkAuthRequirement(
        method_name="historical_data",
        auth_tier="token_only",
        notes="Calls historical candle endpoint with Authorization=consumer_key.",
    ),
    SdkAuthRequirement(
        method_name="totp_login",
        auth_tier="totp_mpin_2fa",
        notes="Step 1 of 2FA: sends mobile_number, ucc, and interactive 6-digit TOTP.",
    ),
    SdkAuthRequirement(
        method_name="totp_validate",
        auth_tier="totp_mpin_2fa",
        notes="Step 2 of 2FA: sends mpin and receives session token, sid, base_url, and WS URL.",
    ),
    SdkAuthRequirement(
        method_name="create_websocket",
        auth_tier="totp_mpin_2fa",
        notes="Requires completed 2FA session (edit_token + edit_sid) for SFeedWebSocket.",
    ),
)


class KotakDataClientError(RuntimeError):
    """Raised on Kotak Neo data client authentication or HTTP/API errors."""


@runtime_checkable
class MarketDataSdkProtocol(Protocol):
    """Structural protocol for the underlying read-only NeoAPI surface."""

    def scrip_master(self, exchange_segment: str | None = None) -> str | dict[str, Any]:
        """Return scrip master CSV URLs for the requested exchange segment."""
        ...

    def search_scrip(
        self,
        exchange_segment: str = "",
        symbol: str = "",
        expiry: str | None = None,
        option_type: str | None = None,
        strike_price: str | None = None,
        ignore_50multiple: bool = True,
    ) -> dict[str, Any]:
        """Search scrips matching underlying/expiry/strike filters."""
        ...

    def quotes(
        self,
        instrument_tokens: list[dict[str, str]] | None = None,
        quote_type: str | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Return REST L1 quote snapshots (Kotak live API returns a list of quote dicts)."""
        ...

    def expiries(
        self,
        exchange: str,
        underlying: str,
        instrument_type: str | None = None,
    ) -> dict[str, Any]:
        """Return available derivative expiry dates."""
        ...

    def option_chain(
        self,
        exchange: str,
        underlying: str,
        expiry: str | None = None,
        instrument_type: str | None = None,
        count: int | None = None,
    ) -> dict[str, Any]:
        """Return option chain snapshot."""
        ...

    def historical_data(
        self,
        neosymbol: str,
        interval: str,
        from_date: str,
        to_date: str,
    ) -> dict[str, Any]:
        """Return historical OHLCV(+OI) candles for a neosymbol."""
        ...

    def totp_login(
        self,
        mobile_number: str | None = None,
        ucc: str | None = None,
        totp: str | None = None,
    ) -> dict[str, Any]:
        """Initiate 2FA session with TOTP."""
        ...

    def totp_validate(self, mpin: str | None = None) -> dict[str, Any]:
        """Finalize 2FA session with MPIN."""
        ...

    def create_websocket(self, url: str | None = None, **kwargs: Any) -> Any:
        """Create SFeedWebSocket instance using authenticated session state."""
        ...


def configure_sdk_safe_logging() -> None:
    """Suppress third-party SDK file and error body logs so secrets never hit disk or stdout."""
    os.environ["NEO_LOG_FILE_ENABLED"] = "false"
    from neo_api_client.logger import setup_logging

    setup_logging(level="CRITICAL", file_enabled=False)


def _create_default_neo_api(
    credentials: KotakCredentials,
    environment: str,
) -> MarketDataSdkProtocol:
    configure_sdk_safe_logging()
    from neo_api_client.neo_api import NeoAPI

    sdk: Any = NeoAPI(
        consumer_key=credentials.consumer_key.get_secret_value(),
        environment=environment,
        http2=True,
    )
    return sdk  # type: ignore[no-any-return]


def _redact_secrets(text: str, secrets: tuple[str, ...]) -> str:
    redacted = text
    for sec in secrets:
        if sec:
            redacted = redacted.replace(sec, "***")
    return redacted


def _check_sdk_error_dict(
    response: Any,
    context: str,
    *,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise KotakDataClientError(f"{context} returned unexpected payload type {type(response)}.")
    if "Error" in response:
        detail = _redact_secrets(str(response["Error"]).strip(), secrets)
        raise KotakDataClientError(f"{context} failed: {detail}")
    raw_err = response.get("error")
    has_error = raw_err is True or (bool(raw_err) and "data" not in response)
    if has_error:
        detail_obj = response.get("message") or response.get("errMsg") or raw_err
        detail = _redact_secrets(str(detail_obj).strip(), secrets)
        if "consumer key" in detail.lower() and "invalid" in detail.lower():
            detail = (
                f"{detail} Check NEO_CONSUMER_KEY in QUAT_DATA_ROOT/secrets/kotak_neo.env "
                "(copy the active Trade API Token from Kotak Neo app/web -> More -> Trade API, "
                "and verify prod vs uat environment)."
            )
        raise KotakDataClientError(f"{context} failed: {detail}")
    return response


class KotakDataOnlyClient:
    """Data-only Kotak Neo client exposing market data and WS streaming without execution APIs."""

    def __init__(
        self,
        credentials: KotakCredentials,
        *,
        environment: str = "prod",
        sdk_client: MarketDataSdkProtocol | None = None,
        http_get_fn: Callable[[str], str] | None = None,
    ) -> None:
        self._credentials = credentials
        self._environment = environment
        self._sdk: MarketDataSdkProtocol = (
            _create_default_neo_api(credentials, environment)
            if sdk_client is None
            else sdk_client
        )
        self._http_get_fn = http_get_fn
        self._authenticated_2fa = False
        self._trading_token: SecretStr | None = None
        self._trading_sid: SecretStr | None = None
        self._session_metadata = KotakSessionMetadata()

    def __repr__(self) -> str:
        """Never expose credentials or session state."""
        return (
            f"KotakDataOnlyClient(environment={self._environment!r}, "
            f"authenticated_2fa={self._authenticated_2fa}, "
            f"data_center={self._session_metadata.data_center!r})"
        )

    @property
    def is_authenticated_2fa(self) -> bool:
        """Return True after both ``totp_login`` and ``totp_validate`` succeeded."""
        return self._authenticated_2fa

    @property
    def session_metadata(self) -> KotakSessionMetadata:
        """Return non-secret session routing metadata (data_center, base_url, feed_url)."""
        return self._session_metadata

    def _secrets_tuple(self) -> tuple[str, ...]:
        secrets = [
            self._credentials.consumer_key.get_secret_value(),
            self._credentials.mobile_number.get_secret_value(),
            self._credentials.ucc.get_secret_value(),
            self._credentials.mpin.get_secret_value(),
        ]
        if self._trading_token is not None:
            secrets.append(self._trading_token.get_secret_value())
        if self._trading_sid is not None:
            secrets.append(self._trading_sid.get_secret_value())
        return tuple(secrets)

    def apply_trading_session(
        self,
        *,
        trading_token: str,
        trading_sid: str,
        base_url: str | None = None,
        feed_url: str | None = None,
        data_center: str | None = None,
        expires_at_epoch: int | None = None,
    ) -> None:
        """Install TRADING_TOKEN (Auth), TRADING_SID (Sid), and BASE_URL on SDK + HTTP session."""
        clean_token = trading_token.strip()
        clean_sid = trading_sid.strip()
        if not clean_token or not clean_sid:
            raise KotakDataClientError(
                "Trading session requires non-empty trading_token and trading_sid."
            )
        clean_base = base_url.strip().rstrip("/") if base_url and base_url.strip() else None
        clean_feed = feed_url.strip() if feed_url and feed_url.strip() else None
        clean_dc = data_center.strip() if data_center and data_center.strip() else None
        exp = expires_at_epoch if expires_at_epoch is not None else _extract_jwt_exp(clean_token)

        self._trading_token = SecretStr(clean_token)
        self._trading_sid = SecretStr(clean_sid)

        api_client = getattr(self._sdk, "api_client", None)
        if api_client is not None:
            cfg = getattr(api_client, "configuration", None)
            if cfg is not None:
                cfg.edit_token = clean_token
                cfg.edit_sid = clean_sid
                if clean_base is not None:
                    cfg.base_url = clean_base
                if clean_feed is not None:
                    cfg.feed_url = clean_feed
                if clean_dc is not None:
                    cfg.data_center = clean_dc
                cfg.ucc = self._credentials.ucc.get_secret_value()

            rest_client = getattr(api_client, "rest_client", None)
            session = getattr(rest_client, "session", None)
            session_headers = getattr(session, "headers", None)
            if session_headers is not None and hasattr(session_headers, "update"):
                session_headers.update({"Auth": clean_token, "Sid": clean_sid})

        self._session_metadata = KotakSessionMetadata(
            authenticated_2fa=True,
            data_center=clean_dc,
            base_url=clean_base,
            feed_url=clean_feed,
            expires_at_epoch=exp,
            has_trading_token=True,
            has_trading_sid=True,
        )
        self._authenticated_2fa = True

    def save_session(self, session_path: Path) -> None:
        """Persist git-ignored Step 2b session values atomically for same-day reuse."""
        if self._trading_token is None or self._trading_sid is None:
            raise KotakDataClientError("No active trading session to persist.")
        payload = {
            "trading_token": self._trading_token.get_secret_value(),
            "trading_sid": self._trading_sid.get_secret_value(),
            "base_url": self._session_metadata.base_url,
            "feed_url": self._session_metadata.feed_url,
            "data_center": self._session_metadata.data_center,
            "expires_at_epoch": self._session_metadata.expires_at_epoch,
            "ucc": self._credentials.ucc.get_secret_value(),
        }
        session_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = session_path.with_suffix(f"{session_path.suffix}.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(session_path)
        with contextlib.suppress(OSError):
            os.chmod(session_path, 0o600)
        logger.info(
            "Saved reusable Kotak session metadata to %s (data_center=%s, base_url=%s).",
            session_path,
            self._session_metadata.data_center,
            self._session_metadata.base_url,
        )

    def restore_session(
        self,
        session_path: Path,
        *,
        now_epoch: int | None = None,
        min_remaining_sec: int = 60,
    ) -> bool:
        """Restore cached session if present, matching UCC, and not near expiry."""
        if not session_path.exists():
            return False
        try:
            stored = _PersistedTradingSession.model_validate_json(
                session_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            logger.warning("Ignoring unreadable cached session %s: %s", session_path, exc)
            return False

        expected_ucc = self._credentials.ucc.get_secret_value()
        if stored.ucc and stored.ucc != expected_ucc:
            logger.info("Cached session belongs to a different UCC; ignoring.")
            return False

        now = int(time.time()) if now_epoch is None else now_epoch
        if (
            stored.expires_at_epoch is not None
            and stored.expires_at_epoch <= now + min_remaining_sec
        ):
            logger.info("Cached Kotak session expired; re-authenticating with TOTP.")
            return False

        self.apply_trading_session(
            trading_token=stored.trading_token.get_secret_value(),
            trading_sid=stored.trading_sid.get_secret_value(),
            base_url=stored.base_url,
            feed_url=stored.feed_url,
            data_center=stored.data_center,
            expires_at_epoch=stored.expires_at_epoch,
        )
        logger.info(
            "Restored active Kotak session (data_center=%s, base_url=%s).",
            self._session_metadata.data_center,
            self._session_metadata.base_url,
        )
        return True

    def authenticate_2fa(
        self,
        *,
        totp: str | None = None,
        input_fn: Callable[[str], str] | None = None,
    ) -> None:
        """Complete 2FA login using ``.env`` credentials and interactive 6-digit TOTP."""
        code = prompt_totp(input_fn=input_fn) if totp is None else totp.strip()
        if len(code) != 6 or not code.isdigit():
            raise KotakCredentialError("Invalid TOTP: expected 6 numeric digits.")

        secrets = self._secrets_tuple()
        login_resp = self._sdk.totp_login(
            mobile_number=self._credentials.mobile_number.get_secret_value(),
            ucc=self._credentials.ucc.get_secret_value(),
            totp=code,
        )
        _check_sdk_error_dict(login_resp, "totp_login", secrets=secrets)

        validate_resp = self._sdk.totp_validate(
            mpin=self._credentials.mpin.get_secret_value(),
        )
        checked_validate = _check_sdk_error_dict(validate_resp, "totp_validate", secrets=secrets)
        v_data = checked_validate.get("data")
        if isinstance(v_data, dict):
            token = str(v_data.get("token") or "").strip()
            sid = str(v_data.get("sid") or "").strip()
            if not (token and sid):
                raise KotakDataClientError(
                    "totp_validate succeeded without returning session token/sid."
                )
            base_url = str(v_data.get("baseUrl") or "").strip() or None
            feed_url = str(v_data.get("feedUrl") or "").strip() or None
            data_center = str(v_data.get("dataCenter") or "").strip() or None
            self.apply_trading_session(
                trading_token=token,
                trading_sid=sid,
                base_url=base_url,
                feed_url=feed_url,
                data_center=data_center,
            )
        else:
            self._session_metadata = KotakSessionMetadata(authenticated_2fa=True)
            self._authenticated_2fa = True

        logger.info(
            "Kotak Neo 2FA session established (env=%s, data_center=%s, base_url=%s, feed_url=%s).",
            self._environment,
            self._session_metadata.data_center,
            self._session_metadata.base_url,
            self._session_metadata.feed_url,
        )

    def _call_sdk_dict(self, context: str, call: Callable[[], Any]) -> dict[str, Any]:
        try:
            raw = call()
        except Exception as exc:
            detail = _redact_secrets(str(exc).strip(), self._secrets_tuple())
            raise KotakDataClientError(f"{context} failed: {detail}") from exc
        return _check_sdk_error_dict(raw, context, secrets=self._secrets_tuple())

    def get_scrip_master_urls(self, exchange_segment: str = "nse_fo") -> list[str]:
        """Fetch scrip master CSV URL(s) (token-only endpoint in SDK)."""
        try:
            payload = self._sdk.scrip_master(exchange_segment=exchange_segment)
        except Exception as exc:
            detail = _redact_secrets(str(exc).strip(), self._secrets_tuple())
            raise KotakDataClientError(
                f"scrip_master({exchange_segment}) failed: {detail}"
            ) from exc
        if isinstance(payload, str):
            return [payload] if payload.strip() else []
        if isinstance(payload, dict):
            checked = _check_sdk_error_dict(
                payload,
                f"scrip_master({exchange_segment})",
                secrets=self._secrets_tuple(),
            )
            data = checked.get("data", checked)
            if isinstance(data, dict) and isinstance(data.get("filesPaths"), list):
                return [str(u) for u in data["filesPaths"] if str(u).strip()]
            if isinstance(checked.get("filesPaths"), list):
                return [str(u) for u in checked["filesPaths"] if str(u).strip()]
        raise KotakDataClientError(
            f"Unexpected scrip_master payload structure for {exchange_segment}: {type(payload)}"
        )

    def download_text(self, url: str, *, timeout_sec: float = 30.0) -> str:
        """Download raw text content (used for public scrip master CSV URLs)."""
        if self._http_get_fn is not None:
            return self._http_get_fn(url)
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.text

    def get_quotes(
        self,
        instrument_tokens: list[dict[str, str]],
        *,
        quote_type: str = "all",
    ) -> dict[str, Any]:
        """Fetch REST quote snapshot (token-only in SDK, max 50 tokens per request).

        Kotak's live ``quotes`` endpoint returns a bare ``list`` of quote dicts; wrap list
        responses as ``{"data": raw}`` so callers receive a uniform dict envelope.
        """
        if len(instrument_tokens) > 50:
            raise ValueError("Kotak Neo quotes endpoint accepts at most 50 tokens per call.")
        try:
            raw = self._sdk.quotes(instrument_tokens=instrument_tokens, quote_type=quote_type)
        except Exception as exc:
            detail = _redact_secrets(str(exc).strip(), self._secrets_tuple())
            raise KotakDataClientError(f"quotes failed: {detail}") from exc
        if isinstance(raw, list):
            return {"data": raw}
        return _check_sdk_error_dict(raw, "quotes", secrets=self._secrets_tuple())

    def get_expiries(
        self,
        *,
        exchange: str = "nse_fo",
        underlying: str = "NIFTY",
        instrument_type: str | None = "option",
    ) -> dict[str, Any]:
        """Fetch derivative expiries (token-only in SDK)."""
        return self._call_sdk_dict(
            f"expiries({exchange}, {underlying})",
            lambda: self._sdk.expiries(
                exchange=exchange,
                underlying=underlying,
                instrument_type=instrument_type,
            ),
        )

    def search_scrip(
        self,
        *,
        exchange_segment: str = "nse_fo",
        symbol: str = "NIFTY",
        expiry: str | None = None,
        option_type: str | None = None,
        strike_price: str | None = None,
        ignore_50multiple: bool = True,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Search scrips from the cached/live scrip master (token-only in SDK)."""
        context = f"search_scrip({exchange_segment}, {symbol})"
        try:
            raw = self._sdk.search_scrip(
                exchange_segment=exchange_segment,
                symbol=symbol,
                expiry=expiry,
                option_type=option_type,
                strike_price=strike_price,
                ignore_50multiple=ignore_50multiple,
            )
        except Exception as exc:
            detail = _redact_secrets(str(exc).strip(), self._secrets_tuple())
            raise KotakDataClientError(f"{context} failed: {detail}") from exc
        if isinstance(raw, list):
            return raw
        return _check_sdk_error_dict(raw, context, secrets=self._secrets_tuple())

    def get_option_chain(
        self,
        *,
        exchange: str = "nse_fo",
        underlying: str = "NIFTY",
        expiry: str | None = None,
        instrument_type: str | None = "option",
        count: int | None = None,
    ) -> dict[str, Any]:
        """Fetch option chain snapshot (token-only in SDK)."""
        return self._call_sdk_dict(
            f"option_chain({underlying}, {expiry})",
            lambda: self._sdk.option_chain(
                exchange=exchange,
                underlying=underlying,
                expiry=expiry,
                instrument_type=instrument_type,
                count=count,
            ),
        )

    def get_historical_data(
        self,
        *,
        neosymbol: str,
        interval: str,
        from_date: str,
        to_date: str,
    ) -> dict[str, Any]:
        """Fetch historical OHLCV(+OI) candles (token-only in SDK)."""
        return self._call_sdk_dict(
            f"historical_data({neosymbol}, {interval})",
            lambda: self._sdk.historical_data(
                neosymbol=neosymbol,
                interval=interval,
                from_date=from_date,
                to_date=to_date,
            ),
        )

    def create_feed_websocket(
        self,
        *,
        reconnect_delay: int = 3,
        max_reconnect_attempts: int = 10,
        max_connect_retries: int = 3,
        ping_interval: int = 20,
        max_subscriptions: int = 120,
    ) -> Any:
        """Create authenticated ``SFeedWebSocket`` context manager (requires 2FA)."""
        if not self._authenticated_2fa:
            raise KotakDataClientError(
                "WebSocket streaming requires 2FA login first (call authenticate_2fa())."
            )
        return self._sdk.create_websocket(
            reconnect_delay=reconnect_delay,
            max_reconnect_attempts=max_reconnect_attempts,
            max_connect_retries=max_connect_retries,
            ping_interval=ping_interval,
            max_subscriptions=max_subscriptions,
        )


def diagnose_auth_setup(
    *,
    env_path: Path,
    session_path: Path,
    environ: dict[str, str] | None = None,
    now_epoch: int | None = None,
) -> AuthDiagnosticReport:
    """Inspect ``kotak_neo.env`` and cached session health without printing any secrets."""
    checks = inspect_credentials_format(env_path=env_path, environ=environ)
    env_source = os.environ if environ is None else environ
    expected_ucc = (
        env_source.get("NEO_UCC", "").strip()
        or parse_dotenv_file(env_path).get("NEO_UCC", "").strip()
    )

    session_exists = session_path.exists()
    now = int(time.time()) if now_epoch is None else now_epoch
    if not session_exists:
        checks.append(
            AuthCheckItem(
                check_name="SESSION_CACHE",
                passed=True,
                detail="absent (will prompt interactively for 6-digit TOTP on next live login)",
            )
        )
    else:
        try:
            stored = _PersistedTradingSession.model_validate_json(
                session_path.read_text(encoding="utf-8")
            )
            has_tok = bool(stored.trading_token.get_secret_value().strip())
            has_sid = bool(stored.trading_sid.get_secret_value().strip())
            ucc_match = (not expected_ucc) or (not stored.ucc) or (stored.ucc == expected_ucc)
            ttl_sec = (
                stored.expires_at_epoch - now if stored.expires_at_epoch is not None else None
            )
            not_expired = ttl_sec is None or ttl_sec > 60
            detail = (
                f"dc={stored.data_center or 'n/a'}, base_url={stored.base_url or 'n/a'}, "
                f"feed_url={stored.feed_url or 'n/a'}, has_token={has_tok}, has_sid={has_sid}, "
                f"ucc_match={ucc_match}, "
                f"ttl_sec={ttl_sec if ttl_sec is not None else 'unknown'}"
            )
            checks.append(
                AuthCheckItem(
                    check_name="SESSION_CACHE",
                    passed=has_tok and has_sid and ucc_match and not_expired,
                    detail=detail,
                )
            )
        except Exception as exc:
            checks.append(
                AuthCheckItem(
                    check_name="SESSION_CACHE",
                    passed=False,
                    detail=f"unreadable cached session JSON ({type(exc).__name__})",
                )
            )

    return AuthDiagnosticReport(
        env_file_exists=env_path.exists(),
        env_file_path=str(env_path),
        session_file_exists=session_exists,
        session_file_path=str(session_path),
        all_checks_passed=all(item.passed for item in checks),
        checks=checks,
    )
