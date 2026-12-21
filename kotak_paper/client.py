"""Strictly read-only market-data wrapper around the official ``kotakneoapi`` SDK.

This module intentionally exposes ONLY market-data, scrip-master, quote, option-chain,
historical-candle, authentication (2FA), and WebSocket feed streaming interfaces.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from kotak_paper.config import KotakCredentialError, KotakCredentials, prompt_totp

logger = logging.getLogger(__name__)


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
        notes="Uses Authorization=consumer_key only in SDK; verify live server acceptance.",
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
    ) -> dict[str, Any]:
        """Return REST L1 quote snapshots."""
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
                f"{detail} Check NEO_CONSUMER_KEY in kotak_paper/.env "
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

    def __repr__(self) -> str:
        """Never expose credentials or session state."""
        return (
            f"KotakDataOnlyClient(environment={self._environment!r}, "
            f"authenticated_2fa={self._authenticated_2fa})"
        )

    @property
    def is_authenticated_2fa(self) -> bool:
        """Return True after both ``totp_login`` and ``totp_validate`` succeeded."""
        return self._authenticated_2fa

    def _secrets_tuple(self) -> tuple[str, ...]:
        return (
            self._credentials.consumer_key.get_secret_value(),
            self._credentials.mobile_number.get_secret_value(),
            self._credentials.ucc.get_secret_value(),
            self._credentials.mpin.get_secret_value(),
        )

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
        _check_sdk_error_dict(validate_resp, "totp_validate", secrets=secrets)
        self._authenticated_2fa = True
        logger.info("Kotak Neo 2FA session established for environment=%s.", self._environment)

    def get_scrip_master_urls(self, exchange_segment: str = "nse_fo") -> list[str]:
        """Fetch scrip master CSV URL(s) (token-only endpoint in SDK)."""
        payload = self._sdk.scrip_master(exchange_segment=exchange_segment)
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
        """Fetch REST quote snapshot (token-only in SDK, max 50 tokens per request)."""
        if len(instrument_tokens) > 50:
            raise ValueError("Kotak Neo quotes endpoint accepts at most 50 tokens per call.")
        raw = self._sdk.quotes(instrument_tokens=instrument_tokens, quote_type=quote_type)
        return _check_sdk_error_dict(raw, "quotes", secrets=self._secrets_tuple())

    def get_expiries(
        self,
        *,
        exchange: str = "nse_fo",
        underlying: str = "NIFTY",
        instrument_type: str | None = "option",
    ) -> dict[str, Any]:
        """Fetch derivative expiries (token-only in SDK)."""
        raw = self._sdk.expiries(
            exchange=exchange,
            underlying=underlying,
            instrument_type=instrument_type,
        )
        return _check_sdk_error_dict(
            raw,
            f"expiries({exchange}, {underlying})",
            secrets=self._secrets_tuple(),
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
        raw = self._sdk.search_scrip(
            exchange_segment=exchange_segment,
            symbol=symbol,
            expiry=expiry,
            option_type=option_type,
            strike_price=strike_price,
            ignore_50multiple=ignore_50multiple,
        )
        if isinstance(raw, list):
            return raw
        return _check_sdk_error_dict(
            raw,
            f"search_scrip({exchange_segment}, {symbol})",
            secrets=self._secrets_tuple(),
        )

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
        raw = self._sdk.option_chain(
            exchange=exchange,
            underlying=underlying,
            expiry=expiry,
            instrument_type=instrument_type,
            count=count,
        )
        return _check_sdk_error_dict(
            raw,
            f"option_chain({underlying}, {expiry})",
            secrets=self._secrets_tuple(),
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
        raw = self._sdk.historical_data(
            neosymbol=neosymbol,
            interval=interval,
            from_date=from_date,
            to_date=to_date,
        )
        return _check_sdk_error_dict(
            raw,
            f"historical_data({neosymbol}, {interval})",
            secrets=self._secrets_tuple(),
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
