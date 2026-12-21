"""Configuration schemas, .env loading, and interactive TOTP prompt for kotak_paper."""

from __future__ import annotations

import getpass
import logging
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from contracts.config_base import ConfigLoadError, read_yaml_mapping

logger = logging.getLogger(__name__)

KOTAK_PAPER_DIR = Path(__file__).resolve().parent
DEFAULT_KOTAK_PAPER_CONFIG_PATH = KOTAK_PAPER_DIR / "configs" / "kotak_paper.yaml"
DEFAULT_KOTAK_ENV_PATH = KOTAK_PAPER_DIR / ".env"
_TOTP_RE = re.compile(r"^[0-9]{6}$")
_MAX_SDK_WS_SUBSCRIPTIONS = 3000

ENV_CONSUMER_KEY = "NEO_CONSUMER_KEY"
ENV_MOBILE_NUMBER = "NEO_MOBILE_NUMBER"
ENV_UCC = "NEO_UCC"
ENV_MPIN = "NEO_MPIN"


class KotakCredentialError(RuntimeError):
    """Raised when required Kotak Neo credentials or TOTP values are missing/invalid."""


class KotakPaperDataPathsConfig(BaseModel):
    """Filesystem locations for scrip master cache, Parquet ticks, and paper state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scrip_master_dir: Path = Path("data/kotak_scrip_master")
    ticks_dir: Path = Path("data/kotak_ticks")
    paper_state_dir: Path = Path("data/kotak_paper")


class KotakPaperBrokerConfig(BaseModel):
    """Paper trading simulation settings (virtual cash, quote checks, cost enforcement)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    starting_cash_inr: float = Field(default=100_000.0, gt=0.0)
    max_quote_age_sec: float = Field(default=15.0, gt=0.0)
    reject_zero_or_crossed_quotes: bool = True
    allow_long_calls_and_puts_only: bool = True
    enforce_trading_costs: bool = True
    persist_on_every_fill: bool = True

    @model_validator(mode="after")
    def _enforce_long_only_invariant(self) -> KotakPaperBrokerConfig:
        if not self.allow_long_calls_and_puts_only:
            raise ValueError("kotak_paper strictly requires allow_long_calls_and_puts_only=True.")
        return self


class KotakPricingConfig(BaseModel):
    """Option pricing integration settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tick_size: float = Field(default=0.05, gt=0.0)
    use_strategy_pricing_config: bool = True


class KotakPaperConfig(BaseModel):
    """Top-level configuration for Kotak Neo live market-data feed & paper trading."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0.0", min_length=1)
    environment: Literal["prod", "uat"] = "prod"
    spot_exchange_segment: str = Field(default="nse_cm", min_length=1)
    spot_instrument_token: str = Field(default="Nifty 50", min_length=1)
    fo_exchange_segment: str = Field(default="nse_fo", min_length=1)
    underlying_symbol: str = Field(default="NIFTY", min_length=1)

    strike_band_points: float = Field(default=500.0, gt=0.0)
    rebalance_spot_move_points: float = Field(default=50.0, gt=0.0)
    max_subscriptions: int = Field(default=120, ge=2, le=_MAX_SDK_WS_SUBSCRIPTIONS)

    ws_reconnect_delay_sec: int = Field(default=3, ge=1)
    ws_max_reconnect_attempts: int = Field(default=10, ge=0)
    ws_max_connect_retries: int = Field(default=3, ge=0)
    ws_ping_interval_sec: int = Field(default=20, ge=5)

    backfill_intraday_candles: bool = True
    candle_interval: str = Field(default="1min", min_length=1)

    data_paths: KotakPaperDataPathsConfig = KotakPaperDataPathsConfig()
    paper_broker: KotakPaperBrokerConfig = KotakPaperBrokerConfig()
    pricing: KotakPricingConfig = KotakPricingConfig()


class KotakCredentials(BaseModel):
    """Masked container for Kotak Neo API credentials (never prints or logs raw values)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    consumer_key: SecretStr
    mobile_number: SecretStr
    ucc: SecretStr
    mpin: SecretStr

    def __repr__(self) -> str:
        """Return strictly redacted credential summary."""
        return (
            "KotakCredentials("
            "consumer_key='***', "
            "mobile_number='***', "
            "ucc='***', "
            "mpin='***')"
        )

    def __str__(self) -> str:
        """Return strictly redacted credential summary."""
        return self.__repr__()


def load_kotak_paper_config(path: Path = DEFAULT_KOTAK_PAPER_CONFIG_PATH) -> KotakPaperConfig:
    """Load and validate ``kotak_paper.yaml`` configuration."""
    raw = read_yaml_mapping(path)
    try:
        cfg = KotakPaperConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid kotak_paper config in {path}: {exc}") from exc
    logger.info("Loaded kotak_paper config v%s from %s", cfg.schema_version, path)
    return cfg


def parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a ``.env`` file without mutating process state or logging."""
    if not env_path.exists():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip()
        if len(clean_val) >= 2 and (
            (clean_val[0] == '"' and clean_val[-1] == '"')
            or (clean_val[0] == "'" and clean_val[-1] == "'")
        ):
            clean_val = clean_val[1:-1]
        elif " #" in clean_val:
            clean_val = clean_val.split(" #", 1)[0].strip()
        if clean_key:
            parsed[clean_key] = clean_val
    return parsed


def load_kotak_credentials(
    env_path: Path = DEFAULT_KOTAK_ENV_PATH,
    *,
    environ: Mapping[str, str] | None = None,
) -> KotakCredentials:
    """Resolve required Kotak Neo credentials from process env or ``kotak_paper/.env``.

    Never logs or includes secret values in exception text.
    """
    env_source = os.environ if environ is None else environ
    dotenv_values = parse_dotenv_file(env_path)

    def _get(name: str) -> str:
        val = env_source.get(name)
        if val is not None and val.strip():
            return val.strip()
        fallback = dotenv_values.get(name)
        if fallback is not None and fallback.strip():
            return fallback.strip()
        return ""

    values = {
        "consumer_key": _get(ENV_CONSUMER_KEY),
        "mobile_number": _get(ENV_MOBILE_NUMBER),
        "ucc": _get(ENV_UCC),
        "mpin": _get(ENV_MPIN),
    }
    env_names = {
        "consumer_key": ENV_CONSUMER_KEY,
        "mobile_number": ENV_MOBILE_NUMBER,
        "ucc": ENV_UCC,
        "mpin": ENV_MPIN,
    }
    missing = [env_names[k] for k, v in values.items() if not v]
    if missing:
        raise KotakCredentialError(
            "Missing required Kotak Neo environment variables in process env / .env: "
            + ", ".join(missing)
        )

    return KotakCredentials(
        consumer_key=SecretStr(values["consumer_key"]),
        mobile_number=SecretStr(values["mobile_number"]),
        ucc=SecretStr(values["ucc"]),
        mpin=SecretStr(values["mpin"]),
    )


def validate_totp_code(raw_totp: str) -> str:
    """Validate that an interactive TOTP entry is exactly 6 numeric digits."""
    cleaned = raw_totp.strip()
    if not _TOTP_RE.match(cleaned):
        raise KotakCredentialError("Invalid TOTP: expected exactly 6 digits.")
    return cleaned


def prompt_totp(input_fn: Callable[[str], str] | None = None) -> str:
    """Prompt the user interactively for the current 6-digit Kotak Neo TOTP code."""
    reader = getpass.getpass if input_fn is None else input_fn
    raw = reader("Enter 6-digit Kotak Neo TOTP: ")
    return validate_totp_code(raw)
