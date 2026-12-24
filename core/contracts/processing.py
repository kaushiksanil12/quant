"""Shared processing contracts: Black-76 pricing, quality gates, & loader configs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.contracts.market_data import ReferenceTables


class DataQualityGateError(RuntimeError):
    """Raised when hard data-quality limits (e.g. IV failure rate threshold) are breached."""


class UniverseConfig(BaseModel):
    """Market universe and contract specification parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange: Literal["NSE"] = "NSE"
    symbol: str = Field(min_length=1, max_length=16)
    default_lot_size: int = Field(gt=0)
    strike_step: float = Field(gt=0.0)
    tick_size: float = Field(gt=0.0)
    include_weekly_expiries: bool = True
    include_monthly_expiries: bool = True

    @model_validator(mode="after")
    def _validate_expiries_enabled(self) -> UniverseConfig:
        if not (self.include_weekly_expiries or self.include_monthly_expiries):
            raise ValueError("At least one of weekly or monthly expiries must be enabled.")
        return self


class PricingConfig(BaseModel):
    """Black-76 pricing and vectorized implied volatility solver settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: Literal["black76"] = "black76"
    risk_free_rate: float = Field(ge=-0.05, le=0.50)
    dividend_yield: float = Field(ge=0.0, le=0.25)
    trading_days_per_year: int = Field(gt=0, le=366)
    calendar_days_per_year: int = Field(gt=0, le=366)
    iv_solver_initial_guess: float = Field(gt=0.0, le=5.0)
    iv_solver_tol: float = Field(gt=0.0, le=1e-2)
    iv_solver_max_newton_iter: int = Field(ge=1, le=200)
    iv_solver_min_vol: float = Field(gt=0.0)
    iv_solver_max_vol: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> PricingConfig:
        if self.calendar_days_per_year < self.trading_days_per_year:
            raise ValueError("calendar_days_per_year must be >= trading_days_per_year.")
        if not (self.iv_solver_min_vol < self.iv_solver_initial_guess < self.iv_solver_max_vol):
            raise ValueError(
                "Must satisfy iv_solver_min_vol < iv_solver_initial_guess < iv_solver_max_vol."
            )
        return self


@dataclass(frozen=True, slots=True)
class LiquidityFilterConfig:
    """Thresholds for filtering illiquid or stale option quotes prior to surface fitting."""

    min_dte: int = 1
    min_price_inr: float = 0.50
    min_volume_contracts: int = 1
    min_open_interest_contracts: int = 1
    max_relative_spread: float = 0.35
    require_valid_quote: bool = True
    max_settle_close_divergence_pct: float | None = None


class BhavcopyReferencePriceMode(str):
    """Supported bhavcopy reference price selector labels."""

    SETTLE = "SETTLE"
    CLOSE = "CLOSE"


class BhavcopyOldFormatConfig(BaseModel):
    """Column list, date formats, and unit rules for legacy NSE F&O bhavcopy CSVs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    columns: tuple[str, ...] = Field(min_length=10)
    date_formats: tuple[str, ...] = Field(min_length=1)
    instrument_map: dict[str, str]
    turnover_multiplier_to_inr: float = Field(gt=0.0)
    volume_in_units: bool = False
    oi_in_units: bool = False


class BhavcopyNewFormatConfig(BaseModel):
    """Column list, date formats, and unit rules for NSE UDiFF harmonized bhavcopy CSVs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    columns: tuple[str, ...] = Field(min_length=10)
    date_formats: tuple[str, ...] = Field(min_length=1)
    instrument_map: dict[str, str]
    turnover_multiplier_to_inr: float = Field(gt=0.0)
    volume_in_units: bool = False
    oi_in_units: bool = False


class IndexSeriesCsvConfig(BaseModel):
    """Documented CSV column mapping for external index spot files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date_col: str = Field(min_length=1)
    close_col: str = Field(min_length=1)
    symbol_col: str | None = None
    default_symbol: str = Field(default="NIFTY", min_length=1)
    date_formats: tuple[str, ...] = Field(min_length=1)


class IndiaVixCsvConfig(BaseModel):
    """Documented CSV column mapping for external India VIX close series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date_col: str = Field(min_length=1)
    close_col: str = Field(min_length=1)
    date_formats: tuple[str, ...] = Field(min_length=1)


class BhavcopyQualityConfig(BaseModel):
    """Thresholds governing the per-load bhavcopy data-quality gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_iv_solver_failure_rate: float = Field(gt=0.0, le=1.0)
    max_settle_vs_close_pct_diff: float = Field(gt=0.0, le=5.0)
    max_oi_jump_multiple: float = Field(gt=0.0)
    min_oi_base_contracts: int = Field(ge=1)
    parity_violation_pct_tol: float = Field(gt=0.0, le=1.0)
    parity_violation_abs_inr_tol: float = Field(gt=0.0)
    quarantine_schema_anomalies: bool = True


class ProxyQuoteConfig(BaseModel):
    """Synthetic EOD bid/ask spread proxy config (bhavcopy omits L1 bid/ask quotes)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spread_bps: float = Field(ge=0.0, le=5000.0)
    min_spread_inr: float = Field(ge=0.0)
    futures_spread_bps: float | None = Field(default=None, ge=0.0, le=5000.0)
    futures_min_spread_inr: float | None = Field(default=None, ge=0.0)
    tick_size: float = Field(gt=0.0)

    @property
    def effective_futures_spread_bps(self) -> float:
        return self.futures_spread_bps if self.futures_spread_bps is not None else self.spread_bps

    @property
    def effective_futures_min_spread_inr(self) -> float:
        return (
            self.futures_min_spread_inr
            if self.futures_min_spread_inr is not None
            else self.min_spread_inr
        )


class BhavcopyConfig(BaseModel):
    """Top-level configuration for dual-format NSE F&O bhavcopy ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    symbols: tuple[str, ...] = Field(min_length=1)
    udiff_cutover_date: date
    reference_price_mode: Literal["SETTLE", "CLOSE"] = "SETTLE"
    old_format: BhavcopyOldFormatConfig
    new_format: BhavcopyNewFormatConfig
    index_spot: IndexSeriesCsvConfig
    india_vix: IndiaVixCsvConfig
    quality: BhavcopyQualityConfig
    proxy_quotes: ProxyQuoteConfig


@dataclass(frozen=True, slots=True)
class Black76Greeks:
    """Container for vectorized Black-76 option Greeks (all shapes match broadcast inputs)."""

    delta: npt.NDArray[np.float64]
    gamma: npt.NDArray[np.float64]
    theta: npt.NDArray[np.float64]
    theta_per_day: npt.NDArray[np.float64]
    vega: npt.NDArray[np.float64]
    vega_per_pct: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SpotVsBlack76Divergence:
    """Diagnostic summary quantifying where spot-based BS diverges from Black-76."""

    max_abs_price_diff_naive_spot: float
    max_abs_delta_diff: float
    max_abs_gamma_diff: float
    max_abs_theta_diff: float
    diverges_mask: npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class BhavcopyQualityReport:
    """Structured audit report returned by the quality gate service."""

    clean_df: pl.DataFrame
    daily_summary_df: pl.DataFrame
    anomalies_df: pl.DataFrame
    missing_trading_dates: tuple[date, ...]
    dropped_dates: tuple[date, ...]
    daily_report_parquet_path: Path | None
    anomalies_parquet_path: Path | None


class PricingKernelPort(Protocol):
    """Stateless mathematical pricing & Greeks service contract (Python or Rust PyO3)."""

    def price(
        self,
        forward: npt.ArrayLike,
        strike: npt.ArrayLike,
        time_to_expiry_years: npt.ArrayLike,
        risk_free_rate: npt.ArrayLike,
        vol: npt.ArrayLike,
        is_call: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        """Compute vectorized Black-76 option prices."""
        ...

    def greeks(
        self,
        forward: npt.ArrayLike,
        strike: npt.ArrayLike,
        time_to_expiry_years: npt.ArrayLike,
        risk_free_rate: npt.ArrayLike,
        vol: npt.ArrayLike,
        is_call: npt.ArrayLike,
        *,
        calendar_days_per_year: int = 365,
    ) -> Black76Greeks:
        """Compute vectorized Black-76 option Greeks."""
        ...

    def implied_volatility_from_config(
        self,
        market_price: npt.ArrayLike,
        forward: npt.ArrayLike,
        strike: npt.ArrayLike,
        time_to_expiry_years: npt.ArrayLike,
        is_call: npt.ArrayLike,
        pricing_config: PricingConfig,
    ) -> npt.NDArray[np.float64]:
        """Invert Black-76 option prices to implied volatilities using configured tolerances."""
        ...


class DataQualityChecker(Protocol):
    """Service port auditing loaded EOD option chains before analytical ingestion."""

    def evaluate(
        self,
        candidate_df: pl.DataFrame,
        *,
        ref_tables: ReferenceTables,
        quality_cfg: BhavcopyQualityConfig,
        reference_price_mode: str,
        dividend_yield: float = 0.012,
        calendar_days_per_year: int = 365,
        expected_start_date: date | None = None,
        expected_end_date: date | None = None,
        report_dir: Path | None = None,
        raise_on_failure_threshold: bool = True,
    ) -> BhavcopyQualityReport:
        """Audit candidate EOD bars and return a ``BhavcopyQualityReport``."""
        ...
