"""Shared model, signal, and strategy configuration contracts."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from enum import StrEnum
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.contracts.processing import PricingConfig, UniverseConfig


class CapitalMarginConfig(BaseModel):
    """Portfolio capital and SPAN + exposure margin approximation parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    starting_capital_inr: float = Field(gt=0.0)
    span_margin_pct: float = Field(gt=0.0, lt=1.0)
    exposure_margin_pct: float = Field(ge=0.0, lt=1.0)
    option_short_minimum_margin_pct: float = Field(ge=0.0, lt=1.0)
    straddle_hedge_offset_pct: float = Field(ge=0.0, lt=1.0)
    max_margin_utilization_pct: float = Field(gt=0.0, le=1.0)
    margin_buffer_inr: float = Field(ge=0.0)
    expiry_day_extra_elm_pct: float = Field(default=0.0, ge=0.0, lt=1.0)
    expiry_day_extra_elm_effective_from: date | None = None

    @model_validator(mode="after")
    def _validate_margin_buffer(self) -> CapitalMarginConfig:
        if self.margin_buffer_inr >= self.starting_capital_inr:
            raise ValueError("margin_buffer_inr must be strictly less than starting_capital_inr.")
        return self


class StrategyThresholdsConfig(BaseModel):
    """Entry thresholds and sizing parameters for the short straddle baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    iv_rank_lookback_days: int = Field(gt=1)
    iv_rank_entry_threshold: float = Field(ge=0.0, le=100.0)
    iv_rv_spread_entry_threshold: float = Field(ge=-1.0, le=1.0)
    target_entry_dte_min: int = Field(ge=1)
    target_entry_dte_max: int = Field(ge=1)
    max_concurrent_positions: int = Field(ge=1)
    base_straddle_lots: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_dte_range(self) -> StrategyThresholdsConfig:
        if self.target_entry_dte_max < self.target_entry_dte_min:
            raise ValueError("target_entry_dte_max must be >= target_entry_dte_min.")
        return self


class ExitRulesConfig(BaseModel):
    """Exit thresholds for profit target, time stop, and loss stop."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profit_target_pct_of_credit: float = Field(gt=0.0, lt=1.0)
    exit_dte: int = Field(ge=0)
    stop_loss_credit_multiple: float = Field(gt=1.0)


class DeltaHedgeConfig(BaseModel):
    """Daily futures delta-hedging parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    rebalance_frequency: Literal["EOD"] = "EOD"
    abs_net_delta_band_lots: float = Field(gt=0.0)
    hedge_expiry_preference: Literal["NEAR_MONTHLY", "MATCHING_OR_NEAR_MONTHLY"] = "NEAR_MONTHLY"


class WalkForwardConfig(BaseModel):
    """Purged and embargoed walk-forward validation configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_window_days: int = Field(gt=0)
    test_window_days: int = Field(gt=0)
    step_days: int = Field(gt=0)
    label_horizon_days: int = Field(ge=1)
    purge_days: int = Field(ge=1)
    embargo_days: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_leakage_guards(self) -> WalkForwardConfig:
        if self.purge_days < self.label_horizon_days:
            raise ValueError("purge_days must be >= label_horizon_days to avoid label overlap.")
        if self.embargo_days != self.label_horizon_days:
            raise ValueError("embargo_days must equal label_horizon_days per system spec.")
        return self


class SyntheticConfig(BaseModel):
    """Synthetic NIFTY options/futures generator configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    num_trading_days: int = Field(ge=30)
    initial_spot: float = Field(gt=0.0)
    long_run_vol: float = Field(gt=0.0, le=2.0)
    initial_vol: float = Field(gt=0.0, le=2.0)
    vol_of_vol: float = Field(ge=0.0, le=5.0)
    mean_reversion_kappa: float = Field(gt=0.0)
    spot_vol_correlation: float = Field(ge=-1.0, le=1.0)
    vrp_mean: float = Field(ge=-0.5, le=0.5)
    vrp_std: float = Field(ge=0.0, le=0.5)
    num_strikes_each_side: int = Field(ge=1, le=50)


class StrategyConfig(BaseModel):
    """Top-level validated strategy and backtest configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config_version: str = Field(min_length=1)
    universe: UniverseConfig
    capital_margin: CapitalMarginConfig
    pricing: PricingConfig
    strategy: StrategyThresholdsConfig
    exit_rules: ExitRulesConfig
    delta_hedge: DeltaHedgeConfig
    walk_forward: WalkForwardConfig
    synthetic: SyntheticConfig

    @model_validator(mode="after")
    def _validate_entry_vs_exit_dte(self) -> StrategyConfig:
        if self.strategy.target_entry_dte_min <= self.exit_rules.exit_dte:
            raise ValueError(
                "strategy.target_entry_dte_min must be strictly greater than exit_rules.exit_dte "
                "so newly entered straddles are not immediately exited on entry."
            )
        return self


class ModelConfigBundle(BaseModel):
    """Dedicated configuration for the forecasting model microservice (configs/models/)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    primary_model: Literal["har_rv", "naive", "ewma"] = "har_rv"
    rv_estimator: Literal["garman_klass", "parkinson", "close_to_close"] = "garman_klass"
    horizon_days: int = Field(default=21, ge=1)
    daily_lag: int = Field(default=1, ge=1)
    weekly_lag: int = Field(default=5, ge=2)
    monthly_lag: int = Field(default=22, ge=5)
    ewma_decay: float = Field(default=0.94, gt=0.0, lt=1.0)
    expanding_window: bool = False
    fit_in_log_space: bool = False
    ridge_alpha: float = Field(default=1e-6, ge=0.0)
    min_forecast_vol: float = Field(default=1e-4, gt=0.0)
    allow_partial_final_test: bool = False
    walk_forward: WalkForwardConfig


class SignalAction(StrEnum):
    """Discrete strategy signal actions emitted by the research signal layer."""

    ENTER_SHORT_STRADDLE = "ENTER_SHORT_STRADDLE"
    EXIT_PROFIT_TARGET = "EXIT_PROFIT_TARGET"
    EXIT_DTE = "EXIT_DTE"
    EXIT_STOP_LOSS = "EXIT_STOP_LOSS"
    DELTA_HEDGE = "DELTA_HEDGE"
    HOLD = "HOLD"


class VolatilityForecast(BaseModel):
    """Model forecast output pairing forward RV expectations with market IV."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_date: date
    symbol: str = Field(min_length=1, max_length=16)
    model_name: str = Field(min_length=1, max_length=64)
    horizon_days: int = Field(ge=1)
    forecast_rv: float = Field(gt=0.0, le=5.0)
    atm_iv: float = Field(gt=0.0, le=5.0)
    iv_rank: float = Field(ge=0.0, le=100.0)
    iv_rv_spread: float

    @model_validator(mode="after")
    def _validate_spread_consistency(self) -> VolatilityForecast:
        expected = self.atm_iv - self.forecast_rv
        if abs(self.iv_rv_spread - expected) > 1e-9:
            raise ValueError(
                f"iv_rv_spread ({self.iv_rv_spread}) must equal atm_iv - forecast_rv ({expected})."
            )
        return self


class TradingSignal(BaseModel):
    """Validated EOD strategy signal contract passed to the execution/risk interface."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_id: str = Field(min_length=1, max_length=64)
    trade_date: date
    generated_at: datetime
    symbol: str = Field(min_length=1, max_length=16)
    action: SignalAction
    target_expiry: date
    atm_strike: float | None = Field(default=None, gt=0.0)
    iv_rank: float = Field(ge=0.0, le=100.0)
    atm_iv: float = Field(gt=0.0, le=5.0)
    forecast_rv: float = Field(gt=0.0, le=5.0)
    iv_rv_spread: float
    net_portfolio_delta_lots: float
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=256)
    is_synthetic_data: bool = False

    @model_validator(mode="after")
    def _validate_signal_fields(self) -> TradingSignal:
        if self.generated_at.tzinfo is None:
            raise ValueError("generated_at must be timezone-aware.")
        if self.target_expiry < self.trade_date:
            raise ValueError("target_expiry must be >= trade_date.")
        if self.action == SignalAction.ENTER_SHORT_STRADDLE and self.atm_strike is None:
            raise ValueError("ENTER_SHORT_STRADDLE signal must specify atm_strike.")
        expected = self.atm_iv - self.forecast_rv
        if abs(self.iv_rv_spread - expected) > 1e-9:
            raise ValueError("iv_rv_spread must equal atm_iv - forecast_rv.")
        return self


TRADING_SIGNAL_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("signal_id", pa.string(), nullable=False),
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("generated_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("action", pa.string(), nullable=False),
        pa.field("target_expiry", pa.date32(), nullable=False),
        pa.field("atm_strike", pa.float64(), nullable=True),
        pa.field("iv_rank", pa.float64(), nullable=False),
        pa.field("atm_iv", pa.float64(), nullable=False),
        pa.field("forecast_rv", pa.float64(), nullable=False),
        pa.field("iv_rv_spread", pa.float64(), nullable=False),
        pa.field("net_portfolio_delta_lots", pa.float64(), nullable=False),
        pa.field("confidence", pa.float64(), nullable=False),
        pa.field("reason", pa.string(), nullable=False),
        pa.field("is_synthetic_data", pa.bool_(), nullable=False),
    ]
)

TRADING_SIGNAL_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "signal_id": pl.String(),
        "trade_date": pl.Date(),
        "generated_at": pl.Datetime("us", "UTC"),
        "symbol": pl.String(),
        "action": pl.String(),
        "target_expiry": pl.Date(),
        "atm_strike": pl.Float64(),
        "iv_rank": pl.Float64(),
        "atm_iv": pl.Float64(),
        "forecast_rv": pl.Float64(),
        "iv_rv_spread": pl.Float64(),
        "net_portfolio_delta_lots": pl.Float64(),
        "confidence": pl.Float64(),
        "reason": pl.String(),
        "is_synthetic_data": pl.Boolean(),
    }
)


def signals_to_arrow_table(signals: Sequence[TradingSignal]) -> pa.Table:
    """Serialize validated ``TradingSignal`` records to a strongly typed PyArrow Table."""
    rows = [sig.model_dump(mode="python") for sig in signals]
    for row in rows:
        row["action"] = row["action"].value
    return pa.Table.from_pylist(rows, schema=TRADING_SIGNAL_ARROW_SCHEMA)


class VolatilityForecasterPort(Protocol):
    """Microservice port for producing strictly causal OOS RV forecasts."""

    def forecast_walk_forward(
        self,
        *,
        dates: Sequence[date],
        daily_rv: npt.NDArray[np.float64],
    ) -> pl.DataFrame:
        """Produce out-of-sample walk-forward ``(date, rv_forecast, fold_id)`` DataFrame."""
        ...
