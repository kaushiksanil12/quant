"""Pydantic v2 configuration schemas for strategy parameters and versioned transaction costs."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BrokerageMode(StrEnum):
    """Supported brokerage calculation modes."""

    FLAT_PER_ORDER = "FLAT_PER_ORDER"
    PCT_OF_TURNOVER = "PCT_OF_TURNOVER"
    HYBRID = "HYBRID"


class GstComponent(StrEnum):
    """Cost components eligible for GST application."""

    BROKERAGE = "brokerage"
    EXCHANGE_TXN_CHARGES = "exchange_txn_charges"
    SEBI_TURNOVER_FEE = "sebi_turnover_fee"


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

    @model_validator(mode="after")
    def _validate_margin_buffer(self) -> CapitalMarginConfig:
        if self.margin_buffer_inr >= self.starting_capital_inr:
            raise ValueError("margin_buffer_inr must be strictly less than starting_capital_inr.")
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


class BrokerageSchedule(BaseModel):
    """Brokerage fee parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: BrokerageMode
    flat_per_order_inr: float = Field(ge=0.0)
    pct_of_turnover: float = Field(ge=0.0, le=0.1)
    min_per_order_inr: float = Field(ge=0.0)
    max_per_order_inr: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_min_max(self) -> BrokerageSchedule:
        if self.max_per_order_inr < self.min_per_order_inr:
            raise ValueError("max_per_order_inr must be >= min_per_order_inr.")
        return self


class SlippageSchedule(BaseModel):
    """Spread- and order-size-aware slippage parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spread_fraction: float = Field(ge=0.0, le=2.0)
    size_impact_coeff: float = Field(ge=0.0, le=10.0)
    size_impact_exponent: float = Field(ge=0.0, le=2.0)
    reference_liquidity_contracts: float = Field(gt=0.0)
    min_slippage_ticks: float = Field(ge=0.0)


class OptionsCostRates(BaseModel):
    """Statutory, exchange, brokerage, and slippage parameters for index options."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stt_sell_premium_rate: float = Field(ge=0.0, le=0.1)
    stt_exercise_intrinsic_rate: float = Field(ge=0.0, le=0.1)
    exchange_txn_premium_rate: float = Field(ge=0.0, le=0.1)
    sebi_turnover_rate: float = Field(ge=0.0, le=0.1)
    stamp_duty_buy_premium_rate: float = Field(ge=0.0, le=0.1)
    brokerage: BrokerageSchedule
    slippage: SlippageSchedule


class FuturesCostRates(BaseModel):
    """Statutory, exchange, brokerage, and slippage parameters for index futures."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stt_sell_notional_rate: float = Field(ge=0.0, le=0.1)
    exchange_txn_notional_rate: float = Field(ge=0.0, le=0.1)
    sebi_turnover_rate: float = Field(ge=0.0, le=0.1)
    stamp_duty_buy_notional_rate: float = Field(ge=0.0, le=0.1)
    brokerage: BrokerageSchedule
    slippage: SlippageSchedule


class CostScheduleVersion(BaseModel):
    """Single effective-dated cost and slippage schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    effective_from: date
    effective_to: date | None = None
    is_placeholder: bool = True
    notes: str = Field(min_length=1)
    gst_rate: float = Field(ge=0.0, le=1.0)
    gst_applicable_components: tuple[GstComponent, ...] = Field(min_length=1)
    options: OptionsCostRates
    futures: FuturesCostRates

    @model_validator(mode="after")
    def _validate_dates_and_components(self) -> CostScheduleVersion:
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise ValueError("effective_to must be >= effective_from.")
        if len(set(self.gst_applicable_components)) != len(self.gst_applicable_components):
            raise ValueError("gst_applicable_components must not contain duplicate entries.")
        return self

    def applies_on(self, as_of_date: date) -> bool:
        """Return True if this cost schedule is active on ``as_of_date``."""
        if as_of_date < self.effective_from:
            return False
        return not (self.effective_to is not None and as_of_date > self.effective_to)


class CostConfig(BaseModel):
    """Versioned transaction cost configuration spanning multiple effective-date regimes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    versions: tuple[CostScheduleVersion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_versions_timeline(self) -> CostConfig:
        seen_names: set[str] = set()
        for v in self.versions:
            if v.version in seen_names:
                raise ValueError(f"Duplicate cost schedule version identifier: {v.version!r}")
            seen_names.add(v.version)

        ordered = sorted(self.versions, key=lambda item: item.effective_from)
        for idx in range(len(ordered) - 1):
            curr = ordered[idx]
            nxt = ordered[idx + 1]
            if curr.effective_to is None:
                raise ValueError(
                    f"Cost schedule {curr.version!r} has effective_to=None before {nxt.version!r}."
                )
            if curr.effective_to >= nxt.effective_from:
                raise ValueError(
                    f"Overlapping effective dates between {curr.version!r} "
                    f"(ends {curr.effective_to}) and {nxt.version!r} (starts {nxt.effective_from})."
                )
        return self


class BhavcopyReferencePriceMode(StrEnum):
    """Reference EOD price selected for valuation and proxy quotes."""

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
    tick_size: float = Field(gt=0.0)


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
