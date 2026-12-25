"""Expected Parquet schema specifications and Pydantic v2 response models for backend.api."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SYNTHETIC_BANNER = "SYNTHETIC DATA - NOT EVIDENCE OF EDGE"
PLACEHOLDER_COST_BANNER = "COST AND SPREAD ASSUMPTIONS ARE PLACEHOLDERS"
IN_SAMPLE_GRID_LABEL = "Selected parameter set is IN-SAMPLE only — not out-of-sample evidence."
MODEL_ROLE_LABEL = (
    "VOLATILITY forecast (realized volatility level), not a price-direction prediction."
)
FOOTER_DISCLAIMER = (
    "Research tool only — not investment advice. Read-only interface; no order execution."
)
LOW_SAMPLE_TRADE_THRESHOLD = 100


@dataclass(frozen=True)
class TableSchemaSpec:
    """Column-presence contract validated against Parquet metadata before serving queries."""

    name: str
    required_columns: tuple[str, ...]
    optional_columns: tuple[str, ...] = ()


EQUITY_CURVE_SCHEMA = TableSchemaSpec(
    name="equity_curve",
    required_columns=(
        "trade_date",
        "underlying_spot",
        "cash_inr",
        "equity_net_inr",
        "equity_gross_inr",
        "daily_gross_pnl_inr",
        "daily_total_costs_inr",
        "daily_net_pnl_inr",
        "has_open_position",
    ),
    optional_columns=(
        "option_mtm_inr",
        "daily_option_gross_pnl_inr",
        "daily_hedge_gross_pnl_inr",
        "daily_explicit_charges_inr",
        "daily_slippage_inr",
        "theta_pnl_inr",
        "vega_pnl_inr",
        "option_delta_pnl_inr",
        "option_gamma_pnl_inr",
        "hedged_delta_gamma_pnl_inr",
        "residual_higher_order_pnl_inr",
        "open_position_id",
        "hedge_signed_lots",
        "net_delta_lots",
        "portfolio_gamma_units",
        "portfolio_theta_per_day_inr",
        "portfolio_vega_inr",
        "required_span_inr",
        "required_exposure_inr",
        "total_required_margin_inr",
        "margin_utilization_pct",
        "margin_approved",
        "signal_action",
        "entry_skip_reason",
        "exit_reason",
    ),
)

TRADE_LOG_SCHEMA = TableSchemaSpec(
    name="trade_log",
    required_columns=(
        "position_id",
        "structure_type",
        "entry_signal_date",
        "entry_date",
        "exit_date",
        "exit_reason",
        "net_pnl_inr",
        "is_closed",
    ),
    optional_columns=(
        "target_expiry",
        "atm_strike",
        "lots",
        "lot_size",
        "initial_credit_ref_inr",
        "initial_credit_exec_inr",
        "gross_option_pnl_inr",
        "gross_hedge_pnl_inr",
        "explicit_charges_inr",
        "slippage_inr",
        "total_costs_inr",
        "holding_trading_days",
        "hedge_rebalance_count",
    ),
)

COST_BREAKDOWN_SCHEMA = TableSchemaSpec(
    name="cost_breakdown",
    required_columns=(
        "fill_id",
        "position_id",
        "signal_date",
        "fill_date",
        "contract_symbol",
        "instrument_type",
        "side",
        "quantity_lots",
        "lot_size",
        "reference_price",
        "effective_fill_price",
        "brokerage_inr",
        "stt_inr",
        "exchange_txn_inr",
        "sebi_turnover_inr",
        "stamp_duty_inr",
        "gst_inr",
        "slippage_inr",
        "total_charges_inr",
        "total_cost_with_slippage_inr",
    ),
    optional_columns=(
        "intent_id",
        "signal_id",
        "leg_id",
        "quote_date",
        "trade_tag",
        "execution_channel",
        "quantity_units",
        "turnover_inr",
        "slippage_per_unit_inr",
        "cost_schedule_version",
        "is_placeholder_schedule",
    ),
)

METRICS_SCHEMA = TableSchemaSpec(
    name="metrics",
    required_columns=(
        "scope",
        "num_trading_days",
        "starting_capital_inr",
        "ending_equity_inr",
        "total_pnl_inr",
        "total_return_pct",
        "cagr_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_pct",
        "num_trades",
        "win_rate_pct",
        "profit_factor",
        "time_in_market_pct",
    ),
    optional_columns=(
        "annualized_vol_pct",
        "excess_sharpe_ratio",
        "excess_cagr_pct",
        "excess_risk_free_rate_annual",
        "collateralized_total_return_pct",
        "collateralized_cagr_pct",
        "return_on_avg_active_margin_pct",
        "ann_return_on_avg_active_margin_pct",
        "ann_return_on_avg_margin_pct",
        "max_drawdown_duration_days",
        "calmar_ratio",
        "winning_trades",
        "losing_trades",
        "avg_win_inr",
        "avg_loss_inr",
        "expectancy_inr",
        "avg_margin_utilization_pct",
        "avg_active_margin_utilization_pct",
        "max_margin_utilization_pct",
        "total_explicit_charges_inr",
        "total_slippage_inr",
        "total_costs_with_slippage_inr",
    ),
)

REJECTED_ORDERS_SCHEMA = TableSchemaSpec(
    name="rejected_orders",
    required_columns=(
        "trade_date",
        "intent_id",
        "signal_id",
        "purpose",
        "total_required_margin_inr",
        "available_margin_inr",
        "rejection_reason",
    ),
    optional_columns=(
        "required_span_inr",
        "required_exposure_inr",
        "utilization_ratio",
    ),
)

STRESS_SCENARIOS_SCHEMA = TableSchemaSpec(
    name="stress_scenarios",
    required_columns=(
        "scenario_name",
        "portfolio_capital_inr",
        "total_shock_pnl_inr",
        "loss_pct_of_capital",
    ),
    optional_columns=(
        "spot_before",
        "spot_after",
        "iv_before",
        "iv_after",
        "spread_multiplier",
        "mtm_pnl_inr",
        "liquidation_charges_inr",
        "liquidation_slippage_inr",
        "post_shock_required_margin_inr",
        "post_shock_margin_approved",
    ),
)

COST_SENSITIVITY_SCHEMA = TableSchemaSpec(
    name="cost_sensitivity",
    required_columns=(
        "cost_multiplier",
        "gross_total_pnl_inr",
        "total_costs_inr",
        "net_total_pnl_inr",
        "net_sharpe",
        "net_max_drawdown_pct",
    ),
    optional_columns=(
        "explicit_charges_inr",
        "slippage_inr",
        "net_return_pct",
        "num_trades",
    ),
)

FORECASTS_SCHEMA = TableSchemaSpec(
    name="oos_rv_forecasts",
    required_columns=("date", "rv_forecast", "fold_id"),
)

RAW_PREDICTIONS_SCHEMA = TableSchemaSpec(
    name="raw_oos_predictions",
    required_columns=("date", "fold_id", "model_name", "y_true", "y_pred"),
)

WALK_FORWARD_METRICS_SCHEMA = TableSchemaSpec(
    name="walk_forward_metrics",
    required_columns=("scope", "fold_id", "model_name", "n_obs", "rmse", "qlike"),
    optional_columns=("mz_alpha", "mz_beta", "mz_r2", "mz_wald_stat", "mz_wald_pvalue"),
)

DAILY_FEATURES_SCHEMA = TableSchemaSpec(
    name="daily_features",
    required_columns=("trade_date", "atm_iv"),
    optional_columns=(
        "cm_30d_atm_iv",
        "iv_rank",
        "cm_30d_iv_rank",
        "iv_percentile",
        "rv_5d",
        "rv_21d",
        "rv_63d",
        "iv_rv_spread",
        "cm_30d_iv_rv_spread",
        "target_skew_25d",
        "cm_30d_skew_25d",
        "skew",
        "term_slope",
        "near_fut_basis_pct",
        "basis",
        "pcr_oi",
        "near_expiry_pcr_oi",
        "pcr",
        "fut_oi_buildup_regime",
        "india_vix",
        "forward_source",
        "underlying_spot",
        "dte",
    ),
)

QUALITY_ANOMALIES_SCHEMA = TableSchemaSpec(
    name="quality_anomalies",
    required_columns=("trade_date", "contract_symbol", "check_name", "reason", "detail"),
)

DAILY_QUALITY_SCHEMA = TableSchemaSpec(
    name="daily_quality_report",
    required_columns=(
        "trade_date",
        "total_rows",
        "valid_rows",
        "iv_solver_failure_rate",
        "quality_gate_passed",
    ),
    optional_columns=(
        "opt_rows",
        "fut_rows",
        "duplicate_contract_rows",
        "zero_settle_rows",
        "stale_settle_rows",
        "zero_volume_option_rows",
        "negative_price_rows",
        "zero_price_rows",
        "ohlc_violation_rows",
        "settle_close_anomaly_rows",
        "oi_jump_outlier_rows",
        "parity_violation_rows",
        "parity_flagged",
        "iv_active_opt_count",
        "iv_solver_failures",
    ),
)

PARAMETER_GRID_SCHEMA = TableSchemaSpec(
    name="parameter_grid",
    required_columns=(
        "iv_rank_threshold",
        "iv_rv_threshold",
        "stop_loss_multiple",
        "num_trades",
        "net_total_pnl_inr",
        "net_sharpe",
        "net_max_drawdown_pct",
    ),
    optional_columns=(
        "gross_total_pnl_inr",
        "net_return_pct",
        "win_rate_pct",
        "profit_factor",
        "is_best_cell",
    ),
)

PAPER_TRADES_SCHEMA = TableSchemaSpec(
    name="paper_trades",
    required_columns=(
        "fill_id",
        "trade_date",
        "side",
        "trading_symbol",
        "lots",
        "lot_size",
        "fill_price",
        "quote_bid",
        "quote_ask",
        "total_charges_inr",
    ),
    optional_columns=(
        "executed_at_ist",
        "exchange_segment",
        "instrument_token",
        "expiry_date",
        "strike_price",
        "option_type",
        "quantity_units",
        "spot_at_fill",
        "gross_turnover_inr",
        "brokerage_inr",
        "stt_inr",
        "exchange_txn_inr",
        "sebi_turnover_inr",
        "stamp_duty_inr",
        "gst_inr",
        "cash_after_inr",
        "realized_gross_pnl_inr",
        "implied_vol",
        "delta",
        "gamma",
        "theta_per_day",
        "vega_per_pct",
    ),
)

# Map friendly prompt aliases -> actual repo Parquet column names (resolved dynamically).
FEATURE_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "skew": ("cm_30d_skew_25d", "target_skew_25d", "skew"),
    "basis": ("near_fut_basis_pct", "basis"),
    "pcr": ("pcr_oi", "near_expiry_pcr_oi", "pcr"),
    "PCR": ("pcr_oi", "near_expiry_pcr_oi", "pcr"),
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BannerMessage(_StrictModel):
    """Persistent honesty/safety banner rendered across dashboard views."""

    severity: Literal["warning", "caution", "info"]
    code: str
    message: str


class HealthResponse(_StrictModel):
    """Read-only API health status."""

    status: Literal["ok"] = "ok"
    read_only: bool = True
    version: str = "0.1.0"
    disclaimer: str = FOOTER_DISCLAIMER


class AuthStatusResponse(_StrictModel):
    """Current HttpOnly cookie authentication status for private live endpoints."""

    auth_enabled: bool
    authenticated: bool


class AuthLoginRequest(_StrictModel):
    """Token login payload used solely to issue an HttpOnly session cookie."""

    token: str = Field(min_length=1)


class ClosedSpotBar(_StrictModel):
    """Strictly causal closed 5-minute NIFTY spot bar."""

    trade_date: str
    bar_start_ist: str
    bar_close_ist: str
    open: float
    high: float
    low: float
    close: float
    tick_count: int
    emitted_at_ist: str | None = None


class GapEvent(_StrictModel):
    """Single in-market gap event from collector ``gaps.jsonl``."""

    gap_start_ist: str
    gap_end_ist: str
    duration_ms: int
    reason: str


class LiveHealthResponse(_StrictModel):
    """Stage 1 live collector, tailer, and EC2 resource health snapshot."""

    status: Literal["healthy", "degraded", "stale", "no_data"] = "no_data"
    updated_at_ist: str | None = None
    trade_date: str | None = None
    collector_data_dir: str | None = None
    day_dir_exists: bool = False
    parts_seen_count: int = 0
    last_part_name: str | None = None
    last_part_age_seconds: float | None = None
    flush_lag_ms: int | None = None
    rows_ingested: int = 0
    new_rows_last_poll: int = 0
    stale_rows: int = 0
    stale_rate: float = 0.0
    market_is_open: bool = False
    market_session_label: str = "UNKNOWN"
    market_is_expiry_day: bool = False
    market_open_ist: str | None = None
    market_close_ist: str | None = None
    gaps_today_count: int = 0
    gaps_today_seconds: float = 0.0
    gaps_today: list[GapEvent] = Field(default_factory=list)
    quality_report_status: str | None = None
    quality_report: dict[str, Any] | None = None
    compacted_fallback_used: bool = False
    compacted_fallback_count: int = 0
    last_bar_close_ist: str | None = None
    bars_emitted_last_poll: int = 0
    disk_free_gb: float | None = None
    mem_available_mb: float | None = None
    model_status: Literal["no_model", "shadow", "display_only", "active"] = "no_model"
    last_error: str | None = None


class LiveMarketResponse(_StrictModel):
    """Stage 1 latest spot, future, VIX, closed 5m bars, and near-ATM option quotes."""

    updated_at_ist: str | None = None
    trade_date: str | None = None
    last_epoch_ms: int = 0
    spot: dict[str, Any] | None = None
    future: dict[str, Any] | None = None
    vix: dict[str, Any] | None = None
    basis_pts: float | None = None
    bars_closed_count: int = 0
    last_bar_close_ist: str | None = None
    closed_bars_session_label: Literal["CURRENT_SESSION", "PREVIOUS_SESSION", "NONE"] = "NONE"
    closed_bars_trade_date: str | None = None
    closed_spot_5m: list[ClosedSpotBar] = Field(default_factory=list)
    options_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    model_status: Literal["no_model", "shadow", "display_only", "active"] = "no_model"


class LiveVolatilityResponse(_StrictModel):
    """Stage 2 causal intraday RV, ATM IV, term slope, and optional har_rv_h1 vol gate."""

    updated_at_ist: str | None = None
    trade_date: str | None = None
    closed_bars_count: int = 0
    return_intervals_count: int = 0
    realized_var_intraday_so_far: float | None = None
    realized_vol_intraday_pace_ann: float | None = None
    realized_vol_reason: str | None = None
    spot_ltp: float | None = None
    india_vix_level: float | None = None
    basis_pts: float | None = None
    atm_expiry_date: str | None = None
    atm_strike: float | None = None
    atm_iv_ce: float | None = None
    atm_iv_pe: float | None = None
    atm_iv_mid: float | None = None
    atm_iv_reason: str | None = None
    next_expiry_date: str | None = None
    next_atm_iv_mid: float | None = None
    iv_term_slope: float | None = None
    rv_to_atm_iv_ratio: float | None = None
    vol_regime: Literal["LOW_VOL", "NORMAL_VOL", "HIGH_VOL", "UNKNOWN"] = "UNKNOWN"
    vol_regime_source: str | None = None
    vol_regime_thresholds: dict[str, float] = Field(default_factory=dict)
    hmm_status: str = "disabled_pending_positive_oos_ev"
    model_status: Literal["no_model", "shadow", "display_only", "active"] = "no_model"
    model_version: str | None = None
    trained_cutoff: str | None = None
    har_rv_display_only: bool = False
    har_rv_model_id: str | None = None
    har_rv_qlike_var: float | None = None
    har_rv_h1_forecast_ann: float | None = None
    har_rv_h1_forecast_source: str | None = None
    cheapness_allow_entry: bool | None = None
    cheapness_ratio: float | None = None
    cheapness_reason: str | None = "no_model"


class LiveRegimeResponse(_StrictModel):
    """Stage 2 current volatility regime, VIX/basis context, and HMM gate status."""

    updated_at_ist: str | None = None
    trade_date: str | None = None
    vol_regime: Literal["LOW_VOL", "NORMAL_VOL", "HIGH_VOL", "UNKNOWN"] = "UNKNOWN"
    vol_regime_source: str | None = None
    vol_regime_thresholds: dict[str, float] = Field(default_factory=dict)
    atm_iv_mid: float | None = None
    india_vix_level: float | None = None
    basis_pts: float | None = None
    iv_term_slope: float | None = None
    rv_to_atm_iv_ratio: float | None = None
    hmm_status: str = "disabled_pending_positive_oos_ev"
    model_status: Literal["no_model", "shadow", "display_only", "active"] = "no_model"


class ErrorDetailResponse(_StrictModel):
    """Structured API error response."""

    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class RunListItem(_StrictModel):
    """Summary entry returned by ``GET /runs``."""

    id: str
    name: str
    description: str
    kind: Literal["backtest", "paper"]
    available: bool
    is_synthetic: bool
    is_placeholder_costs: bool
    sample_status: str
    period_start: str | None = None
    period_end: str | None = None
    holdout_start: str | None = None
    holdout_end: str | None = None
    num_trading_days: int | None = None
    num_trades: int | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    available_sources: dict[str, bool] = Field(default_factory=dict)
    empty_state_message: str | None = None
    equity_curve_matches_trade_log: bool = True


class RunListResponse(_StrictModel):
    """Response payload for ``GET /runs``."""

    runs: list[RunListItem]
    footer_disclaimer: str = FOOTER_DISCLAIMER


class SampleSizeMeta(_StrictModel):
    """Sample-size context accompanying headline metrics."""

    num_trades: int
    num_trading_days: int
    low_sample_warning: bool
    threshold: int = LOW_SAMPLE_TRADE_THRESHOLD


class MetricScopeRecord(_StrictModel):
    """Single GROSS or NET row from ``metrics.parquet``."""

    scope: str
    num_trading_days: int
    starting_capital_inr: float | None = None
    ending_equity_inr: float | None = None
    total_pnl_inr: float | None = None
    total_return_pct: float | None = None
    cagr_pct: float | None = None
    annualized_vol_pct: float | None = None
    sharpe_ratio: float | None = None
    excess_sharpe_ratio: float | None = None
    excess_cagr_pct: float | None = None
    excess_risk_free_rate_annual: float | None = None
    collateralized_total_return_pct: float | None = None
    collateralized_cagr_pct: float | None = None
    return_on_avg_active_margin_pct: float | None = None
    ann_return_on_avg_active_margin_pct: float | None = None
    ann_return_on_avg_margin_pct: float | None = None
    sortino_ratio: float | None = None
    max_drawdown_pct: float | None = None
    max_drawdown_duration_days: int | None = None
    calmar_ratio: float | None = None
    num_trades: int
    winning_trades: int | None = None
    losing_trades: int | None = None
    win_rate_pct: float | None = None
    profit_factor: float | None = None
    avg_win_inr: float | None = None
    avg_loss_inr: float | None = None
    expectancy_inr: float | None = None
    time_in_market_pct: float | None = None
    avg_margin_utilization_pct: float | None = None
    avg_active_margin_utilization_pct: float | None = None
    max_margin_utilization_pct: float | None = None
    total_explicit_charges_inr: float | None = None
    total_slippage_inr: float | None = None
    total_costs_with_slippage_inr: float | None = None


class DistributionBin(_StrictModel):
    """Single histogram bin for bootstrap sample distributions."""

    label: str
    bin_min: float
    bin_max: float
    count: int


class BootstrapCiBand(_StrictModel):
    """Block-bootstrap confidence interval attached to Sharpe / MaxDD headline cards."""

    metric: str
    point_estimate: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_level: float = 0.95
    n_bootstrap: int
    block_length: int
    source: Literal["metadata", "computed_daily_block_bootstrap"]
    histogram_bins: list[DistributionBin] = Field(default_factory=list)


class DsrAssumptionRow(_StrictModel):
    """Deflated Sharpe ratio under a given trial count and Sharpe dispersion assumption."""

    trials: int
    trial_sr_std_label: str
    trial_sr_std: float
    observed_sharpe: float
    benchmark_sharpe: float
    dsr: float
    z_score: float


class RunSummaryResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/summary``."""

    run_id: str
    name: str
    description: str
    kind: Literal["backtest", "paper"]
    is_synthetic: bool
    is_placeholder_costs: bool
    placeholder_cost_versions: list[str] = Field(default_factory=list)
    sample_status: str
    in_sample_note: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    holdout_start: str | None = None
    holdout_end: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    sample_size: SampleSizeMeta | None = None
    metrics_gross: MetricScopeRecord | None = None
    metrics_net: MetricScopeRecord | None = None
    bootstrap_cis: list[BootstrapCiBand] = Field(default_factory=list)
    dsr_table: list[DsrAssumptionRow] = Field(default_factory=list)
    missing_optional_columns: dict[str, list[str]] = Field(default_factory=dict)
    available_sources: dict[str, bool] = Field(default_factory=dict)
    available_reports: list[str] = Field(default_factory=list)
    empty_state_message: str | None = None
    equity_curve_matches_trade_log: bool = True
    model_role_label: str = MODEL_ROLE_LABEL
    footer_disclaimer: str = FOOTER_DISCLAIMER


class EquityPoint(_StrictModel):
    """Single equity/drawdown/margin/attribution point (daily or downsampled)."""

    trade_date: str
    underlying_spot: float | None = None
    cash_inr: float | None = None
    option_mtm_inr: float | None = None
    equity_net_inr: float | None = None
    equity_gross_inr: float | None = None
    drawdown_net_pct: float | None = None
    drawdown_gross_pct: float | None = None
    daily_gross_pnl_inr: float | None = None
    daily_net_pnl_inr: float | None = None
    daily_option_gross_pnl_inr: float | None = None
    daily_hedge_gross_pnl_inr: float | None = None
    daily_explicit_charges_inr: float | None = None
    daily_slippage_inr: float | None = None
    daily_total_costs_inr: float | None = None
    theta_pnl_inr: float | None = None
    vega_pnl_inr: float | None = None
    option_delta_pnl_inr: float | None = None
    option_gamma_pnl_inr: float | None = None
    hedged_delta_gamma_pnl_inr: float | None = None
    residual_higher_order_pnl_inr: float | None = None
    rolling_sharpe_63d: float | None = None
    rolling_sharpe_252d: float | None = None
    has_open_position: bool
    open_position_id: str | None = None
    hedge_signed_lots: int | None = None
    net_delta_lots: float | None = None
    portfolio_gamma_units: float | None = None
    portfolio_theta_per_day_inr: float | None = None
    portfolio_vega_inr: float | None = None
    required_span_inr: float | None = None
    required_exposure_inr: float | None = None
    total_required_margin_inr: float | None = None
    margin_utilization_pct: float | None = None
    margin_approved: bool | None = None
    signal_action: str | None = None
    entry_skip_reason: str | None = None
    exit_reason: str | None = None
    period_tag: Literal["in_sample", "holdout", "paper"] = "in_sample"


class MarginShortfallEvent(_StrictModel):
    """Day where ``margin_approved`` was False or ``exit_reason`` mentions shortfall."""

    trade_date: str
    open_position_id: str | None = None
    total_required_margin_inr: float | None = None
    margin_utilization_pct: float | None = None
    exit_reason: str | None = None


class DailyPnlDistribution(_StrictModel):
    """Summary statistics of daily net PnL over the filtered window."""

    count: int
    mean_inr: float | None = None
    std_inr: float | None = None
    skewness: float | None = None
    excess_kurtosis: float | None = None
    min_inr: float | None = None
    max_inr: float | None = None


class EquityResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/equity``."""

    run_id: str
    available: bool
    total_points: int
    filtered_points: int
    returned_points: int
    downsampled: bool
    missing_optional_columns: list[str] = Field(default_factory=list)
    points: list[EquityPoint]
    margin_shortfall_events: list[MarginShortfallEvent] = Field(default_factory=list)
    daily_pnl_stats: DailyPnlDistribution | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class TradeSummaryRow(_StrictModel):
    """Trade row returned by ``GET /runs/{id}/trades``."""

    position_id: str
    structure_type: str
    entry_signal_date: str
    entry_date: str
    exit_date: str | None = None
    exit_reason: str | None = None
    target_expiry: str | None = None
    atm_strike: float | None = None
    lots: int | None = None
    lot_size: int | None = None
    initial_credit_ref_inr: float | None = None
    initial_credit_exec_inr: float | None = None
    gross_option_pnl_inr: float | None = None
    gross_hedge_pnl_inr: float | None = None
    explicit_charges_inr: float | None = None
    slippage_inr: float | None = None
    total_costs_inr: float | None = None
    net_pnl_inr: float | None = None
    holding_trading_days: int | None = None
    hedge_rebalance_count: int | None = None
    is_closed: bool
    period_tag: Literal["in_sample", "holdout", "paper"] = "in_sample"


class TradesResponse(_StrictModel):
    """Paginated trade list returned by ``GET /runs/{id}/trades``."""

    run_id: str
    available: bool
    is_paper: bool
    total_trades: int
    offset: int
    limit: int
    trades: list[TradeSummaryRow]
    paper_fills: list[dict[str, Any]] = Field(default_factory=list)
    missing_optional_columns: list[str] = Field(default_factory=list)
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class TradeTimelinePoint(_StrictModel):
    """Daily timeline point inside the trade inspector."""

    trade_date: str
    underlying_spot: float | None = None
    daily_gross_pnl_inr: float | None = None
    daily_net_pnl_inr: float | None = None
    cumulative_net_pnl_inr: float | None = None
    net_delta_lots: float | None = None
    hedge_signed_lots: int | None = None
    margin_utilization_pct: float | None = None
    theta_pnl_inr: float | None = None
    vega_pnl_inr: float | None = None
    hedged_delta_gamma_pnl_inr: float | None = None
    daily_hedge_gross_pnl_inr: float | None = None
    residual_higher_order_pnl_inr: float | None = None
    daily_total_costs_inr: float | None = None


class LegCostRow(_StrictModel):
    """Single fill row from ``cost_breakdown.parquet`` (legs and hedge fills)."""

    fill_id: str
    leg_id: str | None = None
    trade_tag: str | None = None
    signal_date: str
    fill_date: str
    quote_date: str | None = None
    contract_symbol: str
    instrument_type: str
    side: str
    execution_channel: str | None = None
    quantity_lots: int
    lot_size: int
    quantity_units: int | None = None
    reference_price: float
    effective_fill_price: float
    turnover_inr: float | None = None
    slippage_per_unit_inr: float | None = None
    slippage_inr: float
    brokerage_inr: float
    stt_inr: float
    exchange_txn_inr: float
    sebi_turnover_inr: float
    stamp_duty_inr: float
    gst_inr: float
    total_charges_inr: float
    total_cost_with_slippage_inr: float
    cost_schedule_version: str | None = None
    is_placeholder_schedule: bool | None = None


class SignalVsFillRow(_StrictModel):
    """Explicit signal-date vs actual fill-date comparison row."""

    fill_id: str
    trade_tag: str | None = None
    contract_symbol: str
    side: str
    signal_date: str
    fill_date: str
    reference_price: float
    effective_fill_price: float
    price_diff_inr: float
    slippage_inr: float


class GreekAttributionItem(_StrictModel):
    """Waterfall item for per-trade Greek attribution."""

    component: str
    label: str
    value_inr: float


class TradeDetailResponse(_StrictModel):
    """Full trade inspector payload for ``GET /runs/{id}/trades/{trade_id}``."""

    run_id: str
    trade: TradeSummaryRow
    timeline_source: Literal["open_position_id", "date_range_fallback", "unavailable"]
    timeline: list[TradeTimelinePoint]
    legs_and_hedges: list[LegCostRow]
    cost_totals: dict[str, float]
    greek_attribution: list[GreekAttributionItem]
    signal_vs_fill: list[SignalVsFillRow]
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class FeaturesResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/features``."""

    run_id: str
    available: bool
    requested_columns: list[str]
    resolved_columns: dict[str, str]
    available_columns: list[str]
    missing_optional_columns: list[str] = Field(default_factory=list)
    total_points: int
    returned_points: int
    downsampled: bool
    rows: list[dict[str, Any]]
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class FoldBoundary(_StrictModel):
    """Start/end date summary of a single walk-forward fold."""

    fold_id: int
    start_date: str
    end_date: str
    n_obs: int


class ForecastPoint(_StrictModel):
    """OOS volatility forecast anchored at the date MADE (never shifted forward)."""

    date: str
    rv_forecast: float | None = None
    fold_id: int
    y_true: float | None = None
    forecast_error: float | None = None
    forecast_minus_realized: float | None = None
    outcome_known_date: str | None = None


class WalkForwardMetricRow(_StrictModel):
    """Evaluation metric row from ``walk_forward_metrics.parquet``."""

    scope: str
    fold_id: int | None = None
    model_name: str
    n_obs: int
    rmse: float | None = None
    qlike: float | None = None
    mz_alpha: float | None = None
    mz_beta: float | None = None
    mz_r2: float | None = None
    mz_wald_stat: float | None = None
    mz_wald_pvalue: float | None = None


class ForecastsResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/forecasts``."""

    run_id: str
    available: bool
    model_role_label: str = MODEL_ROLE_LABEL
    date_semantics: str = (
        "Forecasts are plotted at the exact date MADE (as-of t); never shifted forward."
    )
    total_points: int
    returned_points: int
    downsampled: bool
    label_horizon_days: int | None = None
    purge_days: int | None = None
    embargo_days: int | None = None
    folds: list[FoldBoundary]
    points: list[ForecastPoint]
    walk_forward_metrics: list[WalkForwardMetricRow] = Field(default_factory=list)
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class FillsResponse(_StrictModel):
    """Paginated per-fill rows from ``cost_breakdown.parquet`` (entries, exits, hedges)."""

    run_id: str
    available: bool
    total_fills: int
    offset: int
    limit: int
    fills: list[LegCostRow]
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class QualitySummary(_StrictModel):
    """Aggregate quality gate counts across filtered dates."""

    total_days: int
    passed_days: int
    failed_days: int
    parity_flagged_days: int
    mean_iv_solver_failure_rate: float | None = None
    max_iv_solver_failure_rate: float | None = None


class QualityResponse(_StrictModel):
    """Paginated response payload for ``GET /runs/{id}/quality``."""

    run_id: str
    available: bool
    total_days: int
    offset: int
    limit: int
    summary: QualitySummary | None = None
    missing_optional_columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]]
    cache_freshness: dict[str, Any] | None = None
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class QualityAnomaliesResponse(_StrictModel):
    """Paginated anomaly rows from ``quality_anomalies.parquet``."""

    run_id: str
    available: bool
    total_anomalies: int
    offset: int
    limit: int
    check_counts: dict[str, int] = Field(default_factory=dict)
    rows: list[dict[str, Any]]
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class KillSwitchLimits(_StrictModel):
    """Pre-registered forward paper-trading kill criteria (display only)."""

    strategy_id: str
    registration_date: str | None = None
    sample_status: str
    min_closed_trades: int
    min_calendar_weeks: int
    max_drawdown_pct: float
    min_spread_adjusted_net_pnl_inr: float
    max_consecutive_stop_losses: int
    max_forced_margin_shortfalls: int
    max_p75_fut_spread_bps: float | None = None
    max_p75_opt_spread_bps: float | None = None


class PaperStatusResponse(_StrictModel):
    """Read-only paper-run status, kill criteria, spread comparison, and benchmark overlay."""

    run_id: str
    is_paper_run: bool
    has_paper_data: bool
    kill_switches: KillSwitchLimits | None = None
    cost_placeholder_spreads: dict[str, Any] = Field(default_factory=dict)
    observed_spread_summary: list[dict[str, Any]] = Field(default_factory=list)
    spread_calibration_report: dict[str, Any] = Field(default_factory=dict)
    paper_vs_backtest: list[dict[str, Any]] = Field(default_factory=list)
    compare_run_id: str | None = None
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class StressResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/stress``."""

    run_id: str
    available: bool
    rows: list[dict[str, Any]]
    missing_optional_columns: list[str] = Field(default_factory=list)
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class CostSensitivityResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/cost-sensitivity``."""

    run_id: str
    available: bool
    rows: list[dict[str, Any]]
    missing_optional_columns: list[str] = Field(default_factory=list)
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class RejectedOrdersResponse(_StrictModel):
    """Paginated response payload for ``GET /runs/{id}/rejected-orders``."""

    run_id: str
    available: bool
    total_rejected: int
    offset: int
    limit: int
    reason_counts: dict[str, int]
    rows: list[dict[str, Any]]
    missing_optional_columns: list[str] = Field(default_factory=list)
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class AttributionSeriesPoint(_StrictModel):
    """Cumulative attribution curve point."""

    trade_date: str
    cum_theta_pnl_inr: float
    cum_vega_pnl_inr: float
    cum_hedged_delta_gamma_pnl_inr: float
    cum_hedge_pnl_inr: float
    cum_residual_pnl_inr: float
    cum_explicit_charges_inr: float
    cum_slippage_inr: float
    cum_net_pnl_inr: float


class YearlyAttributionRow(_StrictModel):
    """Annual stacked attribution summary."""

    year: int
    theta_pnl_inr: float
    vega_pnl_inr: float
    hedged_delta_gamma_pnl_inr: float
    hedge_pnl_inr: float
    residual_pnl_inr: float
    explicit_charges_inr: float
    slippage_inr: float
    net_pnl_inr: float
    gross_pnl_inr: float = 0.0
    option_delta_gamma_pnl_inr: float = 0.0


class YearlyCostBreakdownRow(_StrictModel):
    """Annual itemized transaction-cost totals and share of gross PnL."""

    year: int
    brokerage_inr: float
    stt_inr: float
    exchange_txn_inr: float
    sebi_turnover_inr: float
    stamp_duty_inr: float
    gst_inr: float
    slippage_inr: float
    total_charges_inr: float
    total_cost_with_slippage_inr: float
    gross_pnl_inr: float
    cost_pct_of_gross: float | None = None


class AttributionResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/attribution``."""

    run_id: str
    available: bool
    has_attribution_columns: bool = True
    missing_optional_columns: list[str] = Field(default_factory=list)
    total_points: int
    returned_points: int
    downsampled: bool
    totals: dict[str, float]
    series: list[AttributionSeriesPoint]
    yearly: list[YearlyAttributionRow]
    cost_by_type: dict[str, float] = Field(default_factory=dict)
    cost_by_type_yearly: list[YearlyCostBreakdownRow] = Field(default_factory=list)
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class ParameterGridResponse(_StrictModel):
    """Response payload for ``GET /runs/{id}/parameter-grid``."""

    run_id: str
    available: bool
    is_in_sample: bool = True
    in_sample_label: str = IN_SAMPLE_GRID_LABEL
    rows: list[dict[str, Any]]
    missing_optional_columns: list[str] = Field(default_factory=list)
    empty_state_message: str | None = None
    banners: list[BannerMessage] = Field(default_factory=list)
    footer_disclaimer: str = FOOTER_DISCLAIMER


class ReportListResponse(_StrictModel):
    """List of markdown reports associated with a run."""

    run_id: str
    reports: list[str]


class ReportContentResponse(_StrictModel):
    """Contents of one read-only markdown report."""

    run_id: str
    report_name: str
    content_markdown: str
