"""Deterministic daily event-driven EOD options & futures backtesting engine.

Causality & lookahead protections:
  1. Signals on trading day ``t`` are generated strictly from market data, features,
     and OOS forecasts with ``date <= t``. No slice or peek of ``t + 1`` occurs during
     signal evaluation.
  2. Orders emitted at day ``t`` close always execute on trading day ``t + 1`` (or next
     valid market session) at configurable ``t + 1`` prices adjusted by spread/size
     slippage. Same-day fills and future-quoted fills raise ``ExecutionTimingError``.
  3. Cash and equity conservation holds identically each day:
     ``equity_t - equity_{t-1} == gross_option_pnl + gross_hedge_pnl - total_costs``.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal, Protocol

import numpy as np
import polars as pl

from core.contracts.execution import (
    CostConfig,
    MarginEvaluationResult,
    OrderIntent,
    OrderLegIntent,
    OrderPurpose,
    OrderSide,
    OrderType,
    TimeInForce,
    route_order_intent_pure,
)
from core.contracts.market_data import (
    SYNTHETIC_DATA_WARNING_MESSAGE,
    ExpiryType,
    InstrumentType,
    OptionType,
    SyntheticDataWarning,
)
from core.contracts.models import SignalAction, StrategyConfig, TradingSignal
from core.contracts.processing import PricingKernelPort
from ml.evaluation.backtest.analytics.attribution import (
    DailyPnlAttribution,
    build_daily_pnl_attribution,
)
from ml.evaluation.backtest.analytics.metrics import (
    BacktestMetricsSummary,
    evaluate_backtest_metrics_pure,
)
from ml.evaluation.backtest.config import resolve_cost_schedule
from ml.evaluation.backtest.portfolio.expiry import (
    FuturesExpiryAction,
    build_expiring_option_settlements,
    plan_futures_expiry_action,
    resolve_futures_final_settlement_price,
)
from ml.evaluation.backtest.portfolio.hedging import (
    evaluate_legs_delta_hedge,
    select_hedge_futures_contract,
)
from ml.evaluation.backtest.portfolio.positions import (
    FuturesHedgeLegPosition,
    LotSizeEffectiveRule,
    MultiLegPosition,
    OptionLegPosition,
    PositionStructureType,
    build_short_straddle_legs,
    compute_cost_to_close_inr,
    compute_option_legs_mtm_value_inr_pure,
    mark_option_legs_with_market_data,
    resolve_forward_for_expiry_day,
    resolve_point_in_time_lot_size,
)
from ml.evaluation.backtest.risk_costs.costs import (
    ExecutionChannel,
    FillCostBreakdown,
    compute_fill_cost_pure,
)
from ml.evaluation.backtest.risk_costs.margin import (
    MarginShortfallRule,
    evaluate_position_margin_pure,
)

logger = logging.getLogger(__name__)

_NSE_EOD_UTC_HOUR: int = 10
_NSE_EOD_UTC_MINUTE: int = 0
_PRICE_AUDIT_TOL: float = 1e-6


class ExecutionTimingError(RuntimeError):
    """Raised when an execution fill violates T+1 causality (same-day or future quote)."""


class FillPriceMode(StrEnum):
    """Configurable day-(t+1) EOD reference price field prior to slippage."""

    SETTLE = "settle_price"
    CLOSE = "close"
    MID = "mid"
    WORST_QUOTE = "worst_quote"


@dataclass(frozen=True, slots=True)
class BacktestRunConfig:
    """Operational execution and risk controls for the Pass 4 backtest engine."""

    fill_price_mode: FillPriceMode = FillPriceMode.SETTLE
    iv_feature_column: Literal["atm_iv", "cm_30d_atm_iv"] = "atm_iv"
    iv_rank_column: Literal["iv_rank", "cm_30d_iv_rank"] = "iv_rank"
    require_warm_iv_rank: bool = True
    require_ok_quality_status: bool = True
    max_iv_solver_failure_rate: float = 0.25
    futures_roll_before_dte: int = 1
    margin_shortfall_rule: MarginShortfallRule = MarginShortfallRule.FORCE_CLOSE_ALL
    apply_costs: bool = True
    apply_slippage: bool = True
    max_slippage_bps: float = 500.0
    override_seed: int | None = None
    verify_fill_causality: bool = True
    allow_unquoted_exit_model_fallback: bool = True
    lot_size_schedule: tuple[LotSizeEffectiveRule, ...] = ()
    holidays: frozenset[date] = frozenset()
    enable_vol_scaled_margin: bool = False
    margin_vol_reference: float = 0.15
    margin_vol_max_multiplier: float = 4.0
    margin_vol_by_date: dict[date, float] | None = None


@dataclass(frozen=True, slots=True)
class FillQuote:
    """Market quote observed on ``quote_date`` used to fill an ``OrderLegIntent``."""

    contract_symbol: str
    quote_date: date
    reference_price: float
    bid_ask_spread: float
    tick_size: float
    lot_size: int


class FillProvider(Protocol):
    """Plug-in interface supplying day-(t+1) execution quotes from EOD bars."""

    def get_fill_quote(
        self,
        *,
        leg: OrderLegIntent,
        signal_date: date,
        execution_date: date,
        day_chain: pl.DataFrame,
        fill_price_mode: FillPriceMode,
        tick_size: float,
    ) -> FillQuote | None:
        """Return quote on ``execution_date`` for ``leg``, or ``None`` if unavailable."""
        ...


def _resolve_expiry_day_option_intrinsic(
    row: dict[str, Any],
) -> tuple[float, bool] | None:
    """Recover true option intrinsic when NSE dte==0 SETTLE_PR stores 0 or underlying spot."""
    if str(row.get("instrument_type", "")).upper() != "OPTIDX":
        return None
    if int(row.get("dte", 1)) != 0:
        return None
    spot = float(row.get("underlying_spot", 0.0))
    strike = float(row.get("strike_price", 0.0))
    opt_tp = str(row.get("option_type", "")).upper()
    if spot <= 0.0 or strike <= 0.0 or opt_tp not in ("CE", "PE"):
        return None

    raw_settle = float(row["settle_price"])
    spot_tol = max(1.0, 0.002 * spot)
    if raw_settle > 0.0 and abs(raw_settle - spot) > spot_tol:
        return None

    final_spot = (
        raw_settle
        if (raw_settle > 0.0 and abs(raw_settle - spot) <= spot_tol)
        else spot
    )
    intrinsic = (
        max(0.0, final_spot - strike)
        if opt_tp == "CE"
        else max(0.0, strike - final_spot)
    )
    bid = float(row["bid"])
    ask = float(row["ask"])
    proxy_was_spot_based = (
        ask >= bid > 0.0 and abs(0.5 * (bid + ask) - final_spot) <= spot_tol
    )
    return float(intrinsic), bool(proxy_was_spot_based)


def resolve_bar_reference_price(
    row: dict[str, Any],
    *,
    side: OrderSide,
    fill_price_mode: FillPriceMode,
) -> tuple[float, float]:
    """Extract ``(reference_price, bid_ask_spread)`` from one market row."""
    bid = float(row["bid"])
    ask = float(row["ask"])
    spread = max(0.0, ask - bid)

    expiry_fix = _resolve_expiry_day_option_intrinsic(row)
    if expiry_fix is not None:
        intrinsic_px, proxy_spot_corrupt = expiry_fix
        spread_too_wide = fill_price_mode == FillPriceMode.SETTLE and spread > max(
            1.0, intrinsic_px * 0.05
        )
        if proxy_spot_corrupt or spread_too_wide:
            spread = min(spread, max(0.05, intrinsic_px * 0.0015)) if intrinsic_px > 0.0 else 0.0
        eff_bid = max(0.0, intrinsic_px - 0.5 * spread)
        eff_ask = eff_bid + spread
    else:
        eff_bid = bid
        eff_ask = ask

    if fill_price_mode == FillPriceMode.SETTLE:
        ref = expiry_fix[0] if expiry_fix is not None else float(row["settle_price"])
    elif fill_price_mode == FillPriceMode.CLOSE:
        ref = float(row["close"])
    elif fill_price_mode == FillPriceMode.MID:
        if expiry_fix is not None and expiry_fix[1]:
            ref = expiry_fix[0]
        elif eff_bid > 0.0 and eff_ask >= eff_bid:
            ref = 0.5 * (eff_bid + eff_ask)
        else:
            ref = float(row["close"])
    else:
        if side == OrderSide.BUY:
            ref = eff_ask if (expiry_fix is not None or eff_ask > 0.0) else float(row["close"])
        else:
            ref = eff_bid if (expiry_fix is not None or eff_bid > 0.0) else float(row["close"])
    return float(ref), float(spread)


def validate_fill_causality_pure(
    *,
    signal_date: date,
    execution_date: date,
    quote_date: date,
    expected_bar_ref_price: float | None = None,
    actual_quote_ref_price: float | None = None,
    tol: float = _PRICE_AUDIT_TOL,
) -> None:
    """Reject any fill occurring on or before ``signal_date`` or using non-execution-day prices."""
    if execution_date <= signal_date:
        raise ExecutionTimingError(
            f"Same-day or backward fill prohibited: execution_date ({execution_date.isoformat()}) "
            f"must be strictly after signal_date ({signal_date.isoformat()})."
        )
    if quote_date != execution_date:
        raise ExecutionTimingError(
            f"Lookahead/stale quote leak detected: quote_date ({quote_date.isoformat()}) "
            f"must equal execution_date ({execution_date.isoformat()})."
        )
    if (
        expected_bar_ref_price is not None
        and actual_quote_ref_price is not None
        and abs(actual_quote_ref_price - expected_bar_ref_price) > tol
    ):
        raise ExecutionTimingError(
            f"Injected fill price {actual_quote_ref_price:.6f} on {execution_date.isoformat()} "
            f"does not match observed execution-day bar price {expected_bar_ref_price:.6f} "
            "(potential future-priced fill leak)."
        )


class DefaultEodFillProvider:
    """Standard causal EOD fill provider reading strictly from ``day_chain``."""

    def get_fill_quote(
        self,
        *,
        leg: OrderLegIntent,
        signal_date: date,
        execution_date: date,
        day_chain: pl.DataFrame,
        fill_price_mode: FillPriceMode,
        tick_size: float,
    ) -> FillQuote | None:
        if execution_date <= signal_date:
            raise ExecutionTimingError(
                f"Cannot fill leg {leg.contract_symbol} on signal_date {signal_date.isoformat()}."
            )
        rows = day_chain.filter(pl.col("contract_symbol") == leg.contract_symbol)
        if rows.height == 0:
            return None
        row = rows.row(0, named=True)
        quote_date = row["trade_date"]
        assert isinstance(quote_date, date)
        ref_px, spread = resolve_bar_reference_price(
            row, side=leg.side, fill_price_mode=fill_price_mode
        )
        return FillQuote(
            contract_symbol=leg.contract_symbol,
            quote_date=quote_date,
            reference_price=ref_px,
            bid_ask_spread=spread,
            tick_size=tick_size,
            lot_size=int(row["lot_size"]),
        )


@dataclass(frozen=True, slots=True)
class FillExecutionRecord:
    """Executed leg fill combining ``OrderLegIntent`` identifiers and itemized costs."""

    fill_id: str
    position_id: str
    intent_id: str
    signal_id: str
    leg_id: str
    signal_date: date
    fill_date: date
    quote_date: date
    trade_tag: str
    cost_breakdown: FillCostBreakdown


@dataclass(frozen=True, slots=True)
class RejectedOrderRecord:
    """Audit record emitted whenever pre-trade or execution-time risk rejects an intent."""

    trade_date: date
    intent_id: str
    signal_id: str
    purpose: str
    required_span_inr: float
    required_exposure_inr: float
    total_required_margin_inr: float
    available_margin_inr: float
    utilization_ratio: float
    rejection_reason: str


@dataclass(frozen=True, slots=True)
class MarginShortfallRecord:
    """Audit record logged whenever an open position breaches available margin."""

    trade_date: date
    position_id: str | None
    required_margin_inr: float
    available_margin_inr: float
    utilization_ratio: float
    action_taken: str
    reason: str


@dataclass(frozen=True, slots=True)
class ClosedTradeSummary:
    """Round-trip position record combining option legs, hedges, and itemized costs."""

    position_id: str
    structure_type: str
    entry_signal_date: date
    entry_date: date
    exit_date: date | None
    exit_reason: str
    target_expiry: date
    atm_strike: float
    lots: int
    lot_size: int
    initial_credit_ref_inr: float
    initial_credit_exec_inr: float
    gross_option_pnl_inr: float
    gross_hedge_pnl_inr: float
    explicit_charges_inr: float
    slippage_inr: float
    total_costs_inr: float
    net_pnl_inr: float
    holding_trading_days: int
    hedge_rebalance_count: int
    is_closed: bool


@dataclass(frozen=True, slots=True)
class _PendingOrder:
    signal: TradingSignal
    intent: OrderIntent
    signal_date: date
    trade_tag: str
    position_id: str | None


@dataclass(slots=True)
class _MutableTradeAccumulator:
    position_id: str
    structure_type: str
    entry_signal_date: date
    entry_date: date
    target_expiry: date
    atm_strike: float
    lots: int
    lot_size: int
    initial_credit_ref_inr: float
    initial_credit_exec_inr: float
    gross_option_pnl_inr: float = 0.0
    gross_hedge_pnl_inr: float = 0.0
    explicit_charges_inr: float = 0.0
    slippage_inr: float = 0.0
    holding_trading_days: int = 0
    hedge_rebalance_count: int = 0
    closing_hedge_only: bool = False


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Complete deterministic output bundle returned by ``run_eod_backtest``."""

    equity_curve: pl.DataFrame
    trade_log: pl.DataFrame
    cost_breakdown: pl.DataFrame
    signals: Sequence[TradingSignal]
    order_intents: Sequence[OrderIntent]
    rejected_orders: pl.DataFrame
    margin_shortfalls: tuple[MarginShortfallRecord, ...]
    metrics: BacktestMetricsSummary
    is_synthetic_data: bool
    seed: int


def _eod_timestamp(trade_date: date) -> datetime:
    return datetime(
        trade_date.year,
        trade_date.month,
        trade_date.day,
        _NSE_EOD_UTC_HOUR,
        _NSE_EOD_UTC_MINUTE,
        tzinfo=UTC,
    )


def _find_contract_row(day_chain: pl.DataFrame, contract_symbol: str) -> dict[str, Any] | None:
    rows = day_chain.filter(pl.col("contract_symbol") == contract_symbol)
    if rows.height == 0:
        return None
    return rows.row(0, named=True)


def _effective_margin_strategy_config(
    base_cfg: StrategyConfig,
    eff_cfg: BacktestRunConfig,
    trade_date: date,
    feat_row: dict[str, Any] | None,
) -> StrategyConfig:
    """Scale SPAN & minimum short-option margin percentages by realized/VIX vol when enabled."""
    if not eff_cfg.enable_vol_scaled_margin:
        return base_cfg
    ref_vol = max(float(eff_cfg.margin_vol_reference), 1e-4)
    day_vol = ref_vol
    if eff_cfg.margin_vol_by_date is not None and trade_date in eff_cfg.margin_vol_by_date:
        cand = float(eff_cfg.margin_vol_by_date[trade_date])
        if np.isfinite(cand) and cand > 0.0:
            day_vol = cand
    elif feat_row is not None:
        raw_iv = feat_row.get(eff_cfg.iv_feature_column)
        if raw_iv is not None and np.isfinite(float(raw_iv)) and float(raw_iv) > 0.0:
            day_vol = float(raw_iv)
    mult = float(np.clip(day_vol / ref_vol, 1.0, max(1.0, eff_cfg.margin_vol_max_multiplier)))
    if abs(mult - 1.0) <= 1e-9:
        return base_cfg
    cm = base_cfg.capital_margin
    scaled_cm = cm.model_copy(
        update={
            "span_margin_pct": min(0.95, cm.span_margin_pct * mult),
            "option_short_minimum_margin_pct": min(
                0.95, cm.option_short_minimum_margin_pct * mult
            ),
        }
    )
    return base_cfg.model_copy(update={"capital_margin": scaled_cm})


def _compute_margin_for_hypothetical_legs(
    *,
    legs: Sequence[OptionLegPosition],
    hedge_signed_units: int,
    underlying_spot: float,
    available_margin_inr: float,
    config: StrategyConfig,
    expiry_lookup: dict[date, int],
    as_of_date: date | None = None,
) -> MarginEvaluationResult:
    if legs:
        opt_units = np.array([float(leg.signed_units) for leg in legs], dtype=np.float64)
        opt_strikes = np.array([float(leg.strike_price) for leg in legs], dtype=np.float64)
        opt_is_call = np.array([leg.option_type == OptionType.CE for leg in legs], dtype=np.bool_)
        opt_exp_ids = np.array(
            [expiry_lookup.setdefault(leg.expiry_date, len(expiry_lookup)) for leg in legs],
            dtype=np.int64,
        )
        opt_is_exp_day = np.array(
            [as_of_date is not None and leg.expiry_date == as_of_date for leg in legs],
            dtype=np.bool_,
        )
    else:
        opt_units = np.empty(0, dtype=np.float64)
        opt_strikes = np.empty(0, dtype=np.float64)
        opt_is_call = np.empty(0, dtype=np.bool_)
        opt_exp_ids = np.empty(0, dtype=np.int64)
        opt_is_exp_day = np.empty(0, dtype=np.bool_)

    return evaluate_position_margin_pure(
        option_signed_units=opt_units,
        option_strikes=opt_strikes,
        option_is_call=opt_is_call,
        option_expiry_ids=opt_exp_ids,
        hedge_signed_units=hedge_signed_units,
        underlying_spot=underlying_spot,
        available_margin_inr=available_margin_inr,
        margin_config=config.capital_margin,
        option_is_expiry_day=opt_is_exp_day,
        as_of_date=as_of_date,
    )


def _margin_for_order_intent(
    *,
    intent: OrderIntent,
    current_option_legs: Sequence[OptionLegPosition],
    current_hedge: FuturesHedgeLegPosition | None,
    day_chain: pl.DataFrame,
    underlying_spot: float,
    available_margin_inr: float,
    config: StrategyConfig,
    expiry_lookup: dict[date, int],
) -> MarginEvaluationResult:
    """Compute post-trade projected SPAN + exposure margin for a proposed ``OrderIntent``."""
    projected_opt_map: dict[str, OptionLegPosition] = {
        leg.contract_symbol: leg for leg in current_option_legs
    }
    projected_hedge_units = current_hedge.signed_units if current_hedge is not None else 0

    for order_leg in intent.legs:
        signed_delta_lots = (
            order_leg.quantity_lots if order_leg.side == OrderSide.BUY else -order_leg.quantity_lots
        )
        signed_delta_units = signed_delta_lots * order_leg.lot_size
        if order_leg.instrument_type == InstrumentType.FUTIDX:
            projected_hedge_units += signed_delta_units
            continue

        existing = projected_opt_map.get(order_leg.contract_symbol)
        if existing is not None:
            new_lots = existing.signed_lots + signed_delta_lots
            if new_lots == 0:
                del projected_opt_map[order_leg.contract_symbol]
            else:
                projected_opt_map[order_leg.contract_symbol] = replace(
                    existing, signed_lots=new_lots
                )
        else:
            row = _find_contract_row(day_chain, order_leg.contract_symbol)
            exp_type_str = (
                str(row["expiry_type"]) if row is not None else ExpiryType.MONTHLY.value
            )
            strike_val = (
                float(order_leg.strike_price)
                if order_leg.strike_price is not None
                else underlying_spot
            )
            opt_type_val = (
                order_leg.option_type if order_leg.option_type is not None else OptionType.CE
            )
            projected_opt_map[order_leg.contract_symbol] = OptionLegPosition(
                leg_id=order_leg.leg_id,
                contract_symbol=order_leg.contract_symbol,
                expiry_date=order_leg.expiry_date,
                expiry_type=ExpiryType(exp_type_str),
                strike_price=strike_val,
                option_type=opt_type_val,
                signed_lots=signed_delta_lots,
                lot_size=order_leg.lot_size,
                entry_price=order_leg.reference_mid_price,
                entry_reference_price=order_leg.reference_mid_price,
                entry_date=intent.trade_date,
                last_mark_price=order_leg.reference_mid_price,
                last_implied_vol=0.0,
                last_delta=0.0,
                last_gamma=0.0,
                last_theta_per_day=0.0,
                last_vega=0.0,
                last_forward_price=underlying_spot,
            )

    return _compute_margin_for_hypothetical_legs(
        legs=tuple(projected_opt_map.values()),
        hedge_signed_units=projected_hedge_units,
        underlying_spot=underlying_spot,
        available_margin_inr=available_margin_inr,
        config=config,
        expiry_lookup=expiry_lookup,
        as_of_date=intent.trade_date,
    )


def _solve_single_leg_greeks(
    *,
    day_chain: pl.DataFrame,
    row: dict[str, Any],
    config: StrategyConfig,
    mark_px: float,
    pricing_kernel: PricingKernelPort,
) -> tuple[float, float, float, float, float, float]:
    """Return ``(iv, delta, gamma, theta_per_day, vega, forward_price)`` for an option row."""
    strike = float(row["strike_price"])
    expiry_d: date = row["expiry_date"]
    dte = int(row["dte"])
    is_call = str(row["option_type"]) == OptionType.CE.value
    t_years = float(max(dte, 0)) / float(config.pricing.calendar_days_per_year)

    fwd_raw = row.get("forward_price")
    fwd = (
        float(fwd_raw)
        if fwd_raw is not None and np.isfinite(float(fwd_raw))
        else resolve_forward_for_expiry_day(day_chain, expiry_date=expiry_d, config=config)
    )
    iv_raw = row.get("implied_vol")
    if iv_raw is not None and np.isfinite(float(iv_raw)) and float(iv_raw) > 0.0:
        iv_val = float(iv_raw)
    else:
        iv_arr = pricing_kernel.implied_volatility_from_config(
            market_price=np.array([mark_px], dtype=np.float64),
            forward=np.array([fwd], dtype=np.float64),
            strike=np.array([strike], dtype=np.float64),
            time_to_expiry_years=np.array([t_years], dtype=np.float64),
            is_call=np.array([is_call], dtype=np.bool_),
            pricing_config=config.pricing,
        )
        solved = float(iv_arr[0])
        iv_val = (
            solved
            if np.isfinite(solved) and solved > 0.0
            else config.pricing.iv_solver_initial_guess
        )

    greeks = pricing_kernel.greeks(
        forward=np.array([fwd], dtype=np.float64),
        strike=np.array([strike], dtype=np.float64),
        time_to_expiry_years=np.array([t_years], dtype=np.float64),
        risk_free_rate=np.array([config.pricing.risk_free_rate], dtype=np.float64),
        vol=np.array([iv_val], dtype=np.float64),
        is_call=np.array([is_call], dtype=np.bool_),
        calendar_days_per_year=config.pricing.calendar_days_per_year,
    )
    return (
        iv_val,
        float(np.nan_to_num(greeks.delta[0], nan=0.0)),
        float(np.nan_to_num(greeks.gamma[0], nan=0.0)),
        float(np.nan_to_num(greeks.theta_per_day[0], nan=0.0)),
        float(np.nan_to_num(greeks.vega[0], nan=0.0)),
        fwd,
    )


def _extract_feature_context(
    feat_row: dict[str, Any] | None,
    rv_fcst: float | None,
    iv_feature_column: str,
    iv_rank_column: str,
) -> tuple[float, float, float, float]:
    """Safely extract ``(iv_rank, iv, rv_forecast, iv_rv_spread)`` for signal logging."""
    iv_v = 0.20
    ivr_v = 0.0
    if feat_row is not None:
        raw_iv = feat_row.get(iv_feature_column)
        raw_ivr = feat_row.get(iv_rank_column)
        if raw_iv is not None and float(raw_iv) > 0.0:
            iv_v = float(raw_iv)
        if raw_ivr is not None:
            ivr_v = float(raw_ivr)
    rv_v = float(rv_fcst) if rv_fcst is not None and rv_fcst > 0.0 else iv_v
    return ivr_v, iv_v, rv_v, iv_v - rv_v


def _build_full_exit_pending_order(
    *,
    signal_id: str,
    intent_id: str,
    trade_date: date,
    day_chain: pl.DataFrame,
    open_position: MultiLegPosition | None,
    open_hedge: FuturesHedgeLegPosition | None,
    strategy_config: StrategyConfig,
    eff_cfg: BacktestRunConfig,
    equity_net_inr: float,
    action: SignalAction,
    trade_tag: str,
    reason: str,
    net_delta_lots: float,
    ivr_ctx: float,
    iv_ctx: float,
    rv_ctx: float,
    spread_ctx: float,
    is_synthetic_data: bool,
) -> _PendingOrder | None:
    """Build signal, intent, and pending T+1 exit order closing open options and futures."""
    exit_legs: list[OrderLegIntent] = []
    pos_id = open_position.position_id if open_position is not None else "ORPHAN"
    target_exp = (
        open_position.target_expiry
        if open_position is not None
        else (open_hedge.expiry_date if open_hedge is not None else trade_date)
    )
    atm_k = open_position.reference_strike if open_position is not None else None

    if open_position is not None:
        for leg in open_position.option_legs:
            exit_side = OrderSide.BUY if leg.signed_lots < 0 else OrderSide.SELL
            row_o = _find_contract_row(day_chain, leg.contract_symbol)
            ref_px = leg.last_mark_price
            spread_px = 0.0
            if row_o is not None:
                ref_px, spread_px = resolve_bar_reference_price(
                    row_o, side=exit_side, fill_price_mode=eff_cfg.fill_price_mode
                )
            exit_legs.append(
                OrderLegIntent(
                    leg_id=f"{leg.leg_id}_EXIT",
                    contract_symbol=leg.contract_symbol,
                    instrument_type=InstrumentType.OPTIDX,
                    expiry_date=leg.expiry_date,
                    strike_price=leg.strike_price,
                    option_type=leg.option_type,
                    side=exit_side,
                    quantity_lots=abs(leg.signed_lots),
                    lot_size=leg.lot_size,
                    quantity_units=abs(leg.signed_units),
                    order_type=OrderType.MARKET,
                    limit_price=None,
                    reference_mid_price=ref_px,
                    reference_spread=spread_px,
                )
            )

    if open_hedge is not None and open_hedge.signed_lots != 0:
        hedge_exit_side = OrderSide.SELL if open_hedge.signed_lots > 0 else OrderSide.BUY
        row_f = _find_contract_row(day_chain, open_hedge.contract_symbol)
        f_ref = open_hedge.last_mark_price
        f_spread = 0.0
        if row_f is not None:
            f_ref, f_spread = resolve_bar_reference_price(
                row_f, side=hedge_exit_side, fill_price_mode=eff_cfg.fill_price_mode
            )
        exit_legs.append(
            OrderLegIntent(
                leg_id=f"{open_hedge.leg_id}_EXIT",
                contract_symbol=open_hedge.contract_symbol,
                instrument_type=InstrumentType.FUTIDX,
                expiry_date=open_hedge.expiry_date,
                strike_price=None,
                option_type=None,
                side=hedge_exit_side,
                quantity_lots=abs(open_hedge.signed_lots),
                lot_size=open_hedge.lot_size,
                quantity_units=abs(open_hedge.signed_units),
                order_type=OrderType.MARKET,
                limit_price=None,
                reference_mid_price=f_ref,
                reference_spread=f_spread,
            )
        )

    if not exit_legs:
        return None

    sig = TradingSignal(
        signal_id=signal_id,
        trade_date=trade_date,
        generated_at=_eod_timestamp(trade_date),
        symbol=strategy_config.universe.symbol,
        action=action,
        target_expiry=target_exp,
        atm_strike=atm_k,
        iv_rank=ivr_ctx,
        atm_iv=iv_ctx,
        forecast_rv=rv_ctx,
        iv_rv_spread=spread_ctx,
        net_portfolio_delta_lots=net_delta_lots,
        confidence=1.0,
        reason=reason[:256],
        is_synthetic_data=is_synthetic_data,
    )
    intent = OrderIntent(
        intent_id=intent_id,
        signal_id=signal_id,
        trade_date=trade_date,
        symbol=strategy_config.universe.symbol,
        purpose=OrderPurpose.STRADDLE_EXIT,
        time_in_force=TimeInForce.DAY,
        legs=tuple(exit_legs),
        estimated_margin_inr=0.0,
        available_margin_inr=max(0.0, equity_net_inr),
        max_slippage_bps=eff_cfg.max_slippage_bps,
    )
    return _PendingOrder(
        signal=sig,
        intent=intent,
        signal_date=trade_date,
        trade_tag=trade_tag,
        position_id=pos_id,
    )


def _rejected_records_to_polars(records: Sequence[RejectedOrderRecord]) -> pl.DataFrame:
    schema = {
        "trade_date": pl.Date(),
        "intent_id": pl.String(),
        "signal_id": pl.String(),
        "purpose": pl.String(),
        "required_span_inr": pl.Float64(),
        "required_exposure_inr": pl.Float64(),
        "total_required_margin_inr": pl.Float64(),
        "available_margin_inr": pl.Float64(),
        "utilization_ratio": pl.Float64(),
        "rejection_reason": pl.String(),
    }
    if not records:
        return pl.DataFrame(schema=schema)
    rows = [
        {
            "trade_date": r.trade_date,
            "intent_id": r.intent_id,
            "signal_id": r.signal_id,
            "purpose": r.purpose,
            "required_span_inr": r.required_span_inr,
            "required_exposure_inr": r.required_exposure_inr,
            "total_required_margin_inr": r.total_required_margin_inr,
            "available_margin_inr": r.available_margin_inr,
            "utilization_ratio": r.utilization_ratio,
            "rejection_reason": r.rejection_reason,
        }
        for r in records
    ]
    return pl.DataFrame(rows, schema=schema)


def _fills_to_polars(fills: Sequence[FillExecutionRecord]) -> pl.DataFrame:
    schema = {
        "fill_id": pl.String(),
        "position_id": pl.String(),
        "intent_id": pl.String(),
        "signal_id": pl.String(),
        "leg_id": pl.String(),
        "signal_date": pl.Date(),
        "fill_date": pl.Date(),
        "quote_date": pl.Date(),
        "trade_tag": pl.String(),
        "contract_symbol": pl.String(),
        "instrument_type": pl.String(),
        "side": pl.String(),
        "execution_channel": pl.String(),
        "quantity_lots": pl.Int32(),
        "lot_size": pl.Int32(),
        "quantity_units": pl.Int64(),
        "reference_price": pl.Float64(),
        "effective_fill_price": pl.Float64(),
        "turnover_inr": pl.Float64(),
        "slippage_per_unit_inr": pl.Float64(),
        "slippage_inr": pl.Float64(),
        "brokerage_inr": pl.Float64(),
        "stt_inr": pl.Float64(),
        "exchange_txn_inr": pl.Float64(),
        "sebi_turnover_inr": pl.Float64(),
        "stamp_duty_inr": pl.Float64(),
        "gst_inr": pl.Float64(),
        "total_charges_inr": pl.Float64(),
        "total_cost_with_slippage_inr": pl.Float64(),
        "cost_schedule_version": pl.String(),
        "is_placeholder_schedule": pl.Boolean(),
    }
    if not fills:
        return pl.DataFrame(schema=schema)
    rows = [
        {
            "fill_id": f.fill_id,
            "position_id": f.position_id,
            "intent_id": f.intent_id,
            "signal_id": f.signal_id,
            "leg_id": f.leg_id,
            "signal_date": f.signal_date,
            "fill_date": f.fill_date,
            "quote_date": f.quote_date,
            "trade_tag": f.trade_tag,
            "contract_symbol": f.cost_breakdown.contract_symbol,
            "instrument_type": f.cost_breakdown.instrument_type.value,
            "side": f.cost_breakdown.side.value,
            "execution_channel": f.cost_breakdown.execution_channel.value,
            "quantity_lots": f.cost_breakdown.quantity_lots,
            "lot_size": f.cost_breakdown.lot_size,
            "quantity_units": f.cost_breakdown.quantity_units,
            "reference_price": f.cost_breakdown.reference_price,
            "effective_fill_price": f.cost_breakdown.effective_fill_price,
            "turnover_inr": f.cost_breakdown.turnover_inr,
            "slippage_per_unit_inr": f.cost_breakdown.slippage_per_unit_inr,
            "slippage_inr": f.cost_breakdown.slippage_inr,
            "brokerage_inr": f.cost_breakdown.brokerage_inr,
            "stt_inr": f.cost_breakdown.stt_inr,
            "exchange_txn_inr": f.cost_breakdown.exchange_txn_inr,
            "sebi_turnover_inr": f.cost_breakdown.sebi_turnover_inr,
            "stamp_duty_inr": f.cost_breakdown.stamp_duty_inr,
            "gst_inr": f.cost_breakdown.gst_inr,
            "total_charges_inr": f.cost_breakdown.total_charges_inr,
            "total_cost_with_slippage_inr": f.cost_breakdown.total_cost_with_slippage_inr,
            "cost_schedule_version": f.cost_breakdown.cost_schedule_version,
            "is_placeholder_schedule": f.cost_breakdown.is_placeholder_schedule,
        }
        for f in fills
    ]
    return pl.DataFrame(rows, schema=schema)


def _trades_to_polars(trades: Sequence[ClosedTradeSummary]) -> pl.DataFrame:
    schema = {
        "position_id": pl.String(),
        "structure_type": pl.String(),
        "entry_signal_date": pl.Date(),
        "entry_date": pl.Date(),
        "exit_date": pl.Date(),
        "exit_reason": pl.String(),
        "target_expiry": pl.Date(),
        "atm_strike": pl.Float64(),
        "lots": pl.Int32(),
        "lot_size": pl.Int32(),
        "initial_credit_ref_inr": pl.Float64(),
        "initial_credit_exec_inr": pl.Float64(),
        "gross_option_pnl_inr": pl.Float64(),
        "gross_hedge_pnl_inr": pl.Float64(),
        "explicit_charges_inr": pl.Float64(),
        "slippage_inr": pl.Float64(),
        "total_costs_inr": pl.Float64(),
        "net_pnl_inr": pl.Float64(),
        "holding_trading_days": pl.Int32(),
        "hedge_rebalance_count": pl.Int32(),
        "is_closed": pl.Boolean(),
    }
    if not trades:
        return pl.DataFrame(schema=schema)
    rows = [
        {
            "position_id": t.position_id,
            "structure_type": t.structure_type,
            "entry_signal_date": t.entry_signal_date,
            "entry_date": t.entry_date,
            "exit_date": t.exit_date,
            "exit_reason": t.exit_reason,
            "target_expiry": t.target_expiry,
            "atm_strike": t.atm_strike,
            "lots": t.lots,
            "lot_size": t.lot_size,
            "initial_credit_ref_inr": t.initial_credit_ref_inr,
            "initial_credit_exec_inr": t.initial_credit_exec_inr,
            "gross_option_pnl_inr": t.gross_option_pnl_inr,
            "gross_hedge_pnl_inr": t.gross_hedge_pnl_inr,
            "explicit_charges_inr": t.explicit_charges_inr,
            "slippage_inr": t.slippage_inr,
            "total_costs_inr": t.total_costs_inr,
            "net_pnl_inr": t.net_pnl_inr,
            "holding_trading_days": t.holding_trading_days,
            "hedge_rebalance_count": t.hedge_rebalance_count,
            "is_closed": t.is_closed,
        }
        for t in trades
    ]
    return pl.DataFrame(rows, schema=schema)


def run_eod_backtest(
    *,
    chain_df: pl.DataFrame,
    daily_features_df: pl.DataFrame,
    oos_forecasts_df: pl.DataFrame,
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
    pricing_kernel: PricingKernelPort,
    run_config: BacktestRunConfig | None = None,
    quality_report_df: pl.DataFrame | None = None,
    fill_provider: FillProvider | None = None,
    is_synthetic_data: bool = False,
) -> BacktestResult:
    """Execute the deterministic daily event-driven short straddle + delta-hedge backtest.

    On each trading day ``t``:
      1. Settle any pending ``t - 1`` orders strictly at ``t`` prices (+ slippage).
      2. Cash-settle any option/futures contracts reaching expiry on ``t``.
      3. Mark remaining open positions & Black-76 Greeks using day-``t`` data only,
         updating daily attribution and portfolio equity.
      4. Evaluate margin shortfall rule, then exit rules (stop-loss, profit-target,
         exit DTE) if a position is open.
      5. Check delta-hedge band & futures roll needs if position remains open.
      6. Evaluate new straddle entry when flat, logging skip or rejection reasons.
      7. Record immutable daily state snapshot.
    """
    eff_cfg = run_config if run_config is not None else BacktestRunConfig()
    eff_seed = (
        eff_cfg.override_seed
        if eff_cfg.override_seed is not None
        else strategy_config.synthetic.seed
    )
    # Seeded deterministic PRNG reserved for config-controlled tie-breaks / reproducibility
    _ = np.random.default_rng(eff_seed)

    if is_synthetic_data:
        logger.warning(SYNTHETIC_DATA_WARNING_MESSAGE)
        warnings.warn(SYNTHETIC_DATA_WARNING_MESSAGE, SyntheticDataWarning, stacklevel=2)

    if chain_df.height == 0:
        raise ValueError("Cannot run backtest on an empty chain_df.")

    provider: FillProvider = (
        fill_provider if fill_provider is not None else DefaultEodFillProvider()
    )

    # Pre-index strictly by single trade_date so day t cannot accidentally read day > t
    chain_by_date: dict[date, pl.DataFrame] = {}
    for (t_d,), grp in chain_df.sort(["trade_date", "contract_symbol"]).group_by(
        ["trade_date"], maintain_order=True
    ):
        assert isinstance(t_d, date)
        chain_by_date[t_d] = grp

    features_by_date: dict[date, dict[str, Any]] = {
        row["trade_date"]: row
        for row in daily_features_df.iter_rows(named=True)
    }
    quality_by_date: dict[date, dict[str, Any]] = (
        {row["trade_date"]: row for row in quality_report_df.iter_rows(named=True)}
        if quality_report_df is not None
        else {}
    )
    forecasts_by_date: dict[date, float] = {
        row["date"]: float(row["rv_forecast"])
        for row in oos_forecasts_df.iter_rows(named=True)
        if row["rv_forecast"] is not None
    }

    ordered_dates = sorted(chain_by_date.keys())
    starting_cap = float(strategy_config.capital_margin.starting_capital_inr)
    cash_inr = starting_cap
    prev_equity_inr = starting_cap
    cum_gross_pnl_inr = 0.0

    open_position: MultiLegPosition | None = None
    open_hedge: FuturesHedgeLegPosition | None = None
    pending_orders: list[_PendingOrder] = []
    active_trade: _MutableTradeAccumulator | None = None

    signals_log: list[TradingSignal] = []
    intents_log: list[OrderIntent] = []
    fills_log: list[FillExecutionRecord] = []
    rejected_log: list[RejectedOrderRecord] = []
    shortfalls_log: list[MarginShortfallRecord] = []
    closed_trades: list[ClosedTradeSummary] = []
    equity_rows: list[dict[str, object]] = []

    seq_counters: dict[str, int] = {"signal": 0, "intent": 0, "pos": 0, "fill": 0}
    expiry_id_map: dict[date, int] = {}

    def _next_id(prefix: str, key: str) -> str:
        seq_counters[key] += 1
        return f"{prefix}_{seq_counters[key]:06d}"

    def _close_active_trade(exit_date: date, exit_reason: str) -> None:
        nonlocal active_trade
        if active_trade is None:
            return
        total_costs = active_trade.explicit_charges_inr + active_trade.slippage_inr
        net_pnl = (
            active_trade.gross_option_pnl_inr
            + active_trade.gross_hedge_pnl_inr
            - total_costs
        )
        closed_trades.append(
            ClosedTradeSummary(
                position_id=active_trade.position_id,
                structure_type=active_trade.structure_type,
                entry_signal_date=active_trade.entry_signal_date,
                entry_date=active_trade.entry_date,
                exit_date=exit_date,
                exit_reason=exit_reason,
                target_expiry=active_trade.target_expiry,
                atm_strike=active_trade.atm_strike,
                lots=active_trade.lots,
                lot_size=active_trade.lot_size,
                initial_credit_ref_inr=active_trade.initial_credit_ref_inr,
                initial_credit_exec_inr=active_trade.initial_credit_exec_inr,
                gross_option_pnl_inr=active_trade.gross_option_pnl_inr,
                gross_hedge_pnl_inr=active_trade.gross_hedge_pnl_inr,
                explicit_charges_inr=active_trade.explicit_charges_inr,
                slippage_inr=active_trade.slippage_inr,
                total_costs_inr=total_costs,
                net_pnl_inr=net_pnl,
                holding_trading_days=active_trade.holding_trading_days,
                hedge_rebalance_count=active_trade.hedge_rebalance_count,
                is_closed=True,
            )
        )
        active_trade = None

    prev_trade_date: date | None = None

    for trade_date in ordered_dates:
        day_chain = chain_by_date[trade_date]
        spot_today = float(day_chain["underlying_spot"][0])
        tick_size = float(strategy_config.universe.tick_size)
        cost_schedule = resolve_cost_schedule(cost_config, trade_date)

        # Overnight snapshot BEFORE today's fills & settlement mutate holdings
        prev_opt_legs = open_position.option_legs if open_position is not None else ()
        prev_opt_map: dict[str, OptionLegPosition] = {
            leg.contract_symbol: leg for leg in prev_opt_legs
        }
        prev_hedge_units: dict[str, tuple[int, float]] = (
            {
                open_hedge.contract_symbol: (
                    open_hedge.signed_units,
                    open_hedge.last_mark_price,
                )
            }
            if open_hedge is not None and open_hedge.signed_lots != 0
            else {}
        )

        # Per-contract intraday trade accumulators on day trade_date for exact PnL identity
        opt_delta_units_by_sym: dict[str, int] = {}
        opt_ref_cash_by_sym: dict[str, float] = {}
        opt_marks_at_settlement: dict[str, float] = {}

        fut_delta_units_by_sym: dict[str, int] = {}
        fut_ref_cash_by_sym: dict[str, float] = {}
        fut_marks_at_settlement: dict[str, float] = {}
        fut_expiry_by_sym: dict[str, date] = {}
        if open_hedge is not None:
            fut_expiry_by_sym[open_hedge.contract_symbol] = open_hedge.expiry_date

        day_charges_inr = 0.0
        day_slippage_inr = 0.0
        day_signal_action = SignalAction.HOLD.value
        day_skip_reason = ""
        day_exit_reason = ""
        pending_exit_queued_today = False
        closed_by_exit_or_expiry_today = False
        day_margin_cfg = _effective_margin_strategy_config(
            strategy_config,
            eff_cfg,
            trade_date,
            features_by_date.get(trade_date),
        )

        # ------------------------------------------------------------------
        # Step 1: Execute T+1 pending orders queued on trade_date - 1
        # ------------------------------------------------------------------
        todays_pending = pending_orders
        pending_orders = []
        for pending in todays_pending:
            intent = pending.intent
            sig = pending.signal

            # Pre-execution margin check on risk-increasing orders using day-t equity/prices
            if intent.purpose in (OrderPurpose.STRADDLE_ENTRY, OrderPurpose.DELTA_HEDGE):
                re_margin = _margin_for_order_intent(
                    intent=intent.model_copy(
                        update={"available_margin_inr": max(0.0, prev_equity_inr)}
                    ),
                    current_option_legs=(
                        open_position.option_legs if open_position is not None else ()
                    ),
                    current_hedge=open_hedge,
                    day_chain=day_chain,
                    underlying_spot=spot_today,
                    available_margin_inr=max(0.0, prev_equity_inr),
                    config=day_margin_cfg,
                    expiry_lookup=expiry_id_map,
                )
                if not re_margin.approved:
                    msg = (
                        f"Execution-day margin check rejected {intent.purpose.value}: "
                        f"{re_margin.rejection_reason}"
                    )
                    logger.warning(
                        "Rejected order intent %s on %s: %s",
                        intent.intent_id,
                        trade_date,
                        msg,
                    )
                    rejected_log.append(
                        RejectedOrderRecord(
                            trade_date=trade_date,
                            intent_id=intent.intent_id,
                            signal_id=sig.signal_id,
                            purpose=intent.purpose.value,
                            required_span_inr=re_margin.required_span_inr,
                            required_exposure_inr=re_margin.required_exposure_inr,
                            total_required_margin_inr=re_margin.total_required_margin_inr,
                            available_margin_inr=max(0.0, prev_equity_inr),
                            utilization_ratio=re_margin.utilization_ratio,
                            rejection_reason=msg,
                        )
                    )
                    continue

            # Fetch and causally validate quotes for every leg before filling
            leg_quotes: list[tuple[OrderLegIntent, FillQuote]] = []
            missing_quote_reason: str | None = None
            for leg in intent.legs:
                if leg.expiry_date < trade_date:
                    missing_quote_reason = (
                        f"Contract {leg.contract_symbol} expired ({leg.expiry_date}) "
                        f"before fill date {trade_date}."
                    )
                    break
                quote = provider.get_fill_quote(
                    leg=leg,
                    signal_date=pending.signal_date,
                    execution_date=trade_date,
                    day_chain=day_chain,
                    fill_price_mode=eff_cfg.fill_price_mode,
                    tick_size=tick_size,
                )
                if quote is None:
                    if (
                        intent.purpose == OrderPurpose.STRADDLE_EXIT
                        and type(provider) is DefaultEodFillProvider
                        and eff_cfg.allow_unquoted_exit_model_fallback
                        and leg.instrument_type == InstrumentType.OPTIDX
                    ):
                        t_rem = float(max(0, (leg.expiry_date - trade_date).days)) / float(
                            strategy_config.pricing.calendar_days_per_year
                        )
                        fwd_price_field = (
                            eff_cfg.fill_price_mode.value
                            if eff_cfg.fill_price_mode
                            in (FillPriceMode.SETTLE, FillPriceMode.CLOSE)
                            else "settle_price"
                        )
                        fwd_exit = resolve_forward_for_expiry_day(
                            day_chain,
                            expiry_date=leg.expiry_date,
                            config=strategy_config,
                            price_field=fwd_price_field,
                        )
                        iv_ref = strategy_config.pricing.iv_solver_initial_guess
                        if open_position is not None:
                            for open_leg in open_position.option_legs:
                                if (
                                    open_leg.contract_symbol == leg.contract_symbol
                                    and open_leg.last_implied_vol > 0.0
                                ):
                                    iv_ref = open_leg.last_implied_vol
                                    break
                        k_exit = float(leg.strike_price or spot_today)
                        is_call_exit = leg.option_type == OptionType.CE
                        theo_px = float(
                            pricing_kernel.price(
                                forward=np.array([fwd_exit], dtype=np.float64),
                                strike=np.array([k_exit], dtype=np.float64),
                                time_to_expiry_years=np.array([t_rem], dtype=np.float64),
                                risk_free_rate=np.array(
                                    [strategy_config.pricing.risk_free_rate], dtype=np.float64
                                ),
                                vol=np.array([iv_ref], dtype=np.float64),
                                is_call=np.array([is_call_exit], dtype=np.bool_),
                            )[0]
                        )
                        if not np.isfinite(theo_px):
                            theo_px = leg.reference_mid_price
                        fallback_spr = max(tick_size, 0.01 * theo_px)
                        logger.warning(
                            "Contract %s absent from chain on exit date %s; "
                            "settling closing leg via causal t+1 Black-76 quote %.2f.",
                            leg.contract_symbol,
                            trade_date.isoformat(),
                            theo_px,
                        )
                        quote = FillQuote(
                            contract_symbol=leg.contract_symbol,
                            quote_date=trade_date,
                            reference_price=theo_px,
                            bid_ask_spread=fallback_spr,
                            tick_size=tick_size,
                            lot_size=leg.lot_size,
                        )
                    else:
                        missing_quote_reason = (
                            f"Contract {leg.contract_symbol} missing from chain on "
                            f"execution date {trade_date}."
                        )
                        break

                expected_bar_px: float | None = None
                if eff_cfg.verify_fill_causality:
                    obs_row = _find_contract_row(day_chain, leg.contract_symbol)
                    if obs_row is not None:
                        expected_bar_px, _ = resolve_bar_reference_price(
                            obs_row, side=leg.side, fill_price_mode=eff_cfg.fill_price_mode
                        )
                validate_fill_causality_pure(
                    signal_date=pending.signal_date,
                    execution_date=trade_date,
                    quote_date=quote.quote_date,
                    expected_bar_ref_price=expected_bar_px,
                    actual_quote_ref_price=quote.reference_price,
                )
                leg_quotes.append((leg, quote))

            if missing_quote_reason is not None:
                logger.warning(
                    "Rejected pending order %s on %s: %s",
                    intent.intent_id,
                    trade_date.isoformat(),
                    missing_quote_reason,
                )
                rejected_log.append(
                    RejectedOrderRecord(
                        trade_date=trade_date,
                        intent_id=intent.intent_id,
                        signal_id=sig.signal_id,
                        purpose=intent.purpose.value,
                        required_span_inr=0.0,
                        required_exposure_inr=0.0,
                        total_required_margin_inr=0.0,
                        available_margin_inr=max(0.0, prev_equity_inr),
                        utilization_ratio=0.0,
                        rejection_reason=missing_quote_reason,
                    )
                )
                continue

            # Execute legs deterministically
            if intent.purpose == OrderPurpose.STRADDLE_ENTRY:
                pos_id = _next_id("POS", "pos")
                opt_leg_payloads: list[
                    tuple[OrderLegIntent, FillQuote, FillCostBreakdown, dict[str, Any]]
                ] = []
                total_entry_charges = 0.0
                total_entry_slip = 0.0
                for leg, quote in leg_quotes:
                    bd = compute_fill_cost_pure(
                        contract_symbol=leg.contract_symbol,
                        instrument_type=leg.instrument_type,
                        side=leg.side,
                        trade_date=trade_date,
                        quantity_lots=leg.quantity_lots,
                        lot_size=leg.lot_size,
                        reference_price=quote.reference_price,
                        bid_ask_spread=quote.bid_ask_spread,
                        tick_size=quote.tick_size,
                        schedule=cost_schedule,
                        execution_channel=ExecutionChannel.MARKET_ORDER,
                        apply_costs=eff_cfg.apply_costs,
                        apply_slippage=eff_cfg.apply_slippage,
                    )
                    obs_row = _find_contract_row(day_chain, leg.contract_symbol)
                    assert obs_row is not None
                    opt_leg_payloads.append((leg, quote, bd, obs_row))

                    signed_d_lots = (
                        leg.quantity_lots if leg.side == OrderSide.BUY else -leg.quantity_lots
                    )
                    signed_d_units = signed_d_lots * leg.lot_size
                    cash_inr += (
                        -float(signed_d_units) * bd.effective_fill_price - bd.total_charges_inr
                    )
                    day_charges_inr += bd.total_charges_inr
                    day_slippage_inr += bd.slippage_inr
                    total_entry_charges += bd.total_charges_inr
                    total_entry_slip += bd.slippage_inr

                    opt_delta_units_by_sym[leg.contract_symbol] = (
                        opt_delta_units_by_sym.get(leg.contract_symbol, 0) + signed_d_units
                    )
                    opt_ref_cash_by_sym[leg.contract_symbol] = (
                        opt_ref_cash_by_sym.get(leg.contract_symbol, 0.0)
                        - float(signed_d_units) * bd.reference_price
                    )

                    fills_log.append(
                        FillExecutionRecord(
                            fill_id=_next_id("FILL", "fill"),
                            position_id=pos_id,
                            intent_id=intent.intent_id,
                            signal_id=sig.signal_id,
                            leg_id=leg.leg_id,
                            signal_date=pending.signal_date,
                            fill_date=trade_date,
                            quote_date=quote.quote_date,
                            trade_tag=pending.trade_tag,
                            cost_breakdown=bd,
                        )
                    )

                ce_tup = next(x for x in opt_leg_payloads if x[0].option_type == OptionType.CE)
                pe_tup = next(x for x in opt_leg_payloads if x[0].option_type == OptionType.PE)
                exp_type = ExpiryType(str(ce_tup[3]["expiry_type"]))
                built_legs = build_short_straddle_legs(
                    position_id=pos_id,
                    ce_contract_symbol=ce_tup[0].contract_symbol,
                    pe_contract_symbol=pe_tup[0].contract_symbol,
                    expiry_date=ce_tup[0].expiry_date,
                    expiry_type=exp_type,
                    atm_strike=float(ce_tup[0].strike_price or sig.atm_strike or spot_today),
                    lots=ce_tup[0].quantity_lots,
                    lot_size=ce_tup[0].lot_size,
                    ce_entry_fill_price=ce_tup[2].effective_fill_price,
                    ce_entry_ref_price=ce_tup[2].reference_price,
                    pe_entry_fill_price=pe_tup[2].effective_fill_price,
                    pe_entry_ref_price=pe_tup[2].reference_price,
                    entry_date=trade_date,
                )
                mtm_mode_entry = (
                    eff_cfg.fill_price_mode.value
                    if eff_cfg.fill_price_mode
                    in (FillPriceMode.SETTLE, FillPriceMode.CLOSE, FillPriceMode.MID)
                    else "settle_price"
                )
                built_legs = mark_option_legs_with_market_data(
                    built_legs,
                    day_chain=day_chain,
                    config=strategy_config,
                    pricing_kernel=pricing_kernel,
                    mtm_price_field=mtm_mode_entry,
                )
                credit_ref = float(
                    sum(-lg.signed_units * lg.entry_reference_price for lg in built_legs)
                )
                credit_exec = float(
                    sum(-lg.signed_units * lg.entry_price for lg in built_legs)
                )
                open_position = MultiLegPosition(
                    position_id=pos_id,
                    structure_type=PositionStructureType.SHORT_STRADDLE,
                    symbol=intent.symbol,
                    entry_signal_id=sig.signal_id,
                    entry_date=trade_date,
                    target_expiry=ce_tup[0].expiry_date,
                    reference_strike=float(ce_tup[0].strike_price or 0.0),
                    option_legs=built_legs,
                    initial_credit_ref_inr=credit_ref,
                    initial_credit_exec_inr=credit_exec,
                    entry_costs_inr=total_entry_charges,
                    entry_slippage_inr=total_entry_slip,
                )
                active_trade = _MutableTradeAccumulator(
                    position_id=pos_id,
                    structure_type=PositionStructureType.SHORT_STRADDLE.value,
                    entry_signal_date=pending.signal_date,
                    entry_date=trade_date,
                    target_expiry=ce_tup[0].expiry_date,
                    atm_strike=open_position.reference_strike,
                    lots=open_position.total_lots_per_leg,
                    lot_size=open_position.lot_size,
                    initial_credit_ref_inr=credit_ref,
                    initial_credit_exec_inr=credit_exec,
                    explicit_charges_inr=total_entry_charges,
                    slippage_inr=total_entry_slip,
                )

            elif intent.purpose == OrderPurpose.STRADDLE_EXIT:
                pos_id = (
                    open_position.position_id
                    if open_position is not None
                    else (pending.position_id or "UNKNOWN")
                )
                for leg, quote in leg_quotes:
                    bd = compute_fill_cost_pure(
                        contract_symbol=leg.contract_symbol,
                        instrument_type=leg.instrument_type,
                        side=leg.side,
                        trade_date=trade_date,
                        quantity_lots=leg.quantity_lots,
                        lot_size=leg.lot_size,
                        reference_price=quote.reference_price,
                        bid_ask_spread=quote.bid_ask_spread,
                        tick_size=quote.tick_size,
                        schedule=cost_schedule,
                        execution_channel=ExecutionChannel.MARKET_ORDER,
                        apply_costs=eff_cfg.apply_costs,
                        apply_slippage=eff_cfg.apply_slippage,
                    )
                    signed_d_lots = (
                        leg.quantity_lots if leg.side == OrderSide.BUY else -leg.quantity_lots
                    )
                    signed_d_units = signed_d_lots * leg.lot_size
                    day_charges_inr += bd.total_charges_inr
                    day_slippage_inr += bd.slippage_inr
                    if active_trade is not None:
                        active_trade.explicit_charges_inr += bd.total_charges_inr
                        active_trade.slippage_inr += bd.slippage_inr

                    if leg.instrument_type == InstrumentType.OPTIDX:
                        cash_inr += (
                            -float(signed_d_units) * bd.effective_fill_price - bd.total_charges_inr
                        )
                        opt_delta_units_by_sym[leg.contract_symbol] = (
                            opt_delta_units_by_sym.get(leg.contract_symbol, 0) + signed_d_units
                        )
                        opt_ref_cash_by_sym[leg.contract_symbol] = (
                            opt_ref_cash_by_sym.get(leg.contract_symbol, 0.0)
                            - float(signed_d_units) * bd.reference_price
                        )
                        opt_marks_at_settlement.setdefault(
                            leg.contract_symbol, bd.reference_price
                        )
                    else:
                        cash_inr += (
                            -float(signed_d_units) * bd.effective_fill_price - bd.total_charges_inr
                        )
                        fut_delta_units_by_sym[leg.contract_symbol] = (
                            fut_delta_units_by_sym.get(leg.contract_symbol, 0) + signed_d_units
                        )
                        fut_ref_cash_by_sym[leg.contract_symbol] = (
                            fut_ref_cash_by_sym.get(leg.contract_symbol, 0.0)
                            - float(signed_d_units) * bd.reference_price
                        )
                        fut_expiry_by_sym[leg.contract_symbol] = leg.expiry_date
                        fut_marks_at_settlement.setdefault(
                            leg.contract_symbol, bd.reference_price
                        )

                    fills_log.append(
                        FillExecutionRecord(
                            fill_id=_next_id("FILL", "fill"),
                            position_id=pos_id,
                            intent_id=intent.intent_id,
                            signal_id=sig.signal_id,
                            leg_id=leg.leg_id,
                            signal_date=pending.signal_date,
                            fill_date=trade_date,
                            quote_date=quote.quote_date,
                            trade_tag=pending.trade_tag,
                            cost_breakdown=bd,
                        )
                    )

                open_position = None
                open_hedge = None
                day_exit_reason = pending.trade_tag
                closed_by_exit_or_expiry_today = True

            elif intent.purpose == OrderPurpose.DELTA_HEDGE:
                pos_id = (
                    open_position.position_id
                    if open_position is not None
                    else (pending.position_id or "UNKNOWN")
                )
                for leg, quote in leg_quotes:
                    bd = compute_fill_cost_pure(
                        contract_symbol=leg.contract_symbol,
                        instrument_type=leg.instrument_type,
                        side=leg.side,
                        trade_date=trade_date,
                        quantity_lots=leg.quantity_lots,
                        lot_size=leg.lot_size,
                        reference_price=quote.reference_price,
                        bid_ask_spread=quote.bid_ask_spread,
                        tick_size=quote.tick_size,
                        schedule=cost_schedule,
                        execution_channel=ExecutionChannel.MARKET_ORDER,
                        apply_costs=eff_cfg.apply_costs,
                        apply_slippage=eff_cfg.apply_slippage,
                    )
                    signed_d_lots = (
                        leg.quantity_lots if leg.side == OrderSide.BUY else -leg.quantity_lots
                    )
                    signed_d_units = signed_d_lots * leg.lot_size
                    cash_inr += (
                        -float(signed_d_units) * bd.effective_fill_price - bd.total_charges_inr
                    )
                    day_charges_inr += bd.total_charges_inr
                    day_slippage_inr += bd.slippage_inr
                    if active_trade is not None:
                        active_trade.explicit_charges_inr += bd.total_charges_inr
                        active_trade.slippage_inr += bd.slippage_inr

                    fut_delta_units_by_sym[leg.contract_symbol] = (
                        fut_delta_units_by_sym.get(leg.contract_symbol, 0) + signed_d_units
                    )
                    fut_ref_cash_by_sym[leg.contract_symbol] = (
                        fut_ref_cash_by_sym.get(leg.contract_symbol, 0.0)
                        - float(signed_d_units) * bd.reference_price
                    )
                    fut_expiry_by_sym[leg.contract_symbol] = leg.expiry_date

                    if open_hedge is None or open_hedge.contract_symbol != leg.contract_symbol:
                        new_lots = signed_d_lots
                        if new_lots == 0:
                            open_hedge = None
                        else:
                            open_hedge = FuturesHedgeLegPosition(
                                leg_id=leg.leg_id,
                                contract_symbol=leg.contract_symbol,
                                expiry_date=leg.expiry_date,
                                signed_lots=new_lots,
                                lot_size=leg.lot_size,
                                avg_entry_price=bd.effective_fill_price,
                                avg_entry_reference_price=bd.reference_price,
                                last_mark_price=bd.reference_price,
                            )
                    else:
                        new_lots = open_hedge.signed_lots + signed_d_lots
                        if new_lots == 0:
                            fut_marks_at_settlement.setdefault(
                                leg.contract_symbol, bd.reference_price
                            )
                            open_hedge = None
                        else:
                            open_hedge = replace(open_hedge, signed_lots=new_lots)

                    fills_log.append(
                        FillExecutionRecord(
                            fill_id=_next_id("FILL", "fill"),
                            position_id=pos_id,
                            intent_id=intent.intent_id,
                            signal_id=sig.signal_id,
                            leg_id=leg.leg_id,
                            signal_date=pending.signal_date,
                            fill_date=trade_date,
                            quote_date=quote.quote_date,
                            trade_tag=pending.trade_tag,
                            cost_breakdown=bd,
                        )
                    )

                if open_position is not None and pending.trade_tag == "DELTA_HEDGE":
                    open_position = open_position.with_incremented_hedge_count()
                    if active_trade is not None:
                        active_trade.hedge_rebalance_count += 1

                if open_position is None and open_hedge is None and active_trade is not None:
                    day_exit_reason = pending.trade_tag
                    closed_by_exit_or_expiry_today = True

        # ------------------------------------------------------------------
        # Step 2: Cash settlement at expiry (options & expiring futures)
        # ------------------------------------------------------------------
        settled_option_legs_today: dict[str, tuple[OptionLegPosition, float, float]] = {}
        if open_position is not None:
            exp_lines, remaining_legs = build_expiring_option_settlements(
                open_position.option_legs,
                current_date=trade_date,
                day_chain=day_chain,
                holidays=eff_cfg.holidays,
            )
            if exp_lines:
                exp_sig_id = _next_id("SIG", "signal")
                exp_int_id = _next_id("INT", "intent")
                for line in exp_lines:
                    close_side = OrderSide.BUY if line.signed_lots < 0 else OrderSide.SELL
                    delta_units = -line.signed_units
                    is_long_exercise = line.signed_lots > 0 and line.settlement_price > 0.0
                    bd = compute_fill_cost_pure(
                        contract_symbol=line.contract_symbol,
                        instrument_type=InstrumentType.OPTIDX,
                        side=close_side,
                        trade_date=trade_date,
                        quantity_lots=abs(line.signed_lots),
                        lot_size=line.lot_size,
                        reference_price=line.settlement_price,
                        bid_ask_spread=0.0,
                        tick_size=tick_size,
                        schedule=cost_schedule,
                        execution_channel=ExecutionChannel.EXPIRY_SETTLEMENT,
                        is_long_option_exercise=is_long_exercise,
                        apply_costs=eff_cfg.apply_costs,
                        apply_slippage=False,
                    )
                    cash_inr += (
                        -float(delta_units) * bd.effective_fill_price - bd.total_charges_inr
                    )
                    day_charges_inr += bd.total_charges_inr
                    day_slippage_inr += bd.slippage_inr
                    if active_trade is not None:
                        active_trade.explicit_charges_inr += bd.total_charges_inr
                        active_trade.slippage_inr += bd.slippage_inr

                    opt_delta_units_by_sym[line.contract_symbol] = (
                        opt_delta_units_by_sym.get(line.contract_symbol, 0) + delta_units
                    )
                    opt_ref_cash_by_sym[line.contract_symbol] = (
                        opt_ref_cash_by_sym.get(line.contract_symbol, 0.0)
                        - float(delta_units) * bd.reference_price
                    )
                    opt_marks_at_settlement[line.contract_symbol] = line.settlement_price

                    matching_prev = prev_opt_map.get(line.contract_symbol)
                    if matching_prev is not None:
                        settled_option_legs_today[line.contract_symbol] = (
                            matching_prev,
                            line.settlement_price,
                            float(day_chain["underlying_spot"][0]),
                        )

                    fills_log.append(
                        FillExecutionRecord(
                            fill_id=_next_id("FILL", "fill"),
                            position_id=open_position.position_id,
                            intent_id=exp_int_id,
                            signal_id=exp_sig_id,
                            leg_id=f"{open_position.position_id}_EXP_{line.contract_symbol}",
                            signal_date=trade_date,
                            fill_date=trade_date,
                            quote_date=trade_date,
                            trade_tag="EXPIRY_SETTLEMENT",
                            cost_breakdown=bd,
                        )
                    )

                if not remaining_legs:
                    open_position = None
                    day_exit_reason = "EXPIRY_SETTLEMENT"
                    closed_by_exit_or_expiry_today = True
                else:
                    open_position = open_position.with_option_legs(remaining_legs)

        # Check expiring futures hedge on trade_date (cash settle at final settle_price)
        if open_hedge is not None and open_hedge.expiry_date <= trade_date:
            fut_settle_px = resolve_futures_final_settlement_price(
                day_chain, contract_symbol=open_hedge.contract_symbol
            )
            close_fut_side = OrderSide.BUY if open_hedge.signed_lots < 0 else OrderSide.SELL
            delta_fut_units = -open_hedge.signed_units
            exp_fut_sig_id = _next_id("SIG", "signal")
            exp_fut_int_id = _next_id("INT", "intent")
            bd_fut = compute_fill_cost_pure(
                contract_symbol=open_hedge.contract_symbol,
                instrument_type=InstrumentType.FUTIDX,
                side=close_fut_side,
                trade_date=trade_date,
                quantity_lots=abs(open_hedge.signed_lots),
                lot_size=open_hedge.lot_size,
                reference_price=fut_settle_px,
                bid_ask_spread=0.0,
                tick_size=tick_size,
                schedule=cost_schedule,
                execution_channel=ExecutionChannel.EXPIRY_SETTLEMENT,
                apply_costs=eff_cfg.apply_costs,
                apply_slippage=False,
            )
            cash_inr += (
                -float(delta_fut_units) * bd_fut.effective_fill_price - bd_fut.total_charges_inr
            )
            day_charges_inr += bd_fut.total_charges_inr
            day_slippage_inr += bd_fut.slippage_inr
            if active_trade is not None:
                active_trade.explicit_charges_inr += bd_fut.total_charges_inr
                active_trade.slippage_inr += bd_fut.slippage_inr

            fut_delta_units_by_sym[open_hedge.contract_symbol] = (
                fut_delta_units_by_sym.get(open_hedge.contract_symbol, 0) + delta_fut_units
            )
            fut_ref_cash_by_sym[open_hedge.contract_symbol] = (
                fut_ref_cash_by_sym.get(open_hedge.contract_symbol, 0.0)
                - float(delta_fut_units) * fut_settle_px
            )
            fut_marks_at_settlement[open_hedge.contract_symbol] = fut_settle_px

            fills_log.append(
                FillExecutionRecord(
                    fill_id=_next_id("FILL", "fill"),
                    position_id=(
                        open_position.position_id
                        if open_position is not None
                        else (active_trade.position_id if active_trade is not None else "HEDGE")
                    ),
                    intent_id=exp_fut_int_id,
                    signal_id=exp_fut_sig_id,
                    leg_id=open_hedge.leg_id,
                    signal_date=trade_date,
                    fill_date=trade_date,
                    quote_date=trade_date,
                    trade_tag="FUTURES_EXPIRY_SETTLEMENT",
                    cost_breakdown=bd_fut,
                )
            )
            open_hedge = None

        # ------------------------------------------------------------------
        # Step 3: Mark-to-market open options & futures at EOD
        # ------------------------------------------------------------------
        mtm_field = (
            eff_cfg.fill_price_mode.value
            if eff_cfg.fill_price_mode
            in (FillPriceMode.SETTLE, FillPriceMode.CLOSE, FillPriceMode.MID)
            else "settle_price"
        )
        if open_position is not None:
            marked_legs = mark_option_legs_with_market_data(
                open_position.option_legs,
                day_chain=day_chain,
                config=strategy_config,
                pricing_kernel=pricing_kernel,
                mtm_price_field=mtm_field,
            )
            open_position = open_position.with_option_legs(marked_legs)

        if open_hedge is not None:
            fut_row = _find_contract_row(day_chain, open_hedge.contract_symbol)
            if fut_row is not None:
                fut_mark_px, _ = resolve_bar_reference_price(
                    fut_row,
                    side=OrderSide.BUY,
                    fill_price_mode=eff_cfg.fill_price_mode
                    if eff_cfg.fill_price_mode != FillPriceMode.WORST_QUOTE
                    else FillPriceMode.SETTLE,
                )
                open_hedge = replace(open_hedge, last_mark_price=fut_mark_px)

        # Daily Futures Cash Variation Margin settlement:
        # Cash adjusts for EOD MTM of today's futures minus trade cash already booked.
        all_fut_syms = set(prev_hedge_units.keys()) | set(fut_delta_units_by_sym.keys())
        if open_hedge is not None:
            all_fut_syms.add(open_hedge.contract_symbol)

        day_hedge_gross_pnl_inr = 0.0
        for f_sym in sorted(all_fut_syms):
            prev_u_f, prev_m_f = prev_hedge_units.get(f_sym, (0, 0.0))
            delta_u_f = fut_delta_units_by_sym.get(f_sym, 0)
            curr_u_f = prev_u_f + delta_u_f

            if open_hedge is not None and open_hedge.contract_symbol == f_sym:
                curr_m_f = open_hedge.last_mark_price
            else:
                curr_m_f = fut_marks_at_settlement.get(f_sym, prev_m_f)

            # Settle daily futures variation margin up to curr_m_f so futures open MTM is 0.
            # Fill cash already deducted delta_u_f * fill_px; adding full MTM delta
            # reproduces exact futures PnL net of slippage and fees.
            variation_cash_adj = float(curr_u_f) * curr_m_f - float(prev_u_f) * prev_m_f
            cash_inr += variation_cash_adj

            # Gross futures PnL at reference prices:
            ref_cash_f = fut_ref_cash_by_sym.get(f_sym, 0.0)
            pnl_f = variation_cash_adj + ref_cash_f
            day_hedge_gross_pnl_inr += pnl_f

        # Exact gross option PnL at reference prices:
        all_opt_syms = set(prev_opt_map.keys()) | set(opt_delta_units_by_sym.keys())
        if open_position is not None:
            for lg in open_position.option_legs:
                all_opt_syms.add(lg.contract_symbol)

        curr_opt_map: dict[str, OptionLegPosition] = (
            {lg.contract_symbol: lg for lg in open_position.option_legs}
            if open_position is not None
            else {}
        )
        day_option_gross_pnl_inr = 0.0
        for o_sym in sorted(all_opt_syms):
            prev_leg = prev_opt_map.get(o_sym)
            curr_leg = curr_opt_map.get(o_sym)
            prev_u_o = prev_leg.signed_units if prev_leg is not None else 0
            prev_m_o = prev_leg.last_mark_price if prev_leg is not None else 0.0
            delta_u_o = opt_delta_units_by_sym.get(o_sym, 0)
            curr_u_o = prev_u_o + delta_u_o
            if curr_leg is not None:
                curr_m_o = curr_leg.last_mark_price
            else:
                curr_m_o = opt_marks_at_settlement.get(o_sym, prev_m_o)
            mtm_delta_o = float(curr_u_o) * curr_m_o - float(prev_u_o) * prev_m_o
            ref_cash_o = opt_ref_cash_by_sym.get(o_sym, 0.0)
            day_option_gross_pnl_inr += mtm_delta_o + ref_cash_o

        option_mtm_inr = (
            compute_option_legs_mtm_value_inr_pure(
                [float(lg.signed_units) for lg in open_position.option_legs],
                [float(lg.last_mark_price) for lg in open_position.option_legs],
            )
            if open_position is not None
            else 0.0
        )
        equity_net_inr = float(cash_inr + option_mtm_inr)
        day_net_pnl_inr = float(equity_net_inr - prev_equity_inr)
        day_gross_pnl_inr = float(day_option_gross_pnl_inr + day_hedge_gross_pnl_inr)
        cum_gross_pnl_inr += day_gross_pnl_inr
        equity_gross_inr = float(starting_cap + cum_gross_pnl_inr)

        if active_trade is not None:
            active_trade.gross_option_pnl_inr += day_option_gross_pnl_inr
            active_trade.gross_hedge_pnl_inr += day_hedge_gross_pnl_inr
            if open_position is not None:
                active_trade.holding_trading_days += 1

        # Greek PnL attribution over overnight held legs
        d_cal_days = (
            float((trade_date - prev_trade_date).days) if prev_trade_date is not None else 0.0
        )
        if prev_opt_legs:
            attr_units: list[float] = []
            attr_deltas: list[float] = []
            attr_gammas: list[float] = []
            attr_thetas: list[float] = []
            attr_vegas: list[float] = []
            attr_df: list[float] = []
            attr_dv: list[float] = []
            for p_leg in prev_opt_legs:
                attr_units.append(float(p_leg.signed_units))
                attr_deltas.append(p_leg.last_delta)
                attr_gammas.append(p_leg.last_gamma)
                attr_thetas.append(p_leg.last_theta_per_day)
                attr_vegas.append(p_leg.last_vega)
                c_leg = curr_opt_map.get(p_leg.contract_symbol)
                if c_leg is not None:
                    attr_df.append(c_leg.last_forward_price - p_leg.last_forward_price)
                    attr_dv.append(c_leg.last_implied_vol - p_leg.last_implied_vol)
                elif p_leg.contract_symbol in settled_option_legs_today:
                    _, _, settle_fwd = settled_option_legs_today[p_leg.contract_symbol]
                    attr_df.append(settle_fwd - p_leg.last_forward_price)
                    attr_dv.append(0.0)
                else:
                    row_o = _find_contract_row(day_chain, p_leg.contract_symbol)
                    if row_o is not None:
                        fwd_price_field = (
                            eff_cfg.fill_price_mode.value
                            if eff_cfg.fill_price_mode
                            in (FillPriceMode.SETTLE, FillPriceMode.CLOSE)
                            else "settle_price"
                        )
                        fwd_now = resolve_forward_for_expiry_day(
                            day_chain,
                            expiry_date=p_leg.expiry_date,
                            config=strategy_config,
                            price_field=fwd_price_field,
                        )
                        attr_df.append(fwd_now - p_leg.last_forward_price)
                        exit_mark_px = (
                            0.5 * (float(row_o["bid"]) + float(row_o["ask"]))
                            if mtm_field == "mid" and float(row_o["bid"]) > 0.0
                            else float(row_o.get(mtm_field, row_o["close"]))
                        )
                        raw_exit_iv = row_o.get("implied_vol")
                        if (
                            mtm_field == "settle_price"
                            and raw_exit_iv is not None
                            and np.isfinite(float(raw_exit_iv))
                            and float(raw_exit_iv) > 0.0
                        ):
                            attr_dv.append(float(raw_exit_iv) - p_leg.last_implied_vol)
                        else:
                            solved_exit_iv = _solve_single_leg_greeks(
                                day_chain=day_chain,
                                row=row_o,
                                config=strategy_config,
                                mark_px=exit_mark_px,
                                pricing_kernel=pricing_kernel,
                            )[0]
                            attr_dv.append(
                                solved_exit_iv - p_leg.last_implied_vol
                                if np.isfinite(solved_exit_iv) and solved_exit_iv > 0.0
                                else 0.0
                            )
                    else:
                        attr_df.append(spot_today - p_leg.last_forward_price)
                        attr_dv.append(0.0)

            attribution: DailyPnlAttribution = build_daily_pnl_attribution(
                trade_date=trade_date,
                prev_signed_units=attr_units,
                prev_deltas=attr_deltas,
                prev_gammas=attr_gammas,
                prev_thetas_per_day=attr_thetas,
                prev_vegas=attr_vegas,
                d_forward=attr_df,
                d_vol=attr_dv,
                d_calendar_days=d_cal_days,
                option_gross_pnl_inr=day_option_gross_pnl_inr,
                hedge_pnl_inr=day_hedge_gross_pnl_inr,
                explicit_charges_inr=day_charges_inr,
                slippage_inr=day_slippage_inr,
            )
        else:
            attribution = build_daily_pnl_attribution(
                trade_date=trade_date,
                prev_signed_units=np.empty(0, dtype=np.float64),
                prev_deltas=np.empty(0, dtype=np.float64),
                prev_gammas=np.empty(0, dtype=np.float64),
                prev_thetas_per_day=np.empty(0, dtype=np.float64),
                prev_vegas=np.empty(0, dtype=np.float64),
                d_forward=np.empty(0, dtype=np.float64),
                d_vol=np.empty(0, dtype=np.float64),
                d_calendar_days=d_cal_days,
                option_gross_pnl_inr=day_option_gross_pnl_inr,
                hedge_pnl_inr=day_hedge_gross_pnl_inr,
                explicit_charges_inr=day_charges_inr,
                slippage_inr=day_slippage_inr,
            )

        # If a straddle already closed/expired and its hedge is also now flat, finalize trade log
        if (
            closed_by_exit_or_expiry_today
            and open_position is None
            and (open_hedge is None or open_hedge.signed_lots == 0)
        ):
            _close_active_trade(trade_date, day_exit_reason or "EXIT")

        # ------------------------------------------------------------------
        # Step 4: Evaluate current portfolio margin & shortfall handling
        # ------------------------------------------------------------------
        curr_opt_legs = open_position.option_legs if open_position is not None else ()
        curr_hedge_units = open_hedge.signed_units if open_hedge is not None else 0
        curr_margin = _compute_margin_for_hypothetical_legs(
            legs=curr_opt_legs,
            hedge_signed_units=curr_hedge_units,
            underlying_spot=spot_today,
            available_margin_inr=max(0.0, equity_net_inr),
            config=day_margin_cfg,
            expiry_lookup=expiry_id_map,
            as_of_date=trade_date,
        )

        feat_row = features_by_date.get(trade_date)
        qual_row = quality_by_date.get(trade_date)
        rv_fcst = forecasts_by_date.get(trade_date)

        ivr_ctx, iv_ctx, rv_ctx, spread_ctx = _extract_feature_context(
            feat_row,
            rv_fcst,
            eff_cfg.iv_feature_column,
            eff_cfg.iv_rank_column,
        )

        # Default hedge lot size on trade_date for net delta reporting
        default_hedge_lot_size = (
            open_hedge.lot_size
            if open_hedge is not None
            else (
                open_position.lot_size
                if open_position is not None
                else strategy_config.universe.default_lot_size
            )
        )
        curr_greeks, curr_hedge_eval = evaluate_legs_delta_hedge(
            curr_opt_legs,
            open_hedge,
            hedge_lot_size=default_hedge_lot_size,
            delta_hedge_config=strategy_config.delta_hedge,
        )

        # Margin Shortfall Handling during an open position
        if (open_position is not None or open_hedge is not None) and not curr_margin.approved:
            reason_shortfall = curr_margin.rejection_reason or "Available margin breached."
            logger.warning(
                "MARGIN SHORTFALL on %s (%s): required=INR %.2f, available=INR %.2f, rule=%s",
                trade_date.isoformat(),
                open_position.position_id if open_position is not None else "HEDGE_ONLY",
                curr_margin.total_required_margin_inr,
                curr_margin.available_margin_inr,
                eff_cfg.margin_shortfall_rule.value,
            )
            shortfalls_log.append(
                MarginShortfallRecord(
                    trade_date=trade_date,
                    position_id=open_position.position_id if open_position is not None else None,
                    required_margin_inr=curr_margin.total_required_margin_inr,
                    available_margin_inr=curr_margin.available_margin_inr,
                    utilization_ratio=curr_margin.utilization_ratio,
                    action_taken=eff_cfg.margin_shortfall_rule.value,
                    reason=reason_shortfall,
                )
            )

            if eff_cfg.margin_shortfall_rule == MarginShortfallRule.FORCE_CLOSE_ALL:
                pending_exit = _build_full_exit_pending_order(
                    signal_id=_next_id("SIG", "signal"),
                    intent_id=_next_id("INT", "intent"),
                    trade_date=trade_date,
                    day_chain=day_chain,
                    open_position=open_position,
                    open_hedge=open_hedge,
                    strategy_config=strategy_config,
                    eff_cfg=eff_cfg,
                    equity_net_inr=equity_net_inr,
                    action=SignalAction.EXIT_STOP_LOSS,
                    trade_tag="EXIT_MARGIN_SHORTFALL",
                    reason=f"Margin shortfall force-close: {reason_shortfall}",
                    net_delta_lots=curr_hedge_eval.net_delta_lots,
                    ivr_ctx=ivr_ctx,
                    iv_ctx=iv_ctx,
                    rv_ctx=rv_ctx,
                    spread_ctx=spread_ctx,
                    is_synthetic_data=is_synthetic_data,
                )
                if pending_exit is not None:
                    signals_log.append(pending_exit.signal)
                    intents_log.append(pending_exit.intent)
                    pending_orders.append(pending_exit)
                    day_signal_action = pending_exit.signal.action.value
                    pending_exit_queued_today = True
            elif eff_cfg.margin_shortfall_rule == MarginShortfallRule.FORCE_CLOSE_HEDGE_FIRST:
                opt_only_margin = _compute_margin_for_hypothetical_legs(
                    legs=curr_opt_legs,
                    hedge_signed_units=0,
                    underlying_spot=spot_today,
                    available_margin_inr=max(0.0, equity_net_inr),
                    config=day_margin_cfg,
                    expiry_lookup=expiry_id_map,
                    as_of_date=trade_date,
                )
                if open_hedge is not None and opt_only_margin.approved:
                    row_f = _find_contract_row(day_chain, open_hedge.contract_symbol)
                    f_side = OrderSide.SELL if open_hedge.signed_lots > 0 else OrderSide.BUY
                    f_ref, f_spread = (
                        resolve_bar_reference_price(
                            row_f, side=f_side, fill_price_mode=eff_cfg.fill_price_mode
                        )
                        if row_f is not None
                        else (open_hedge.last_mark_price, 0.0)
                    )
                    sig_id = _next_id("SIG", "signal")
                    int_id = _next_id("INT", "intent")
                    h_sig = TradingSignal(
                        signal_id=sig_id,
                        trade_date=trade_date,
                        generated_at=_eod_timestamp(trade_date),
                        symbol=strategy_config.universe.symbol,
                        action=SignalAction.DELTA_HEDGE,
                        target_expiry=open_hedge.expiry_date,
                        atm_strike=None,
                        iv_rank=ivr_ctx,
                        atm_iv=iv_ctx,
                        forecast_rv=rv_ctx,
                        iv_rv_spread=spread_ctx,
                        net_portfolio_delta_lots=curr_hedge_eval.net_delta_lots,
                        confidence=1.0,
                        reason="Margin shortfall hedge unwind",
                        is_synthetic_data=is_synthetic_data,
                    )
                    h_leg = OrderLegIntent(
                        leg_id=f"{open_hedge.leg_id}_UNWIND",
                        contract_symbol=open_hedge.contract_symbol,
                        instrument_type=InstrumentType.FUTIDX,
                        expiry_date=open_hedge.expiry_date,
                        strike_price=None,
                        option_type=None,
                        side=f_side,
                        quantity_lots=abs(open_hedge.signed_lots),
                        lot_size=open_hedge.lot_size,
                        quantity_units=abs(open_hedge.signed_units),
                        order_type=OrderType.MARKET,
                        limit_price=None,
                        reference_mid_price=f_ref,
                        reference_spread=f_spread,
                    )
                    h_intent = OrderIntent(
                        intent_id=int_id,
                        signal_id=sig_id,
                        trade_date=trade_date,
                        symbol=strategy_config.universe.symbol,
                        purpose=OrderPurpose.DELTA_HEDGE,
                        time_in_force=TimeInForce.DAY,
                        legs=(h_leg,),
                        estimated_margin_inr=opt_only_margin.total_required_margin_inr,
                        available_margin_inr=max(0.0, equity_net_inr),
                        max_slippage_bps=eff_cfg.max_slippage_bps,
                    )
                    signals_log.append(h_sig)
                    intents_log.append(h_intent)
                    pending_orders.append(
                        _PendingOrder(
                            signal=h_sig,
                            intent=h_intent,
                            signal_date=trade_date,
                            trade_tag="HEDGE_MARGIN_UNWIND",
                            position_id=(
                                open_position.position_id if open_position is not None else None
                            ),
                        )
                    )
                    day_signal_action = SignalAction.DELTA_HEDGE.value
                    pending_exit_queued_today = True
                else:
                    pending_exit = _build_full_exit_pending_order(
                        signal_id=_next_id("SIG", "signal"),
                        intent_id=_next_id("INT", "intent"),
                        trade_date=trade_date,
                        day_chain=day_chain,
                        open_position=open_position,
                        open_hedge=open_hedge,
                        strategy_config=strategy_config,
                        eff_cfg=eff_cfg,
                        equity_net_inr=equity_net_inr,
                        action=SignalAction.EXIT_STOP_LOSS,
                        trade_tag="EXIT_MARGIN_SHORTFALL",
                        reason=f"Margin shortfall force-close: {reason_shortfall}",
                        net_delta_lots=curr_hedge_eval.net_delta_lots,
                        ivr_ctx=ivr_ctx,
                        iv_ctx=iv_ctx,
                        rv_ctx=rv_ctx,
                        spread_ctx=spread_ctx,
                        is_synthetic_data=is_synthetic_data,
                    )
                    if pending_exit is not None:
                        signals_log.append(pending_exit.signal)
                        intents_log.append(pending_exit.intent)
                        pending_orders.append(pending_exit)
                        day_signal_action = pending_exit.signal.action.value
                        pending_exit_queued_today = True

        # ------------------------------------------------------------------
        # Step 5: Evaluate Strategy Exit Rules on open position
        # ------------------------------------------------------------------
        if open_position is not None and not pending_exit_queued_today:
            cost_to_close = compute_cost_to_close_inr(open_position.option_legs)
            init_credit = open_position.initial_credit_ref_inr
            rem_dte = (open_position.target_expiry - trade_date).days

            stop_mult = strategy_config.exit_rules.stop_loss_credit_multiple
            profit_mult = 1.0 - strategy_config.exit_rules.profit_target_pct_of_credit
            stop_threshold = stop_mult * init_credit
            profit_threshold = profit_mult * init_credit

            exit_spec: tuple[SignalAction, str, str] | None = None
            if cost_to_close >= stop_threshold and init_credit > 0.0:
                exit_spec = (
                    SignalAction.EXIT_STOP_LOSS,
                    "EXIT_STOP_LOSS",
                    (
                        f"Stop loss hit: cost_to_close INR {cost_to_close:.2f} >= "
                        f"{stop_mult:.2f}x credit ({stop_threshold:.2f})"
                    ),
                )
            elif cost_to_close <= profit_threshold and init_credit > 0.0:
                exit_spec = (
                    SignalAction.EXIT_PROFIT_TARGET,
                    "EXIT_PROFIT_TARGET",
                    (
                        f"Profit target hit: cost_to_close INR {cost_to_close:.2f} <= "
                        f"{profit_mult:.2f}x credit ({profit_threshold:.2f})"
                    ),
                )
            elif rem_dte <= strategy_config.exit_rules.exit_dte:
                exit_spec = (
                    SignalAction.EXIT_DTE,
                    "EXIT_DTE",
                    (
                        f"Exit DTE reached: remaining DTE {rem_dte} <= "
                        f"threshold {strategy_config.exit_rules.exit_dte}"
                    ),
                )

            if exit_spec is not None:
                pending_exit = _build_full_exit_pending_order(
                    signal_id=_next_id("SIG", "signal"),
                    intent_id=_next_id("INT", "intent"),
                    trade_date=trade_date,
                    day_chain=day_chain,
                    open_position=open_position,
                    open_hedge=open_hedge,
                    strategy_config=strategy_config,
                    eff_cfg=eff_cfg,
                    equity_net_inr=equity_net_inr,
                    action=exit_spec[0],
                    trade_tag=exit_spec[1],
                    reason=exit_spec[2],
                    net_delta_lots=curr_hedge_eval.net_delta_lots,
                    ivr_ctx=ivr_ctx,
                    iv_ctx=iv_ctx,
                    rv_ctx=rv_ctx,
                    spread_ctx=spread_ctx,
                    is_synthetic_data=is_synthetic_data,
                )
                if pending_exit is not None:
                    signals_log.append(pending_exit.signal)
                    intents_log.append(pending_exit.intent)
                    pending_orders.append(pending_exit)
                    day_signal_action = pending_exit.signal.action.value
                    pending_exit_queued_today = True

        # ------------------------------------------------------------------
        # Step 6: Check Futures Roll / Orphan Hedge Close / Delta-Hedge Band
        # ------------------------------------------------------------------
        if not pending_exit_queued_today:
            roll_action, next_fut_row = plan_futures_expiry_action(
                open_hedge=open_hedge,
                open_position=open_position,
                day_chain=day_chain,
                current_date=trade_date,
                roll_before_dte=eff_cfg.futures_roll_before_dte,
            )

            if roll_action == FuturesExpiryAction.CLOSE and open_hedge is not None:
                pending_exit = _build_full_exit_pending_order(
                    signal_id=_next_id("SIG", "signal"),
                    intent_id=_next_id("INT", "intent"),
                    trade_date=trade_date,
                    day_chain=day_chain,
                    open_position=open_position,
                    open_hedge=open_hedge,
                    strategy_config=strategy_config,
                    eff_cfg=eff_cfg,
                    equity_net_inr=equity_net_inr,
                    action=SignalAction.DELTA_HEDGE,
                    trade_tag="HEDGE_ORPHAN_CLOSE",
                    reason="Closing residual futures hedge after option expiry",
                    net_delta_lots=curr_hedge_eval.net_delta_lots,
                    ivr_ctx=ivr_ctx,
                    iv_ctx=iv_ctx,
                    rv_ctx=rv_ctx,
                    spread_ctx=spread_ctx,
                    is_synthetic_data=is_synthetic_data,
                )
                if pending_exit is not None:
                    signals_log.append(pending_exit.signal)
                    intents_log.append(pending_exit.intent)
                    pending_orders.append(pending_exit)
                    day_signal_action = pending_exit.signal.action.value
                    pending_exit_queued_today = True
            elif (
                roll_action == FuturesExpiryAction.ROLL
                and open_hedge is not None
                and next_fut_row is not None
                and open_position is not None
            ):
                next_fut_sym = str(next_fut_row["contract_symbol"])
                next_fut_exp: date = next_fut_row["expiry_date"]
                next_fut_lot = resolve_point_in_time_lot_size(
                    as_of_date=trade_date,
                    config=strategy_config,
                    expiry_date=next_fut_exp,
                    market_bar_lot_size=int(next_fut_row["lot_size"]),
                    lot_size_schedule=eff_cfg.lot_size_schedule,
                )
                target_new_lots = int(np.rint(curr_hedge_eval.ideal_hedge_lots))
                close_old_side = OrderSide.SELL if open_hedge.signed_lots > 0 else OrderSide.BUY
                row_old = _find_contract_row(day_chain, open_hedge.contract_symbol)
                old_ref, old_spr = (
                    resolve_bar_reference_price(
                        row_old, side=close_old_side, fill_price_mode=eff_cfg.fill_price_mode
                    )
                    if row_old is not None
                    else (open_hedge.last_mark_price, 0.0)
                )
                roll_legs: list[OrderLegIntent] = [
                    OrderLegIntent(
                        leg_id=f"{open_hedge.leg_id}_ROLL_CLOSE",
                        contract_symbol=open_hedge.contract_symbol,
                        instrument_type=InstrumentType.FUTIDX,
                        expiry_date=open_hedge.expiry_date,
                        strike_price=None,
                        option_type=None,
                        side=close_old_side,
                        quantity_lots=abs(open_hedge.signed_lots),
                        lot_size=open_hedge.lot_size,
                        quantity_units=abs(open_hedge.signed_units),
                        order_type=OrderType.MARKET,
                        limit_price=None,
                        reference_mid_price=old_ref,
                        reference_spread=old_spr,
                    )
                ]
                if target_new_lots != 0:
                    open_new_side = OrderSide.BUY if target_new_lots > 0 else OrderSide.SELL
                    new_ref, new_spr = resolve_bar_reference_price(
                        next_fut_row, side=open_new_side, fill_price_mode=eff_cfg.fill_price_mode
                    )
                    roll_legs.append(
                        OrderLegIntent(
                            leg_id=f"{open_position.position_id}_HEDGE_ROLL_OPEN",
                            contract_symbol=next_fut_sym,
                            instrument_type=InstrumentType.FUTIDX,
                            expiry_date=next_fut_exp,
                            strike_price=None,
                            option_type=None,
                            side=open_new_side,
                            quantity_lots=abs(target_new_lots),
                            lot_size=next_fut_lot,
                            quantity_units=abs(target_new_lots) * next_fut_lot,
                            order_type=OrderType.MARKET,
                            limit_price=None,
                            reference_mid_price=new_ref,
                            reference_spread=new_spr,
                        )
                    )
                sig_id = _next_id("SIG", "signal")
                int_id = _next_id("INT", "intent")
                r_sig = TradingSignal(
                    signal_id=sig_id,
                    trade_date=trade_date,
                    generated_at=_eod_timestamp(trade_date),
                    symbol=strategy_config.universe.symbol,
                    action=SignalAction.DELTA_HEDGE,
                    target_expiry=next_fut_exp,
                    atm_strike=None,
                    iv_rank=ivr_ctx,
                    atm_iv=iv_ctx,
                    forecast_rv=rv_ctx,
                    iv_rv_spread=spread_ctx,
                    net_portfolio_delta_lots=curr_hedge_eval.net_delta_lots,
                    confidence=1.0,
                    reason=f"Futures roll {open_hedge.contract_symbol} -> {next_fut_sym}",
                    is_synthetic_data=is_synthetic_data,
                )
                proj_after_roll = _compute_margin_for_hypothetical_legs(
                    legs=curr_opt_legs,
                    hedge_signed_units=target_new_lots * next_fut_lot,
                    underlying_spot=spot_today,
                    available_margin_inr=max(0.0, equity_net_inr),
                    config=day_margin_cfg,
                    expiry_lookup=expiry_id_map,
                    as_of_date=trade_date,
                )
                r_intent = OrderIntent(
                    intent_id=int_id,
                    signal_id=sig_id,
                    trade_date=trade_date,
                    symbol=strategy_config.universe.symbol,
                    purpose=OrderPurpose.DELTA_HEDGE,
                    time_in_force=TimeInForce.DAY,
                    legs=tuple(roll_legs),
                    estimated_margin_inr=proj_after_roll.total_required_margin_inr,
                    available_margin_inr=max(0.0, equity_net_inr),
                    max_slippage_bps=eff_cfg.max_slippage_bps,
                )
                signals_log.append(r_sig)
                intents_log.append(r_intent)
                routing = route_order_intent_pure(
                    r_intent,
                    required_span_inr=proj_after_roll.required_span_inr,
                    required_exposure_inr=proj_after_roll.required_exposure_inr,
                    max_utilization_pct=strategy_config.capital_margin.max_margin_utilization_pct,
                    margin_buffer_inr=strategy_config.capital_margin.margin_buffer_inr,
                )
                if routing.accepted:
                    pending_orders.append(
                        _PendingOrder(
                            signal=r_sig,
                            intent=r_intent,
                            signal_date=trade_date,
                            trade_tag="FUTURES_ROLL",
                            position_id=open_position.position_id,
                        )
                    )
                    day_signal_action = SignalAction.DELTA_HEDGE.value
                else:
                    logger.warning(
                        "Rejected futures roll %s on %s: %s",
                        int_id,
                        trade_date.isoformat(),
                        routing.status_message,
                    )
                    rejected_log.append(
                        RejectedOrderRecord(
                            trade_date=trade_date,
                            intent_id=int_id,
                            signal_id=sig_id,
                            purpose=r_intent.purpose.value,
                            required_span_inr=routing.margin_check.required_span_inr,
                            required_exposure_inr=routing.margin_check.required_exposure_inr,
                            total_required_margin_inr=routing.margin_check.total_required_margin_inr,
                            available_margin_inr=max(0.0, equity_net_inr),
                            utilization_ratio=routing.margin_check.utilization_ratio,
                            rejection_reason=routing.status_message,
                        )
                    )
            elif (
                open_position is not None
                and strategy_config.delta_hedge.enabled
                and curr_hedge_eval.band_breached
            ):
                # Rebalance with selected futures contract
                fut_row_sel = (
                    _find_contract_row(day_chain, open_hedge.contract_symbol)
                    if open_hedge is not None
                    else select_hedge_futures_contract(
                        day_chain,
                        target_option_expiry=open_position.target_expiry,
                        delta_hedge_config=strategy_config.delta_hedge,
                        min_dte=1,
                    )
                )
                if fut_row_sel is None:
                    logger.warning(
                        "Delta hedge band breached on %s (net_delta=%.3f), "
                        "but no active FUTIDX contract with dte>=1 found.",
                        trade_date.isoformat(),
                        curr_hedge_eval.net_delta_lots,
                    )
                else:
                    fut_lot = (
                        open_hedge.lot_size
                        if open_hedge is not None
                        else resolve_point_in_time_lot_size(
                            as_of_date=trade_date,
                            config=strategy_config,
                            expiry_date=fut_row_sel["expiry_date"],
                            market_bar_lot_size=int(fut_row_sel["lot_size"]),
                            lot_size_schedule=eff_cfg.lot_size_schedule,
                        )
                    )
                    _, hedge_dec = evaluate_legs_delta_hedge(
                        open_position.option_legs,
                        open_hedge,
                        hedge_lot_size=fut_lot,
                        delta_hedge_config=strategy_config.delta_hedge,
                    )
                    if hedge_dec.delta_trade_lots != 0:
                        f_sym = str(fut_row_sel["contract_symbol"])
                        f_exp: date = fut_row_sel["expiry_date"]
                        f_side = OrderSide.BUY if hedge_dec.delta_trade_lots > 0 else OrderSide.SELL
                        f_ref, f_spread = resolve_bar_reference_price(
                            fut_row_sel, side=f_side, fill_price_mode=eff_cfg.fill_price_mode
                        )
                        trade_lots_abs = abs(hedge_dec.delta_trade_lots)
                        sig_id = _next_id("SIG", "signal")
                        int_id = _next_id("INT", "intent")
                        h_sig = TradingSignal(
                            signal_id=sig_id,
                            trade_date=trade_date,
                            generated_at=_eod_timestamp(trade_date),
                            symbol=strategy_config.universe.symbol,
                            action=SignalAction.DELTA_HEDGE,
                            target_expiry=f_exp,
                            atm_strike=None,
                            iv_rank=ivr_ctx,
                            atm_iv=iv_ctx,
                            forecast_rv=rv_ctx,
                            iv_rv_spread=spread_ctx,
                            net_portfolio_delta_lots=hedge_dec.net_delta_lots,
                            confidence=1.0,
                            reason=(
                                f"Delta band exceeded: |{hedge_dec.net_delta_lots:.3f}| > "
                                f"{hedge_dec.abs_band_lots:.3f}; "
                                f"trade {hedge_dec.delta_trade_lots:+d} lot(s)"
                            ),
                            is_synthetic_data=is_synthetic_data,
                        )
                        h_leg = OrderLegIntent(
                            leg_id=f"{open_position.position_id}_HEDGE_{trade_date.strftime('%Y%m%d')}",
                            contract_symbol=f_sym,
                            instrument_type=InstrumentType.FUTIDX,
                            expiry_date=f_exp,
                            strike_price=None,
                            option_type=None,
                            side=f_side,
                            quantity_lots=trade_lots_abs,
                            lot_size=fut_lot,
                            quantity_units=trade_lots_abs * fut_lot,
                            order_type=OrderType.MARKET,
                            limit_price=None,
                            reference_mid_price=f_ref,
                            reference_spread=f_spread,
                        )
                        proj_hedge_units = hedge_dec.target_hedge_lots * fut_lot
                        proj_margin = _compute_margin_for_hypothetical_legs(
                            legs=curr_opt_legs,
                            hedge_signed_units=proj_hedge_units,
                            underlying_spot=spot_today,
                            available_margin_inr=max(0.0, equity_net_inr),
                            config=day_margin_cfg,
                            expiry_lookup=expiry_id_map,
                            as_of_date=trade_date,
                        )
                        h_intent = OrderIntent(
                            intent_id=int_id,
                            signal_id=sig_id,
                            trade_date=trade_date,
                            symbol=strategy_config.universe.symbol,
                            purpose=OrderPurpose.DELTA_HEDGE,
                            time_in_force=TimeInForce.DAY,
                            legs=(h_leg,),
                            estimated_margin_inr=proj_margin.total_required_margin_inr,
                            available_margin_inr=max(0.0, equity_net_inr),
                            max_slippage_bps=eff_cfg.max_slippage_bps,
                        )
                        signals_log.append(h_sig)
                        intents_log.append(h_intent)
                        routing = route_order_intent_pure(
                            h_intent,
                            required_span_inr=proj_margin.required_span_inr,
                            required_exposure_inr=proj_margin.required_exposure_inr,
                            max_utilization_pct=strategy_config.capital_margin.max_margin_utilization_pct,
                            margin_buffer_inr=strategy_config.capital_margin.margin_buffer_inr,
                        )
                        if routing.accepted:
                            pending_orders.append(
                                _PendingOrder(
                                    signal=h_sig,
                                    intent=h_intent,
                                    signal_date=trade_date,
                                    trade_tag="DELTA_HEDGE",
                                    position_id=open_position.position_id,
                                )
                            )
                            day_signal_action = SignalAction.DELTA_HEDGE.value
                        else:
                            logger.warning(
                                "Rejected delta hedge order %s on %s: %s",
                                int_id,
                                trade_date.isoformat(),
                                routing.status_message,
                            )
                            rejected_log.append(
                                RejectedOrderRecord(
                                    trade_date=trade_date,
                                    intent_id=int_id,
                                    signal_id=sig_id,
                                    purpose=h_intent.purpose.value,
                                    required_span_inr=routing.margin_check.required_span_inr,
                                    required_exposure_inr=routing.margin_check.required_exposure_inr,
                                    total_required_margin_inr=routing.margin_check.total_required_margin_inr,
                                    available_margin_inr=max(0.0, equity_net_inr),
                                    utilization_ratio=routing.margin_check.utilization_ratio,
                                    rejection_reason=routing.status_message,
                                )
                            )

        # ------------------------------------------------------------------
        # Step 7: Process New Short Straddle Entry when Flat
        # ------------------------------------------------------------------
        if open_position is None and open_hedge is None and not pending_orders:
            skip_reason: str | None = None
            raw_ivr: Any = feat_row.get(eff_cfg.iv_rank_column) if feat_row is not None else None
            raw_iv: Any = feat_row.get(eff_cfg.iv_feature_column) if feat_row is not None else None
            raw_warm: Any = feat_row.get("iv_rank_is_warm") if feat_row is not None else None
            raw_exp: Any = feat_row.get("target_expiry") if feat_row is not None else None
            raw_dte: Any = feat_row.get("target_dte") if feat_row is not None else None
            raw_strike: Any = feat_row.get("atm_strike") if feat_row is not None else None

            if feat_row is None:
                skip_reason = "missing_daily_features"
            elif eff_cfg.require_ok_quality_status and qual_row is not None:
                q_status = str(qual_row.get("quality_status", "OK"))
                iv_fail_rate = float(qual_row.get("iv_solver_failure_rate") or 0.0)
                has_gap = bool(qual_row.get("rolling_21d_has_gap", False))
                if (
                    q_status != "OK"
                    or iv_fail_rate > eff_cfg.max_iv_solver_failure_rate
                    or has_gap
                ):
                    skip_reason = (
                        f"low_quality_features (status={q_status}, "
                        f"iv_fail_rate={iv_fail_rate:.2%}, rolling_gap={has_gap})"
                    )
            if skip_reason is None and eff_cfg.require_warm_iv_rank and not bool(raw_warm):
                skip_reason = "iv_rank_warmup_incomplete"
            if skip_reason is None and (raw_ivr is None or not np.isfinite(float(raw_ivr))):
                skip_reason = "missing_iv_rank"
            if skip_reason is None and (
                raw_iv is None or not np.isfinite(float(raw_iv)) or float(raw_iv) <= 0.0
            ):
                skip_reason = "missing_atm_iv"
            if skip_reason is None and (
                rv_fcst is None or not np.isfinite(rv_fcst) or rv_fcst <= 0.0
            ):
                skip_reason = "missing_oos_rv_forecast"
            if skip_reason is None:
                if raw_exp is None or raw_dte is None or raw_strike is None:
                    skip_reason = "missing_target_contract_fields"
                else:
                    dte_val = int(raw_dte)
                    if not (
                        strategy_config.strategy.target_entry_dte_min
                        <= dte_val
                        <= strategy_config.strategy.target_entry_dte_max
                    ):
                        skip_reason = (
                            f"dte_outside_entry_window (target_dte={dte_val}, "
                            f"allowed=[{strategy_config.strategy.target_entry_dte_min}, "
                            f"{strategy_config.strategy.target_entry_dte_max}])"
                        )

            if skip_reason is not None:
                day_skip_reason = skip_reason
                logger.info("Skipped entry on %s: %s", trade_date.isoformat(), skip_reason)
            else:
                ivr_val = float(raw_ivr)
                iv_val = float(raw_iv)
                assert rv_fcst is not None
                iv_rv_spread = iv_val - rv_fcst

                if ivr_val <= strategy_config.strategy.iv_rank_entry_threshold:
                    day_skip_reason = (
                        f"iv_rank_below_threshold ({ivr_val:.2f} <= "
                        f"{strategy_config.strategy.iv_rank_entry_threshold:.2f})"
                    )
                elif iv_rv_spread <= strategy_config.strategy.iv_rv_spread_entry_threshold:
                    day_skip_reason = (
                        f"iv_rv_spread_below_threshold ({iv_rv_spread:.4f} <= "
                        f"{strategy_config.strategy.iv_rv_spread_entry_threshold:.4f})"
                    )
                else:
                    assert isinstance(raw_exp, date)
                    target_exp_d = raw_exp
                    atm_k = float(raw_strike)
                    atm_rows = day_chain.filter(
                        (pl.col("instrument_type") == "OPTIDX")
                        & (pl.col("expiry_date") == target_exp_d)
                        & ((pl.col("strike_price") - atm_k).abs() < 1e-6)
                    )
                    ce_rows = atm_rows.filter(pl.col("option_type") == "CE")
                    pe_rows = atm_rows.filter(pl.col("option_type") == "PE")

                    if ce_rows.height == 0 or pe_rows.height == 0:
                        day_skip_reason = "missing_atm_straddle_quotes"
                        logger.warning(
                            "Skipped entry on %s: missing CE/PE quotes for expiry=%s strike=%.1f",
                            trade_date.isoformat(),
                            target_exp_d.isoformat(),
                            atm_k,
                        )
                    else:
                        ce_row = ce_rows.row(0, named=True)
                        pe_row = pe_rows.row(0, named=True)
                        lot_sz = resolve_point_in_time_lot_size(
                            as_of_date=trade_date,
                            config=strategy_config,
                            expiry_date=target_exp_d,
                            market_bar_lot_size=int(ce_row["lot_size"]),
                            lot_size_schedule=eff_cfg.lot_size_schedule,
                        )
                        lots = strategy_config.strategy.base_straddle_lots
                        ce_ref, ce_spr = resolve_bar_reference_price(
                            ce_row, side=OrderSide.SELL, fill_price_mode=eff_cfg.fill_price_mode
                        )
                        pe_ref, pe_spr = resolve_bar_reference_price(
                            pe_row, side=OrderSide.SELL, fill_price_mode=eff_cfg.fill_price_mode
                        )

                        sig_id = _next_id("SIG", "signal")
                        int_id = _next_id("INT", "intent")
                        exp_type_ent = ExpiryType(str(ce_row["expiry_type"]))
                        hyp_legs = build_short_straddle_legs(
                            position_id="HYP_ENTRY",
                            ce_contract_symbol=str(ce_row["contract_symbol"]),
                            pe_contract_symbol=str(pe_row["contract_symbol"]),
                            expiry_date=target_exp_d,
                            expiry_type=exp_type_ent,
                            atm_strike=atm_k,
                            lots=lots,
                            lot_size=lot_sz,
                            ce_entry_fill_price=ce_ref,
                            ce_entry_ref_price=ce_ref,
                            pe_entry_fill_price=pe_ref,
                            pe_entry_ref_price=pe_ref,
                            entry_date=trade_date,
                        )
                        margin_proj = _compute_margin_for_hypothetical_legs(
                            legs=hyp_legs,
                            hedge_signed_units=0,
                            underlying_spot=spot_today,
                            available_margin_inr=max(0.0, equity_net_inr),
                            config=day_margin_cfg,
                            expiry_lookup=expiry_id_map,
                            as_of_date=trade_date,
                        )
                        ce_iv_g = _solve_single_leg_greeks(
                            day_chain=day_chain,
                            row=ce_row,
                            config=strategy_config,
                            mark_px=ce_ref,
                            pricing_kernel=pricing_kernel,
                        )
                        pe_iv_g = _solve_single_leg_greeks(
                            day_chain=day_chain,
                            row=pe_row,
                            config=strategy_config,
                            mark_px=pe_ref,
                            pricing_kernel=pricing_kernel,
                        )
                        entry_net_delta_lots = float(
                            (-lots * lot_sz * (ce_iv_g[1] + pe_iv_g[1])) / float(lot_sz)
                        )

                        thresh_ivr = strategy_config.strategy.iv_rank_entry_threshold
                        thresh_spr = strategy_config.strategy.iv_rv_spread_entry_threshold
                        e_sig = TradingSignal(
                            signal_id=sig_id,
                            trade_date=trade_date,
                            generated_at=_eod_timestamp(trade_date),
                            symbol=strategy_config.universe.symbol,
                            action=SignalAction.ENTER_SHORT_STRADDLE,
                            target_expiry=target_exp_d,
                            atm_strike=atm_k,
                            iv_rank=ivr_val,
                            atm_iv=iv_val,
                            forecast_rv=rv_fcst,
                            iv_rv_spread=iv_rv_spread,
                            net_portfolio_delta_lots=entry_net_delta_lots,
                            confidence=float(np.clip((ivr_val - 50.0) / 50.0, 0.0, 1.0)),
                            reason=(
                                f"IVR={ivr_val:.1f} > {thresh_ivr:.1f}, "
                                f"IV-RV={iv_rv_spread:.4f} > {thresh_spr:.4f}"
                            ),
                            is_synthetic_data=is_synthetic_data,
                        )
                        e_legs = (
                            OrderLegIntent(
                                leg_id=f"{int_id}_CE",
                                contract_symbol=str(ce_row["contract_symbol"]),
                                instrument_type=InstrumentType.OPTIDX,
                                expiry_date=target_exp_d,
                                strike_price=atm_k,
                                option_type=OptionType.CE,
                                side=OrderSide.SELL,
                                quantity_lots=lots,
                                lot_size=lot_sz,
                                quantity_units=lots * lot_sz,
                                order_type=OrderType.MARKET,
                                limit_price=None,
                                reference_mid_price=ce_ref,
                                reference_spread=ce_spr,
                            ),
                            OrderLegIntent(
                                leg_id=f"{int_id}_PE",
                                contract_symbol=str(pe_row["contract_symbol"]),
                                instrument_type=InstrumentType.OPTIDX,
                                expiry_date=target_exp_d,
                                strike_price=atm_k,
                                option_type=OptionType.PE,
                                side=OrderSide.SELL,
                                quantity_lots=lots,
                                lot_size=lot_sz,
                                quantity_units=lots * lot_sz,
                                order_type=OrderType.MARKET,
                                limit_price=None,
                                reference_mid_price=pe_ref,
                                reference_spread=pe_spr,
                            ),
                        )
                        e_intent = OrderIntent(
                            intent_id=int_id,
                            signal_id=sig_id,
                            trade_date=trade_date,
                            symbol=strategy_config.universe.symbol,
                            purpose=OrderPurpose.STRADDLE_ENTRY,
                            time_in_force=TimeInForce.DAY,
                            legs=e_legs,
                            estimated_margin_inr=margin_proj.total_required_margin_inr,
                            available_margin_inr=max(0.0, equity_net_inr),
                            max_slippage_bps=eff_cfg.max_slippage_bps,
                        )
                        signals_log.append(e_sig)
                        intents_log.append(e_intent)

                        routing = route_order_intent_pure(
                            e_intent,
                            required_span_inr=margin_proj.required_span_inr,
                            required_exposure_inr=margin_proj.required_exposure_inr,
                            max_utilization_pct=strategy_config.capital_margin.max_margin_utilization_pct,
                            margin_buffer_inr=strategy_config.capital_margin.margin_buffer_inr,
                        )
                        if routing.accepted:
                            pending_orders.append(
                                _PendingOrder(
                                    signal=e_sig,
                                    intent=e_intent,
                                    signal_date=trade_date,
                                    trade_tag="ENTRY",
                                    position_id=None,
                                )
                            )
                            day_signal_action = SignalAction.ENTER_SHORT_STRADDLE.value
                        else:
                            logger.warning(
                                "Rejected entry order %s on %s: %s",
                                int_id,
                                trade_date.isoformat(),
                                routing.status_message,
                            )
                            rejected_log.append(
                                RejectedOrderRecord(
                                    trade_date=trade_date,
                                    intent_id=int_id,
                                    signal_id=sig_id,
                                    purpose=e_intent.purpose.value,
                                    required_span_inr=routing.margin_check.required_span_inr,
                                    required_exposure_inr=routing.margin_check.required_exposure_inr,
                                    total_required_margin_inr=routing.margin_check.total_required_margin_inr,
                                    available_margin_inr=max(0.0, equity_net_inr),
                                    utilization_ratio=routing.margin_check.utilization_ratio,
                                    rejection_reason=routing.status_message,
                                )
                            )

        # ------------------------------------------------------------------
        # Step 8: Record immutable EOD state row
        # ------------------------------------------------------------------
        equity_rows.append(
            {
                "trade_date": trade_date,
                "underlying_spot": spot_today,
                "cash_inr": float(cash_inr),
                "option_mtm_inr": float(option_mtm_inr),
                "equity_net_inr": float(equity_net_inr),
                "equity_gross_inr": float(equity_gross_inr),
                "daily_option_gross_pnl_inr": float(day_option_gross_pnl_inr),
                "daily_hedge_gross_pnl_inr": float(day_hedge_gross_pnl_inr),
                "daily_gross_pnl_inr": float(day_gross_pnl_inr),
                "daily_explicit_charges_inr": float(day_charges_inr),
                "daily_slippage_inr": float(day_slippage_inr),
                "daily_total_costs_inr": float(day_charges_inr + day_slippage_inr),
                "daily_net_pnl_inr": float(day_net_pnl_inr),
                "theta_pnl_inr": attribution.theta_pnl_inr,
                "vega_pnl_inr": attribution.vega_pnl_inr,
                "option_delta_pnl_inr": attribution.option_delta_pnl_inr,
                "option_gamma_pnl_inr": attribution.option_gamma_pnl_inr,
                "hedged_delta_gamma_pnl_inr": attribution.hedged_delta_gamma_pnl_inr,
                "residual_higher_order_pnl_inr": attribution.residual_higher_order_pnl_inr,
                "has_open_position": open_position is not None or open_hedge is not None,
                "open_position_id": (
                    open_position.position_id if open_position is not None else None
                ),
                "hedge_signed_lots": open_hedge.signed_lots if open_hedge is not None else 0,
                "net_delta_lots": float(curr_hedge_eval.net_delta_lots),
                "portfolio_gamma_units": float(curr_greeks.gamma_units),
                "portfolio_theta_per_day_inr": float(curr_greeks.theta_per_day_inr),
                "portfolio_vega_inr": float(curr_greeks.vega_inr),
                "required_span_inr": float(curr_margin.required_span_inr),
                "required_exposure_inr": float(curr_margin.required_exposure_inr),
                "total_required_margin_inr": float(curr_margin.total_required_margin_inr),
                "margin_utilization_pct": float(curr_margin.utilization_ratio * 100.0),
                "margin_approved": bool(curr_margin.approved),
                "signal_action": day_signal_action,
                "entry_skip_reason": day_skip_reason if day_skip_reason else None,
                "exit_reason": day_exit_reason if day_exit_reason else None,
            }
        )

        prev_equity_inr = equity_net_inr
        prev_trade_date = trade_date

    # Include any still-open trade in trade_log with is_closed=False so trade sums conserve PnL
    all_trade_records = list(closed_trades)
    if active_trade is not None:
        total_costs_open = active_trade.explicit_charges_inr + active_trade.slippage_inr
        net_open = (
            active_trade.gross_option_pnl_inr
            + active_trade.gross_hedge_pnl_inr
            - total_costs_open
        )
        all_trade_records.append(
            ClosedTradeSummary(
                position_id=active_trade.position_id,
                structure_type=active_trade.structure_type,
                entry_signal_date=active_trade.entry_signal_date,
                entry_date=active_trade.entry_date,
                exit_date=None,
                exit_reason="OPEN_END_OF_SAMPLE",
                target_expiry=active_trade.target_expiry,
                atm_strike=active_trade.atm_strike,
                lots=active_trade.lots,
                lot_size=active_trade.lot_size,
                initial_credit_ref_inr=active_trade.initial_credit_ref_inr,
                initial_credit_exec_inr=active_trade.initial_credit_exec_inr,
                gross_option_pnl_inr=active_trade.gross_option_pnl_inr,
                gross_hedge_pnl_inr=active_trade.gross_hedge_pnl_inr,
                explicit_charges_inr=active_trade.explicit_charges_inr,
                slippage_inr=active_trade.slippage_inr,
                total_costs_inr=total_costs_open,
                net_pnl_inr=net_open,
                holding_trading_days=active_trade.holding_trading_days,
                hedge_rebalance_count=active_trade.hedge_rebalance_count,
                is_closed=False,
            )
        )

    equity_df = pl.DataFrame(
        equity_rows,
        schema={
            "trade_date": pl.Date(),
            "underlying_spot": pl.Float64(),
            "cash_inr": pl.Float64(),
            "option_mtm_inr": pl.Float64(),
            "equity_net_inr": pl.Float64(),
            "equity_gross_inr": pl.Float64(),
            "daily_option_gross_pnl_inr": pl.Float64(),
            "daily_hedge_gross_pnl_inr": pl.Float64(),
            "daily_gross_pnl_inr": pl.Float64(),
            "daily_explicit_charges_inr": pl.Float64(),
            "daily_slippage_inr": pl.Float64(),
            "daily_total_costs_inr": pl.Float64(),
            "daily_net_pnl_inr": pl.Float64(),
            "theta_pnl_inr": pl.Float64(),
            "vega_pnl_inr": pl.Float64(),
            "option_delta_pnl_inr": pl.Float64(),
            "option_gamma_pnl_inr": pl.Float64(),
            "hedged_delta_gamma_pnl_inr": pl.Float64(),
            "residual_higher_order_pnl_inr": pl.Float64(),
            "has_open_position": pl.Boolean(),
            "open_position_id": pl.String(),
            "hedge_signed_lots": pl.Int32(),
            "net_delta_lots": pl.Float64(),
            "portfolio_gamma_units": pl.Float64(),
            "portfolio_theta_per_day_inr": pl.Float64(),
            "portfolio_vega_inr": pl.Float64(),
            "required_span_inr": pl.Float64(),
            "required_exposure_inr": pl.Float64(),
            "total_required_margin_inr": pl.Float64(),
            "margin_utilization_pct": pl.Float64(),
            "margin_approved": pl.Boolean(),
            "signal_action": pl.String(),
            "entry_skip_reason": pl.String(),
            "exit_reason": pl.String(),
        },
    )

    trade_log_df = _trades_to_polars(all_trade_records)
    cost_breakdown_df = _fills_to_polars(fills_log)
    rejected_df = _rejected_records_to_polars(rejected_log)

    closed_only = [t for t in all_trade_records if t.is_closed]
    trade_gross_pnls = np.array(
        [t.gross_option_pnl_inr + t.gross_hedge_pnl_inr for t in closed_only],
        dtype=np.float64,
    )
    trade_net_pnls = np.array([t.net_pnl_inr for t in closed_only], dtype=np.float64)

    metrics = evaluate_backtest_metrics_pure(
        starting_capital_inr=starting_cap,
        daily_gross_pnl_inr=equity_df.get_column("daily_gross_pnl_inr").to_numpy(),
        daily_net_pnl_inr=equity_df.get_column("daily_net_pnl_inr").to_numpy(),
        daily_explicit_charges_inr=equity_df.get_column("daily_explicit_charges_inr").to_numpy(),
        daily_slippage_inr=equity_df.get_column("daily_slippage_inr").to_numpy(),
        has_open_position_mask=equity_df.get_column("has_open_position").to_numpy(),
        required_margin_inr=equity_df.get_column("total_required_margin_inr").to_numpy(),
        trade_gross_pnls_inr=trade_gross_pnls,
        trade_net_pnls_inr=trade_net_pnls,
        risk_free_rate_annual=0.0,
        excess_risk_free_rate_annual=strategy_config.pricing.risk_free_rate,
        trading_days_per_year=strategy_config.pricing.trading_days_per_year,
    )

    return BacktestResult(
        equity_curve=equity_df,
        trade_log=trade_log_df,
        cost_breakdown=cost_breakdown_df,
        signals=tuple(signals_log),
        order_intents=tuple(intents_log),
        rejected_orders=rejected_df,
        margin_shortfalls=tuple(shortfalls_log),
        metrics=metrics,
        is_synthetic_data=is_synthetic_data,
        seed=eff_seed,
    )
