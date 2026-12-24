"""Pass 4 tests for costs, margin, hedging, expiry, attribution, metrics, and EOD engine."""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from core.contracts.execution import CostConfig, OrderLegIntent, OrderSide
from core.contracts.market_data import (
    DERIVATIVE_TICK_POLARS_SCHEMA,
    ExpiryType,
    InstrumentType,
    OptionType,
    SyntheticDataWarning,
    validate_eod_chain_frame,
)
from core.contracts.models import StrategyConfig
from ml.data_processing.chain_features import (
    build_daily_features_with_report,
    enrich_chain_with_black76,
)
from ml.data_processing.service import DataProcessingService
from ml.data_processing.synthetic_loading.synthetic import SyntheticDataLoader
from ml.evaluation.backtest import (
    BacktestRunConfig,
    DefaultEodFillProvider,
    ExecutionChannel,
    ExecutionTimingError,
    FillPriceMode,
    FillQuote,
    FuturesExpiryAction,
    MarginShortfallRule,
    adjust_expiry_date_for_holidays,
    classify_expiry_type,
    compute_brokerage_pure,
    compute_cagr_pure,
    compute_calmar_ratio_pure,
    compute_fill_cost_pure,
    compute_fill_costs_for_date,
    compute_max_drawdown_pure,
    compute_sharpe_ratio_pure,
    compute_slippage_per_unit_pure,
    compute_sortino_ratio_pure,
    compute_trade_metrics_pure,
    plan_futures_expiry_action,
    run_eod_backtest,
    validate_fill_causality_pure,
)
from ml.evaluation.backtest.config import load_cost_config, resolve_cost_schedule
from ml.evaluation.backtest.engine import resolve_bar_reference_price
from ml.evaluation.backtest.portfolio.positions import (
    FuturesHedgeLegPosition,
    MultiLegPosition,
    PositionStructureType,
)
from ml.evaluation.pipelines.backtest_runner import run_backtest_pipeline
from ml.training.config import load_strategy_config
from ml.training.evaluate import run_purged_walk_forward_rv
from ml.training.realized_vol import (
    RvEstimatorKind,
    extract_near_futures_ohlc,
    select_daily_rv_estimator,
)
from ml.training.walk_forward import PurgedWalkForwardConfig

_PRICING = DataProcessingService()


def _make_option_and_futures_day_rows(
    *,
    trade_date: date,
    expiry_date: date,
    spot: float,
    fut_close: float,
    ce_close: float,
    pe_close: float,
    strike: float = 24000.0,
    opt_spread: float = 2.0,
    fut_spread: float = 4.0,
    lot_size: int = 75,
    expiry_type: ExpiryType = ExpiryType.MONTHLY,
) -> list[dict[str, object]]:
    """Build deterministic EOD FUTIDX + ATM CE + ATM PE rows matching schema invariants."""
    dte = (expiry_date - trade_date).days
    exp_tag = expiry_date.strftime("%Y%m%d")
    fut_bid = max(0.0, fut_close - 0.5 * fut_spread)
    fut_ask = max(fut_bid, fut_close + 0.5 * fut_spread)
    ce_bid = max(0.0, ce_close - 0.5 * opt_spread)
    ce_ask = max(ce_bid, ce_close + 0.5 * opt_spread)
    pe_bid = max(0.0, pe_close - 0.5 * opt_spread)
    pe_ask = max(pe_bid, pe_close + 0.5 * opt_spread)

    return [
        {
            "trade_date": trade_date,
            "symbol": "NIFTY",
            "contract_symbol": f"NIFTY_{exp_tag}_FUT",
            "instrument_type": InstrumentType.FUTIDX.value,
            "expiry_date": expiry_date,
            "expiry_type": expiry_type.value,
            "dte": dte,
            "strike_price": None,
            "option_type": None,
            "open": fut_close,
            "high": fut_close + 25.0,
            "low": fut_close - 25.0,
            "close": fut_close,
            "settle_price": fut_close,
            "bid": fut_bid,
            "ask": fut_ask,
            "volume_contracts": 100_000,
            "open_interest_contracts": 150_000,
            "oi_change_contracts": 1_000,
            "lot_size": lot_size,
            "turnover_inr": fut_close * 100_000 * lot_size,
            "underlying_spot": spot,
        },
        {
            "trade_date": trade_date,
            "symbol": "NIFTY",
            "contract_symbol": f"NIFTY_{exp_tag}_{round(strike)}_CE",
            "instrument_type": InstrumentType.OPTIDX.value,
            "expiry_date": expiry_date,
            "expiry_type": expiry_type.value,
            "dte": dte,
            "strike_price": float(strike),
            "option_type": OptionType.CE.value,
            "open": ce_close,
            "high": ce_close + 5.0,
            "low": max(0.0, ce_close - 5.0),
            "close": ce_close,
            "settle_price": ce_close,
            "bid": ce_bid,
            "ask": ce_ask,
            "volume_contracts": 50_000,
            "open_interest_contracts": 80_000,
            "oi_change_contracts": 500,
            "lot_size": lot_size,
            "turnover_inr": ce_close * 50_000 * lot_size,
            "underlying_spot": spot,
        },
        {
            "trade_date": trade_date,
            "symbol": "NIFTY",
            "contract_symbol": f"NIFTY_{exp_tag}_{round(strike)}_PE",
            "instrument_type": InstrumentType.OPTIDX.value,
            "expiry_date": expiry_date,
            "expiry_type": expiry_type.value,
            "dte": dte,
            "strike_price": float(strike),
            "option_type": OptionType.PE.value,
            "open": pe_close,
            "high": pe_close + 5.0,
            "low": max(0.0, pe_close - 5.0),
            "close": pe_close,
            "settle_price": pe_close,
            "bid": pe_bid,
            "ask": pe_ask,
            "volume_contracts": 50_000,
            "open_interest_contracts": 80_000,
            "oi_change_contracts": 500,
            "lot_size": lot_size,
            "turnover_inr": pe_close * 50_000 * lot_size,
            "underlying_spot": spot,
        },
    ]


def _make_daily_features_table(
    rows: list[dict[str, object]],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    features = pl.DataFrame(
        rows,
        schema={
            "trade_date": pl.Date(),
            "symbol": pl.String(),
            "underlying_spot": pl.Float64(),
            "atm_iv": pl.Float64(),
            "cm_30d_atm_iv": pl.Float64(),
            "iv_rank": pl.Float64(),
            "cm_30d_iv_rank": pl.Float64(),
            "iv_rank_is_warm": pl.Boolean(),
            "target_expiry": pl.Date(),
            "target_dte": pl.Int32(),
            "atm_strike": pl.Float64(),
        },
    )
    quality = pl.DataFrame(
        [
            {
                "trade_date": r["trade_date"],
                "symbol": r["symbol"],
                "iv_solver_failure_rate": 0.0,
                "rolling_21d_has_gap": False,
                "quality_status": "OK",
            }
            for r in rows
        ],
        schema={
            "trade_date": pl.Date(),
            "symbol": pl.String(),
            "iv_solver_failure_rate": pl.Float64(),
            "rolling_21d_has_gap": pl.Boolean(),
            "quality_status": pl.String(),
        },
    )
    forecasts = pl.DataFrame(
        [
            {
                "date": r["trade_date"],
                "rv_forecast": 0.14,
                "fold_id": 0,
            }
            for r in rows
        ],
        schema={"date": pl.Date(), "rv_forecast": pl.Float64(), "fold_id": pl.Int32()},
    )
    return features, quality, forecasts


def _zero_rate_cost_config(base: CostConfig) -> CostConfig:
    """Create a validated CostConfig with every fee rate and slippage term set to zero."""
    raw = base.model_dump(mode="python")
    for ver in raw["versions"]:
        ver["gst_rate"] = 0.0
        for sec in ("options", "futures"):
            for k in list(ver[sec].keys()):
                if k in ("brokerage", "slippage"):
                    continue
                ver[sec][k] = 0.0
            ver[sec]["brokerage"]["flat_per_order_inr"] = 0.0
            ver[sec]["brokerage"]["pct_of_turnover"] = 0.0
            ver[sec]["brokerage"]["min_per_order_inr"] = 0.0
            ver[sec]["brokerage"]["max_per_order_inr"] = 0.0
            ver[sec]["slippage"]["spread_fraction"] = 0.0
            ver[sec]["slippage"]["size_impact_coeff"] = 0.0
            ver[sec]["slippage"]["min_slippage_ticks"] = 0.0
    return CostConfig.model_validate(raw)


def _custom_strategy_config(
    base: StrategyConfig,
    *,
    starting_capital_inr: float | None = None,
    base_straddle_lots: int | None = None,
    target_entry_dte_min: int | None = None,
    target_entry_dte_max: int | None = None,
    exit_dte: int | None = None,
    profit_target_pct_of_credit: float | None = None,
    stop_loss_credit_multiple: float | None = None,
    iv_rank_entry_threshold: float | None = None,
    iv_rv_spread_entry_threshold: float | None = None,
    abs_net_delta_band_lots: float | None = None,
) -> StrategyConfig:
    raw = base.model_dump(mode="python")
    if starting_capital_inr is not None:
        raw["capital_margin"]["starting_capital_inr"] = starting_capital_inr
    if base_straddle_lots is not None:
        raw["strategy"]["base_straddle_lots"] = base_straddle_lots
    if target_entry_dte_min is not None:
        raw["strategy"]["target_entry_dte_min"] = target_entry_dte_min
    if target_entry_dte_max is not None:
        raw["strategy"]["target_entry_dte_max"] = target_entry_dte_max
    if exit_dte is not None:
        raw["exit_rules"]["exit_dte"] = exit_dte
    if profit_target_pct_of_credit is not None:
        raw["exit_rules"]["profit_target_pct_of_credit"] = profit_target_pct_of_credit
    if stop_loss_credit_multiple is not None:
        raw["exit_rules"]["stop_loss_credit_multiple"] = stop_loss_credit_multiple
    if iv_rank_entry_threshold is not None:
        raw["strategy"]["iv_rank_entry_threshold"] = iv_rank_entry_threshold
    if iv_rv_spread_entry_threshold is not None:
        raw["strategy"]["iv_rv_spread_entry_threshold"] = iv_rv_spread_entry_threshold
    if abs_net_delta_band_lots is not None:
        raw["delta_hedge"]["abs_net_delta_band_lots"] = abs_net_delta_band_lots
    return StrategyConfig.model_validate(raw)


def test_zero_costs_and_zero_slippage_net_equals_gross() -> None:
    """With zero fee rates and zero slippage, Net PnL and Net metrics equal Gross identically."""
    base_strat = load_strategy_config()
    strat_cfg = _custom_strategy_config(
        base_strat,
        target_entry_dte_min=2,
        target_entry_dte_max=10,
        exit_dte=0,
        stop_loss_credit_multiple=20.0,
        profit_target_pct_of_credit=0.95,
        abs_net_delta_band_lots=0.10,
    )
    zero_cost_cfg = _zero_rate_cost_config(load_cost_config(warn_on_placeholder=False))

    d0 = date(2024, 6, 24)
    d1 = date(2024, 6, 25)
    d2 = date(2024, 6, 26)
    expiry = date(2024, 6, 27)

    raw_rows = (
        _make_option_and_futures_day_rows(
            trade_date=d0,
            expiry_date=expiry,
            spot=24000.0,
            fut_close=24010.0,
            ce_close=150.0,
            pe_close=140.0,
        )
        + _make_option_and_futures_day_rows(
            trade_date=d1,
            expiry_date=expiry,
            spot=24300.0,
            fut_close=24305.0,
            ce_close=340.0,
            pe_close=40.0,
        )
        + _make_option_and_futures_day_rows(
            trade_date=d2,
            expiry_date=expiry,
            spot=24400.0,
            fut_close=24402.0,
            ce_close=420.0,
            pe_close=20.0,
        )
        + _make_option_and_futures_day_rows(
            trade_date=expiry,
            expiry_date=expiry,
            spot=24500.0,
            fut_close=24500.0,
            ce_close=500.0,
            pe_close=0.0,
        )
    )
    chain_df = validate_eod_chain_frame(
        pl.DataFrame(raw_rows, schema=DERIVATIVE_TICK_POLARS_SCHEMA)
    )
    feats, qual, fcsts = _make_daily_features_table(
        [
            {
                "trade_date": td,
                "symbol": "NIFTY",
                "underlying_spot": sp,
                "atm_iv": 0.25,
                "cm_30d_atm_iv": 0.25,
                "iv_rank": 85.0,
                "cm_30d_iv_rank": 85.0,
                "iv_rank_is_warm": True,
                "target_expiry": expiry,
                "target_dte": (expiry - td).days,
                "atm_strike": 24000.0,
            }
            for td, sp in [(d0, 24000.0), (d1, 24300.0), (d2, 24400.0), (expiry, 24500.0)]
        ]
    )

    res = run_eod_backtest(
        chain_df=chain_df,
        daily_features_df=feats,
        oos_forecasts_df=fcsts,
        strategy_config=strat_cfg,
        cost_config=zero_cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=qual,
        run_config=BacktestRunConfig(apply_costs=True, apply_slippage=True),
    )
    eq = res.equity_curve
    assert res.cost_breakdown.height >= 4  # Entry CE/PE, >=1 hedge, expiry settlements
    assert np.allclose(eq["daily_total_costs_inr"].to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(
        eq["daily_net_pnl_inr"].to_numpy(), eq["daily_gross_pnl_inr"].to_numpy(), atol=1e-10
    )
    assert np.allclose(
        eq["equity_net_inr"].to_numpy(), eq["equity_gross_inr"].to_numpy(), atol=1e-10
    )
    assert math.isclose(
        res.metrics.net.total_pnl_inr, res.metrics.gross.total_pnl_inr, rel_tol=0.0, abs_tol=1e-10
    )
    assert math.isclose(
        res.metrics.net.sharpe_ratio, res.metrics.gross.sharpe_ratio, rel_tol=0.0, abs_tol=1e-10
    )


def test_hand_computed_single_trade_with_hedge_expiry_and_itemized_costs() -> None:
    """Exact rupee verification of entry (t+1), one hedge (t+2), and expiry settlement (t+4)."""
    base_strat = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    strat_cfg = _custom_strategy_config(
        base_strat,
        target_entry_dte_min=2,
        target_entry_dte_max=10,
        exit_dte=0,
        profit_target_pct_of_credit=0.95,
        stop_loss_credit_multiple=20.0,
        abs_net_delta_band_lots=0.10,
    )

    # Active expiry Thursday 2024-06-27 (in v1-placeholder-regime-a schedule)
    expiry = date(2024, 6, 27)
    lot_size = 75
    tick_size = strat_cfg.universe.tick_size

    days = [
        (date(2024, 6, 21), 24000.0, 24010.0, 150.0, 150.0),  # d0: signal fires at close
        (date(2024, 6, 24), 24350.0, 24355.0, 390.0, 25.0),   # d1: entry + hedge signal
        (date(2024, 6, 25), 24350.0, 24350.0, 385.0, 22.0),   # d2: +1 FUT fill @ 24350
        (date(2024, 6, 26), 24400.0, 24400.0, 420.0, 12.0),   # d3: hold within band
        (expiry, 24500.0, 24500.0, 500.0, 0.0),               # d4: cash settlement @ 24500
    ]
    raw_rows: list[dict[str, object]] = []
    feat_rows: list[dict[str, object]] = []
    for idx, (td, sp, fut_px, ce_px, pe_px) in enumerate(days):
        raw_rows.extend(
            _make_option_and_futures_day_rows(
                trade_date=td,
                expiry_date=expiry,
                spot=sp,
                fut_close=fut_px,
                ce_close=ce_px,
                pe_close=pe_px,
                strike=24000.0,
                opt_spread=2.0,
                fut_spread=4.0,
                lot_size=lot_size,
            )
        )
        feat_rows.append(
            {
                "trade_date": td,
                "symbol": "NIFTY",
                "underlying_spot": sp,
                "atm_iv": 0.25 if idx == 0 else 0.16,
                "cm_30d_atm_iv": 0.25,
                "iv_rank": 85.0 if idx == 0 else 50.0,
                "cm_30d_iv_rank": 85.0,
                "iv_rank_is_warm": True,
                "target_expiry": expiry,
                "target_dte": (expiry - td).days,
                "atm_strike": 24000.0,
            }
        )

    chain_df = validate_eod_chain_frame(
        pl.DataFrame(raw_rows, schema=DERIVATIVE_TICK_POLARS_SCHEMA)
    )
    feats, qual, fcsts = _make_daily_features_table(feat_rows)

    res = run_eod_backtest(
        chain_df=chain_df,
        daily_features_df=feats,
        oos_forecasts_df=fcsts,
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=qual,
    )

    assert res.trade_log.height == 1
    trade = res.trade_log.row(0, named=True)
    assert trade["exit_reason"] == "EXPIRY_SETTLEMENT"
    assert trade["hedge_rebalance_count"] == 1

    # Hand calculations:
    # 1) Entry on d1 (2024-06-24): SELL 1 lot CE @ 390.0 (spread 2.0) and SELL 1 lot PE @ 25.0
    ce_entry_bd = compute_fill_costs_for_date(
        cost_config=cost_cfg,
        contract_symbol="NIFTY_20240627_24000_CE",
        instrument_type=InstrumentType.OPTIDX,
        side=OrderSide.SELL,
        trade_date=date(2024, 6, 24),
        quantity_lots=1,
        lot_size=lot_size,
        reference_price=390.0,
        bid_ask_spread=2.0,
        tick_size=tick_size,
    )
    pe_entry_bd = compute_fill_costs_for_date(
        cost_config=cost_cfg,
        contract_symbol="NIFTY_20240627_24000_PE",
        instrument_type=InstrumentType.OPTIDX,
        side=OrderSide.SELL,
        trade_date=date(2024, 6, 24),
        quantity_lots=1,
        lot_size=lot_size,
        reference_price=25.0,
        bid_ask_spread=2.0,
        tick_size=tick_size,
    )
    # 2) Hedge BUY 1 lot FUT on d2 (2024-06-25) @ 24350.0 (spread 4.0)
    fut_hedge_bd = compute_fill_costs_for_date(
        cost_config=cost_cfg,
        contract_symbol="NIFTY_20240627_FUT",
        instrument_type=InstrumentType.FUTIDX,
        side=OrderSide.BUY,
        trade_date=date(2024, 6, 25),
        quantity_lots=1,
        lot_size=lot_size,
        reference_price=24350.0,
        bid_ask_spread=4.0,
        tick_size=tick_size,
    )
    # 3) Cash settlement on d4 (2024-06-27) @ spot=24500.0
    hand_initial_credit_ref = (390.0 + 25.0) * 75  # 31,125.0 INR
    hand_gross_option_pnl = hand_initial_credit_ref - (500.0 + 0.0) * 75  # -6,375.0 INR
    hand_gross_hedge_pnl = (24500.0 - 24350.0) * 75  # +11,250.0 INR
    hand_charges = (
        ce_entry_bd.total_charges_inr
        + pe_entry_bd.total_charges_inr
        + fut_hedge_bd.total_charges_inr
    )
    hand_slippage = (
        ce_entry_bd.slippage_inr + pe_entry_bd.slippage_inr + fut_hedge_bd.slippage_inr
    )
    hand_net_pnl = hand_gross_option_pnl + hand_gross_hedge_pnl - hand_charges - hand_slippage

    assert math.isclose(trade["initial_credit_ref_inr"], hand_initial_credit_ref, abs_tol=1e-6)
    assert math.isclose(trade["gross_option_pnl_inr"], hand_gross_option_pnl, abs_tol=1e-6)
    assert math.isclose(trade["gross_hedge_pnl_inr"], hand_gross_hedge_pnl, abs_tol=1e-6)
    assert math.isclose(trade["explicit_charges_inr"], hand_charges, abs_tol=1e-6)
    assert math.isclose(trade["slippage_inr"], hand_slippage, abs_tol=1e-6)
    assert math.isclose(trade["net_pnl_inr"], hand_net_pnl, abs_tol=1e-6)
    assert math.isclose(
        res.metrics.net.ending_equity_inr,
        strat_cfg.capital_margin.starting_capital_inr + hand_net_pnl,
        abs_tol=1e-6,
    )

    # Verify itemized fill costs row by row against independent cost calls
    fills = res.cost_breakdown
    assert math.isclose(fills["brokerage_inr"][0], ce_entry_bd.brokerage_inr, abs_tol=1e-9)
    assert math.isclose(fills["stt_inr"][0], ce_entry_bd.stt_inr, abs_tol=1e-9)
    assert math.isclose(fills["exchange_txn_inr"][0], ce_entry_bd.exchange_txn_inr, abs_tol=1e-9)
    assert math.isclose(fills["sebi_turnover_inr"][0], ce_entry_bd.sebi_turnover_inr, abs_tol=1e-9)
    assert math.isclose(fills["stamp_duty_inr"][2], fut_hedge_bd.stamp_duty_inr, abs_tol=1e-9)
    assert math.isclose(fills["gst_inr"][2], fut_hedge_bd.gst_inr, abs_tol=1e-9)


def test_cash_and_pnl_conservation_across_multi_trade_run() -> None:
    """Verify exact daily & cumulative equity conservation and determinism on 504 synthetic days."""
    strat_cfg = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    loader = SyntheticDataLoader(strat_cfg)
    avail_start, avail_end = loader.available_date_range()

    raw_chain = loader.load_eod_chain(avail_start, avail_end)
    enriched = enrich_chain_with_black76(raw_chain, strat_cfg)
    daily_feats, quality_df = build_daily_features_with_report(enriched, strat_cfg)

    fut_ohlc = extract_near_futures_ohlc(raw_chain)
    gk_daily = select_daily_rv_estimator(
        open_px=fut_ohlc.get_column("open").to_numpy(),
        high_px=fut_ohlc.get_column("high").to_numpy(),
        low_px=fut_ohlc.get_column("low").to_numpy(),
        close_px=fut_ohlc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=strat_cfg.pricing.trading_days_per_year,
    )
    wf_cfg = PurgedWalkForwardConfig.from_strategy_config(strat_cfg, horizon_days=21)
    wf_out = run_purged_walk_forward_rv(
        dates=fut_ohlc.get_column("trade_date").to_list(),
        daily_rv=gk_daily,
        wf_config=wf_cfg,
        allow_partial_final_test=True,
    )

    with pytest.warns(SyntheticDataWarning, match="NOT evidence of edge"):
        res1 = run_eod_backtest(
            chain_df=enriched,
            daily_features_df=daily_feats,
            oos_forecasts_df=wf_out.oos_forecast_table,
            strategy_config=strat_cfg,
            cost_config=cost_cfg,
            pricing_kernel=_PRICING,
            quality_report_df=quality_df,
            is_synthetic_data=True,
        )
    res2 = run_eod_backtest(
        chain_df=enriched,
        daily_features_df=daily_feats,
        oos_forecasts_df=wf_out.oos_forecast_table,
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=quality_df,
        is_synthetic_data=False,
    )

    eq = res1.equity_curve
    assert eq.height == strat_cfg.synthetic.num_trading_days
    assert res1.trade_log.height >= 1

    # Determinism check
    assert np.allclose(
        eq["equity_net_inr"].to_numpy(), res2.equity_curve["equity_net_inr"].to_numpy()
    )
    assert res1.trade_log.equals(res2.trade_log)

    # Cash & equity conservation on every single day:
    # equity_net[t] - equity_net[t-1] == option_gross_pnl[t] + hedge_gross_pnl[t] - total_costs[t]
    starting_cap = strat_cfg.capital_margin.starting_capital_inr
    eq_net = eq["equity_net_inr"].to_numpy()
    prev_eq = np.concatenate([[starting_cap], eq_net[:-1]])
    eq_change = eq_net - prev_eq
    opt_pnl = eq["daily_option_gross_pnl_inr"].to_numpy()
    hedge_pnl = eq["daily_hedge_gross_pnl_inr"].to_numpy()
    costs = eq["daily_total_costs_inr"].to_numpy()
    net_pnl = eq["daily_net_pnl_inr"].to_numpy()

    assert np.allclose(eq_change, net_pnl, atol=1e-6)
    assert np.allclose(net_pnl, opt_pnl + hedge_pnl - costs, atol=1e-6)

    # Daily Greeks + hedged delta/gamma + residual + hedge reconstruction tie-out
    reconstructed_gross = (
        eq["theta_pnl_inr"].to_numpy()
        + eq["vega_pnl_inr"].to_numpy()
        + eq["hedged_delta_gamma_pnl_inr"].to_numpy()
        + eq["residual_higher_order_pnl_inr"].to_numpy()
    )
    assert np.allclose(reconstructed_gross, eq["daily_gross_pnl_inr"].to_numpy(), atol=1e-6)

    # Trade log conservation: sum of all trade net PnLs == cumulative equity net change
    assert math.isclose(
        float(res1.trade_log["net_pnl_inr"].sum()),
        float(eq_net[-1] - starting_cap),
        abs_tol=1e-6,
    )


def test_no_signal_run_gives_flat_equity_curve(caplog: pytest.LogCaptureFixture) -> None:
    """When entry thresholds are never met, equity stays strictly flat and skip reasons log."""
    base_strat = load_strategy_config()
    strat_cfg = _custom_strategy_config(base_strat, iv_rank_entry_threshold=100.0)
    cost_cfg = load_cost_config(warn_on_placeholder=False)

    d0 = date(2024, 6, 24)
    d1 = date(2024, 6, 25)
    expiry = date(2024, 6, 27)
    chain_df = validate_eod_chain_frame(
        pl.DataFrame(
            _make_option_and_futures_day_rows(
                trade_date=d0,
                expiry_date=expiry,
                spot=24000.0,
                fut_close=24010.0,
                ce_close=150.0,
                pe_close=150.0,
            )
            + _make_option_and_futures_day_rows(
                trade_date=d1,
                expiry_date=expiry,
                spot=24100.0,
                fut_close=24110.0,
                ce_close=180.0,
                pe_close=110.0,
            ),
            schema=DERIVATIVE_TICK_POLARS_SCHEMA,
        )
    )
    feats, _, fcsts = _make_daily_features_table(
        [
            {
                "trade_date": td,
                "symbol": "NIFTY",
                "underlying_spot": sp,
                "atm_iv": 0.25,
                "cm_30d_atm_iv": 0.25,
                "iv_rank": 90.0,
                "cm_30d_iv_rank": 90.0,
                "iv_rank_is_warm": True,
                "target_expiry": expiry,
                "target_dte": (expiry - td).days,
                "atm_strike": 24000.0,
            }
            for td, sp in [(d0, 24000.0), (d1, 24100.0)]
        ]
    )
    # Deliberately mark one day DEGRADED in quality report to assert skip logging
    qual = pl.DataFrame(
        [
            {
                "trade_date": d0,
                "symbol": "NIFTY",
                "iv_solver_failure_rate": 0.50,
                "rolling_21d_has_gap": False,
                "quality_status": "DEGRADED",
            },
            {
                "trade_date": d1,
                "symbol": "NIFTY",
                "iv_solver_failure_rate": 0.0,
                "rolling_21d_has_gap": False,
                "quality_status": "OK",
            },
        ]
    )

    with caplog.at_level(logging.INFO):
        res = run_eod_backtest(
            chain_df=chain_df,
            daily_features_df=feats,
            oos_forecasts_df=fcsts,
            strategy_config=strat_cfg,
            cost_config=cost_cfg,
            pricing_kernel=_PRICING,
            quality_report_df=qual,
        )

    assert "low_quality_features" in caplog.text
    assert res.trade_log.height == 0
    assert res.cost_breakdown.height == 0
    assert np.allclose(
        res.equity_curve["equity_net_inr"].to_numpy(),
        strat_cfg.capital_margin.starting_capital_inr,
    )
    assert res.metrics.net.sharpe_ratio == 0.0
    assert res.metrics.net.max_drawdown_pct == 0.0
    assert res.metrics.net.calmar_ratio == 0.0
    assert res.metrics.exposure.time_in_market_pct == 0.0


def test_fills_never_use_same_day_or_future_data() -> None:
    """Reject same-day fills, future-dated quotes, and future-priced fills."""
    # 1) Direct causality validator catches same-day fill (execution_date == signal_date)
    with pytest.raises(ExecutionTimingError, match="Same-day or backward fill prohibited"):
        validate_fill_causality_pure(
            signal_date=date(2024, 6, 24),
            execution_date=date(2024, 6, 24),
            quote_date=date(2024, 6, 24),
        )

    # Setup 3-day chain where signal fires on d0 -> should fill on d1, NOT d0 or d2
    base_strat = load_strategy_config()
    strat_cfg = _custom_strategy_config(
        base_strat, target_entry_dte_min=2, target_entry_dte_max=10, exit_dte=0
    )
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    d0 = date(2024, 6, 24)
    d1 = date(2024, 6, 25)
    d2 = date(2024, 6, 26)
    expiry = date(2024, 6, 27)
    chain_df = validate_eod_chain_frame(
        pl.DataFrame(
            _make_option_and_futures_day_rows(
                trade_date=d0,
                expiry_date=expiry,
                spot=24000.0,
                fut_close=24010.0,
                ce_close=150.0,
                pe_close=150.0,
            )
            + _make_option_and_futures_day_rows(
                trade_date=d1,
                expiry_date=expiry,
                spot=24100.0,
                fut_close=24110.0,
                ce_close=185.0,
                pe_close=115.0,
            )
            + _make_option_and_futures_day_rows(
                trade_date=d2,
                expiry_date=expiry,
                spot=24250.0,
                fut_close=24255.0,
                ce_close=270.0,
                pe_close=60.0,
            ),
            schema=DERIVATIVE_TICK_POLARS_SCHEMA,
        )
    )
    feats, qual, fcsts = _make_daily_features_table(
        [
            {
                "trade_date": td,
                "symbol": "NIFTY",
                "underlying_spot": sp,
                "atm_iv": 0.25,
                "cm_30d_atm_iv": 0.25,
                "iv_rank": 90.0,
                "cm_30d_iv_rank": 90.0,
                "iv_rank_is_warm": True,
                "target_expiry": expiry,
                "target_dte": (expiry - td).days,
                "atm_strike": 24000.0,
            }
            for td, sp in [(d0, 24000.0), (d1, 24100.0), (d2, 24250.0)]
        ]
    )

    # Normal run executes on d1 with d1 prices
    clean_res = run_eod_backtest(
        chain_df=chain_df,
        daily_features_df=feats,
        oos_forecasts_df=fcsts,
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=qual,
    )
    assert all(
        row["fill_date"] > row["signal_date"] and row["quote_date"] == row["fill_date"]
        for row in clean_res.cost_breakdown.iter_rows(named=True)
    )

    # 2) Inject future-dated quote via FillProvider
    class _FutureDateProvider(DefaultEodFillProvider):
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
            q = super().get_fill_quote(
                leg=leg,
                signal_date=signal_date,
                execution_date=execution_date,
                day_chain=day_chain,
                fill_price_mode=fill_price_mode,
                tick_size=tick_size,
            )
            if q is None:
                return None
            return FillQuote(
                contract_symbol=q.contract_symbol,
                quote_date=execution_date + timedelta(days=1),
                reference_price=q.reference_price,
                bid_ask_spread=q.bid_ask_spread,
                tick_size=q.tick_size,
                lot_size=q.lot_size,
            )

    with pytest.raises(ExecutionTimingError, match="Lookahead/stale quote leak detected"):
        run_eod_backtest(
            chain_df=chain_df,
            daily_features_df=feats,
            oos_forecasts_df=fcsts,
            strategy_config=strat_cfg,
            cost_config=cost_cfg,
            pricing_kernel=_PRICING,
            quality_report_df=qual,
            fill_provider=_FutureDateProvider(),
        )

    # 3) Sneaky provider returns day d2's future price while pretending quote_date == d1
    class _FuturePriceSpoofProvider(DefaultEodFillProvider):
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
            q = super().get_fill_quote(
                leg=leg,
                signal_date=signal_date,
                execution_date=execution_date,
                day_chain=day_chain,
                fill_price_mode=fill_price_mode,
                tick_size=tick_size,
            )
            if q is None:
                return None
            return FillQuote(
                contract_symbol=q.contract_symbol,
                quote_date=execution_date,
                reference_price=270.0,  # future d2 settle price injected into d1
                bid_ask_spread=q.bid_ask_spread,
                tick_size=q.tick_size,
                lot_size=q.lot_size,
            )

    with pytest.raises(ExecutionTimingError, match="potential future-priced fill leak"):
        run_eod_backtest(
            chain_df=chain_df,
            daily_features_df=feats,
            oos_forecasts_df=fcsts,
            strategy_config=strat_cfg,
            cost_config=cost_cfg,
            pricing_kernel=_PRICING,
            quality_report_df=qual,
            fill_provider=_FuturePriceSpoofProvider(),
        )


def test_margin_breach_entry_rejected_and_shortfall_force_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Oversized entry is rejected; open-position margin shortfall triggers force-close."""
    base_strat = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)

    d0 = date(2024, 6, 24)
    d1 = date(2024, 6, 25)
    d2 = date(2024, 6, 26)
    d3 = date(2024, 6, 27)
    expiry = date(2024, 7, 25)
    chain_df = validate_eod_chain_frame(
        pl.DataFrame(
            _make_option_and_futures_day_rows(
                trade_date=d0,
                expiry_date=expiry,
                spot=24000.0,
                fut_close=24020.0,
                ce_close=280.0,
                pe_close=270.0,
            )
            + _make_option_and_futures_day_rows(
                trade_date=d1,
                expiry_date=expiry,
                spot=24050.0,
                fut_close=24070.0,
                ce_close=290.0,
                pe_close=250.0,
            )
            + _make_option_and_futures_day_rows(
                trade_date=d2,
                expiry_date=expiry,
                spot=27000.0,
                fut_close=27010.0,
                ce_close=3100.0,
                pe_close=15.0,
            )
            + _make_option_and_futures_day_rows(
                trade_date=d3,
                expiry_date=expiry,
                spot=27100.0,
                fut_close=27110.0,
                ce_close=3200.0,
                pe_close=12.0,
            ),
            schema=DERIVATIVE_TICK_POLARS_SCHEMA,
        )
    )
    feats, qual, fcsts = _make_daily_features_table(
        [
            {
                "trade_date": td,
                "symbol": "NIFTY",
                "underlying_spot": sp,
                "atm_iv": 0.25,
                "cm_30d_atm_iv": 0.25,
                "iv_rank": 90.0,
                "cm_30d_iv_rank": 90.0,
                "iv_rank_is_warm": True,
                "target_expiry": expiry,
                "target_dte": (expiry - td).days,
                "atm_strike": 24000.0,
            }
            for td, sp in [(d0, 24000.0), (d1, 24050.0), (d2, 27000.0), (d3, 27100.0)]
        ]
    )

    # Part A: 10 lots breaches 25L usable margin -> rejected cleanly
    oversized_cfg = _custom_strategy_config(
        base_strat,
        base_straddle_lots=10,
        target_entry_dte_min=25,
        target_entry_dte_max=45,
        exit_dte=20,
    )
    with caplog.at_level(logging.WARNING):
        res_rej = run_eod_backtest(
            chain_df=chain_df,
            daily_features_df=feats,
            oos_forecasts_df=fcsts,
            strategy_config=oversized_cfg,
            cost_config=cost_cfg,
            pricing_kernel=_PRICING,
            quality_report_df=qual,
        )
    assert res_rej.rejected_orders.height > 0
    assert res_rej.trade_log.height == 0
    assert "Rejected entry order" in caplog.text

    # Part B: 1 lot enters on d1 with INR 6.5L capital; d2 shock triggers shortfall close
    tight_cap_cfg = _custom_strategy_config(
        base_strat,
        starting_capital_inr=650_000.0,
        base_straddle_lots=1,
        target_entry_dte_min=25,
        target_entry_dte_max=45,
        exit_dte=10,
        stop_loss_credit_multiple=50.0,  # let margin shortfall rule trigger first
        abs_net_delta_band_lots=10.0,
    )
    res_shortfall = run_eod_backtest(
        chain_df=chain_df,
        daily_features_df=feats,
        oos_forecasts_df=fcsts,
        strategy_config=tight_cap_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=qual,
        run_config=BacktestRunConfig(margin_shortfall_rule=MarginShortfallRule.FORCE_CLOSE_ALL),
    )
    assert len(res_shortfall.margin_shortfalls) >= 1
    assert res_shortfall.trade_log.height == 1
    assert res_shortfall.trade_log["exit_reason"][0] == "EXIT_MARGIN_SHORTFALL"
    assert res_shortfall.trade_log["exit_date"][0] == d3


def test_metrics_against_known_arrays() -> None:
    """Validate pure metrics functions against closed-form known arrays."""
    # 1) Constant zero returns
    zeros = np.zeros(100, dtype=np.float64)
    assert compute_sharpe_ratio_pure(zeros) == 0.0
    assert compute_sortino_ratio_pure(zeros) == 0.0
    assert compute_cagr_pure(zeros) == 0.0

    # 2) Known varying positive returns for exact Sharpe / Sortino
    r = np.array([0.01, 0.02, -0.01, 0.03, 0.00], dtype=np.float64)
    expected_sharpe = math.sqrt(252.0) * float(np.mean(r)) / float(np.std(r, ddof=1))
    expected_down_dev = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    expected_sortino = math.sqrt(252.0) * float(np.mean(r)) / expected_down_dev
    assert math.isclose(compute_sharpe_ratio_pure(r), expected_sharpe, rel_tol=1e-12)
    assert math.isclose(compute_sortino_ratio_pure(r), expected_sortino, rel_tol=1e-12)

    # 3) Known equity curve drawdown: peak 120 -> trough 90 = 25% max drawdown, duration 2
    eq = np.array([100.0, 120.0, 90.0, 96.0, 125.0], dtype=np.float64)
    max_dd, peak_i, trough_i, dur = compute_max_drawdown_pure(eq)
    assert math.isclose(max_dd, 0.25, abs_tol=1e-12)
    assert peak_i == 1
    assert trough_i == 2
    assert dur == 2

    ret_eq = eq[1:] / eq[:-1] - 1.0
    expected_cagr = (125.0 / 100.0) ** (252.0 / 4.0) - 1.0
    assert math.isclose(compute_cagr_pure(ret_eq), expected_cagr, rel_tol=1e-12)
    assert math.isclose(compute_calmar_ratio_pure(ret_eq, eq), expected_cagr / 0.25, rel_tol=1e-12)

    # 4) Trade metrics: win_rate = 0.50, profit_factor = 3000 / 1500 = 2.0
    tm = compute_trade_metrics_pure(np.array([1000.0, 2000.0, -500.0, -1000.0]))
    assert tm.num_trades == 4
    assert math.isclose(tm.win_rate, 0.50, abs_tol=1e-12)
    assert math.isclose(tm.profit_factor, 2.0, abs_tol=1e-12)
    assert math.isclose(tm.avg_win_inr, 1500.0, abs_tol=1e-12)
    assert math.isclose(tm.avg_loss_inr, -750.0, abs_tol=1e-12)


def test_expiry_holidays_and_futures_roll_logic() -> None:
    """Verify NSE holiday adjustment, expiry classification, and cross-month roll."""
    # Holiday on last Thursday 2024-03-28 shifts monthly expiry back to Wednesday 2024-03-27
    hol = frozenset({date(2024, 3, 28)})
    shifted, was_shifted = adjust_expiry_date_for_holidays(date(2024, 3, 28), holidays=hol)
    assert shifted == date(2024, 3, 27)
    assert was_shifted is True
    assert classify_expiry_type(shifted, holidays=hol) == ExpiryType.MONTHLY
    assert classify_expiry_type(date(2024, 3, 21), holidays=hol) == ExpiryType.WEEKLY

    # Cross-month futures roll when straddle targets next month while futures near expiry
    curr_d = date(2024, 6, 26)
    near_exp = date(2024, 6, 27)
    far_exp = date(2024, 7, 25)
    open_hedge = FuturesHedgeLegPosition(
        leg_id="H1",
        contract_symbol="NIFTY_20240627_FUT",
        expiry_date=near_exp,
        signed_lots=1,
        lot_size=75,
        avg_entry_price=24000.0,
        avg_entry_reference_price=24000.0,
        last_mark_price=24010.0,
    )
    open_pos = MultiLegPosition(
        position_id="POS_000001",
        structure_type=PositionStructureType.SHORT_STRADDLE,
        symbol="NIFTY",
        entry_signal_id="SIG_000001",
        entry_date=date(2024, 6, 15),
        target_expiry=far_exp,
        reference_strike=24000.0,
        option_legs=(),
        initial_credit_ref_inr=30_000.0,
        initial_credit_exec_inr=30_000.0,
        entry_costs_inr=0.0,
        entry_slippage_inr=0.0,
    )
    next_fut_chain = pl.DataFrame(
        _make_option_and_futures_day_rows(
            trade_date=curr_d,
            expiry_date=far_exp,
            spot=24000.0,
            fut_close=24090.0,
            ce_close=260.0,
            pe_close=250.0,
        )
    )
    action, next_row = plan_futures_expiry_action(
        open_hedge=open_hedge,
        open_position=open_pos,
        day_chain=next_fut_chain,
        current_date=curr_d,
        roll_before_dte=1,
    )
    assert action == FuturesExpiryAction.ROLL
    assert next_row is not None
    assert next_row["contract_symbol"] == "NIFTY_20240725_FUT"


def test_truncation_invariance_and_runner_parquet_outputs(tmp_path: Path) -> None:
    """Truncating future data preserves equity and fills up to cutoff; runner writes Parquet."""
    strat_cfg = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    loader = SyntheticDataLoader(strat_cfg)
    avail_start, avail_end = loader.available_date_range()

    raw_chain = loader.load_eod_chain(avail_start, avail_end)
    enriched_full = enrich_chain_with_black76(raw_chain, strat_cfg)
    feats_full, qual_full = build_daily_features_with_report(enriched_full, strat_cfg)

    fut_ohlc_full = extract_near_futures_ohlc(raw_chain)
    gk_full = select_daily_rv_estimator(
        open_px=fut_ohlc_full.get_column("open").to_numpy(),
        high_px=fut_ohlc_full.get_column("high").to_numpy(),
        low_px=fut_ohlc_full.get_column("low").to_numpy(),
        close_px=fut_ohlc_full.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc_full.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=strat_cfg.pricing.trading_days_per_year,
    )
    wf_cfg = PurgedWalkForwardConfig.from_strategy_config(strat_cfg, horizon_days=21)
    fcst_full = run_purged_walk_forward_rv(
        dates=fut_ohlc_full.get_column("trade_date").to_list(),
        daily_rv=gk_full,
        wf_config=wf_cfg,
        allow_partial_final_test=True,
    ).oos_forecast_table

    res_full = run_eod_backtest(
        chain_df=enriched_full,
        daily_features_df=feats_full,
        oos_forecasts_df=fcst_full,
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=qual_full,
    )

    # Truncate inputs strictly at index 420
    cutoff_date: date = feats_full.get_column("trade_date").sort()[420]
    raw_trunc = raw_chain.filter(pl.col("trade_date") <= cutoff_date)
    enriched_trunc = enrich_chain_with_black76(raw_trunc, strat_cfg)
    feats_trunc, qual_trunc = build_daily_features_with_report(enriched_trunc, strat_cfg)

    fut_ohlc_trunc = extract_near_futures_ohlc(raw_trunc)
    gk_trunc = select_daily_rv_estimator(
        open_px=fut_ohlc_trunc.get_column("open").to_numpy(),
        high_px=fut_ohlc_trunc.get_column("high").to_numpy(),
        low_px=fut_ohlc_trunc.get_column("low").to_numpy(),
        close_px=fut_ohlc_trunc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc_trunc.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=strat_cfg.pricing.trading_days_per_year,
    )
    fcst_trunc = run_purged_walk_forward_rv(
        dates=fut_ohlc_trunc.get_column("trade_date").to_list(),
        daily_rv=gk_trunc,
        wf_config=wf_cfg,
        allow_partial_final_test=True,
    ).oos_forecast_table

    res_trunc = run_eod_backtest(
        chain_df=enriched_trunc,
        daily_features_df=feats_trunc,
        oos_forecasts_df=fcst_trunc,
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        quality_report_df=qual_trunc,
    )

    eq_full_slice = res_full.equity_curve.filter(pl.col("trade_date") <= cutoff_date)
    assert eq_full_slice.equals(res_trunc.equity_curve)
    fills_full_slice = res_full.cost_breakdown.filter(pl.col("fill_date") <= cutoff_date)
    assert fills_full_slice.equals(res_trunc.cost_breakdown)

    # Full pipeline causality: signals, order intents, rejections, and closed trades <= cutoff
    sigs_full_slice = [s for s in res_full.signals if s.trade_date <= cutoff_date]
    assert sigs_full_slice == list(res_trunc.signals)
    intents_full_slice = [i for i in res_full.order_intents if i.trade_date <= cutoff_date]
    assert intents_full_slice == list(res_trunc.order_intents)
    rej_full_slice = res_full.rejected_orders.filter(pl.col("trade_date") <= cutoff_date)
    assert rej_full_slice.equals(res_trunc.rejected_orders)
    closed_full_slice = res_full.trade_log.filter(
        pl.col("is_closed") & (pl.col("exit_date") <= cutoff_date)
    )
    closed_trunc_slice = res_trunc.trade_log.filter(
        pl.col("is_closed") & (pl.col("exit_date") <= cutoff_date)
    )
    assert closed_full_slice.equals(closed_trunc_slice)

    # End-to-end runner writes Parquet artifacts & emits SyntheticDataWarning
    out_dir = tmp_path / "bt_artifacts"
    with pytest.warns(SyntheticDataWarning, match="NOT evidence of edge"):
        pipe_out = run_backtest_pipeline(
            loader=loader,
            strategy_config=strat_cfg,
            cost_config=cost_cfg,
            output_dir=out_dir,
        )

    assert pipe_out.equity_curve_path is not None and pipe_out.equity_curve_path.exists()
    assert pipe_out.trade_log_path is not None and pipe_out.trade_log_path.exists()
    assert pipe_out.cost_breakdown_path is not None and pipe_out.cost_breakdown_path.exists()
    assert pipe_out.metrics_path is not None and pipe_out.metrics_path.exists()
    assert pipe_out.rejected_orders_path is not None and pipe_out.rejected_orders_path.exists()
    assert pipe_out.summary_report_path is not None and pipe_out.summary_report_path.exists()
    assert "NOT evidence of edge" in pipe_out.summary_report_text
    assert set(pl.read_parquet(pipe_out.metrics_path)["scope"].to_list()) == {"GROSS", "NET"}


def test_cost_engine_hand_calculated_across_versions_and_exercise_stt() -> None:
    """Hand-calculated cost audit for opt BUY/SELL and fut BUY/SELL across v1 and v2."""
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    v1_date = date(2024, 9, 30)
    v2_date = date(2024, 10, 1)
    sched_v1 = resolve_cost_schedule(cost_cfg, v1_date)
    sched_v2 = resolve_cost_schedule(cost_cfg, v2_date)

    # Hand calculations for both placeholder effective-date regimes from configs/domain/costs.yaml
    regimes = [
        (v1_date, sched_v1, "v1-placeholder-regime-a", 0.000500, 0.000350, 0.000125, 0.000020),
        (v2_date, sched_v2, "v2-placeholder-regime-b", 0.001000, 0.000400, 0.000200, 0.000025),
    ]
    lot_size = 75
    tick_size = 0.05

    for tdate, sched, ver_name, opt_stt_r, opt_exch_r, fut_stt_r, fut_exch_r in regimes:
        # 1) Option BUY: 2 lots x 75 = 150 units, ref=120.0, spread=1.0
        opt_buy_slip_unit = max(0.50 * 1.0 + 0.15 * 1.0 * ((2.0 / 500.0) ** 0.5), 1.0 * tick_size)
        opt_buy_px = 120.0 + opt_buy_slip_unit
        opt_buy_turn = opt_buy_px * 150.0
        opt_buy_exch = opt_buy_turn * opt_exch_r
        opt_buy_sebi = opt_buy_turn * 0.000001
        opt_buy_stamp = opt_buy_turn * 0.000030
        opt_buy_gst = 0.18 * (20.0 + opt_buy_exch + opt_buy_sebi)
        opt_buy = compute_fill_cost_pure(
            contract_symbol="NIFTY_OPT_BUY",
            instrument_type=InstrumentType.OPTIDX,
            side=OrderSide.BUY,
            trade_date=tdate,
            quantity_lots=2,
            lot_size=lot_size,
            reference_price=120.0,
            bid_ask_spread=1.0,
            tick_size=tick_size,
            schedule=sched,
        )
        assert opt_buy.cost_schedule_version == ver_name
        assert opt_buy.slippage_inr == pytest.approx(opt_buy_slip_unit * 150.0, abs=1e-9)
        assert opt_buy.brokerage_inr == pytest.approx(20.0, abs=1e-9)
        assert opt_buy.stt_inr == 0.0  # Options BUY attracts zero STT
        assert opt_buy.stamp_duty_inr == pytest.approx(opt_buy_stamp, abs=1e-9)
        assert opt_buy.exchange_txn_inr == pytest.approx(opt_buy_exch, abs=1e-9)
        assert opt_buy.sebi_turnover_inr == pytest.approx(opt_buy_sebi, abs=1e-9)
        assert opt_buy.gst_inr == pytest.approx(opt_buy_gst, abs=1e-9)
        assert opt_buy.total_charges_inr == pytest.approx(
            20.0 + opt_buy_stamp + opt_buy_exch + opt_buy_sebi + opt_buy_gst,
            abs=1e-9,
        )

        # 2) Option SELL: 4 lots x 75 = 300 units, ref=150.0, spread=1.5
        opt_sell_slip_unit = max(
            0.50 * 1.5 + 0.15 * 1.5 * ((4.0 / 500.0) ** 0.5), 1.0 * tick_size
        )
        opt_sell_px = 150.0 - opt_sell_slip_unit
        opt_sell_turn = opt_sell_px * 300.0
        opt_sell_stt = opt_sell_turn * opt_stt_r
        opt_sell_exch = opt_sell_turn * opt_exch_r
        opt_sell_sebi = opt_sell_turn * 0.000001
        opt_sell_gst = 0.18 * (20.0 + opt_sell_exch + opt_sell_sebi)
        opt_sell = compute_fill_cost_pure(
            contract_symbol="NIFTY_OPT_SELL",
            instrument_type=InstrumentType.OPTIDX,
            side=OrderSide.SELL,
            trade_date=tdate,
            quantity_lots=4,
            lot_size=lot_size,
            reference_price=150.0,
            bid_ask_spread=1.5,
            tick_size=tick_size,
            schedule=sched,
        )
        assert opt_sell.stt_inr == pytest.approx(opt_sell_stt, abs=1e-9)
        assert opt_sell.stamp_duty_inr == 0.0  # Seller pays zero stamp duty
        assert opt_sell.exchange_txn_inr == pytest.approx(opt_sell_exch, abs=1e-9)
        assert opt_sell.gst_inr == pytest.approx(opt_sell_gst, abs=1e-9)

        # 3) Futures hedge BUY & SELL: 2 lots x 75 = 150 units, ref=24000.0, spread=2.0
        fut_slip_unit = max(0.50 * 2.0 + 0.10 * 2.0 * ((2.0 / 1000.0) ** 0.5), 1.0 * tick_size)
        assert compute_slippage_per_unit_pure(
            reference_price=24000.0,
            bid_ask_spread=2.0,
            quantity_lots=2,
            tick_size=tick_size,
            slippage_schedule=sched.futures.slippage,
        ) == pytest.approx(fut_slip_unit, abs=1e-12)
        assert compute_brokerage_pure(sched.futures.brokerage, 24000.0 * 150.0) == pytest.approx(
            20.0, abs=1e-9
        )

        fut_buy_turn = (24000.0 + fut_slip_unit) * 150.0
        fut_buy = compute_fill_cost_pure(
            contract_symbol="NIFTY_FUT_BUY",
            instrument_type=InstrumentType.FUTIDX,
            side=OrderSide.BUY,
            trade_date=tdate,
            quantity_lots=2,
            lot_size=lot_size,
            reference_price=24000.0,
            bid_ask_spread=2.0,
            tick_size=tick_size,
            schedule=sched,
        )
        assert fut_buy.stt_inr == 0.0
        assert fut_buy.stamp_duty_inr == pytest.approx(fut_buy_turn * 0.000020, abs=1e-9)
        assert fut_buy.exchange_txn_inr == pytest.approx(fut_buy_turn * fut_exch_r, abs=1e-9)

        fut_sell_turn = (24000.0 - fut_slip_unit) * 150.0
        fut_sell = compute_fill_cost_pure(
            contract_symbol="NIFTY_FUT_SELL",
            instrument_type=InstrumentType.FUTIDX,
            side=OrderSide.SELL,
            trade_date=tdate,
            quantity_lots=2,
            lot_size=lot_size,
            reference_price=24000.0,
            bid_ask_spread=2.0,
            tick_size=tick_size,
            schedule=sched,
        )
        assert fut_sell.stt_inr == pytest.approx(fut_sell_turn * fut_stt_r, abs=1e-9)
        assert fut_sell.stamp_duty_inr == 0.0
        assert fut_sell.exchange_txn_inr == pytest.approx(fut_sell_turn * fut_exch_r, abs=1e-9)

    # 4) Long ITM option expiry exercise uses stt_exercise_intrinsic_rate and zero order fees
    exercise_fill = compute_fill_cost_pure(
        contract_symbol="NIFTY_ITM_EXERCISED",
        instrument_type=InstrumentType.OPTIDX,
        side=OrderSide.SELL,
        trade_date=v2_date,
        quantity_lots=2,
        lot_size=lot_size,
        reference_price=400.0,
        bid_ask_spread=0.0,
        tick_size=tick_size,
        schedule=sched_v2,
        execution_channel=ExecutionChannel.EXPIRY_SETTLEMENT,
        is_long_option_exercise=True,
    )
    assert exercise_fill.slippage_inr == 0.0
    assert exercise_fill.brokerage_inr == 0.0
    assert exercise_fill.exchange_txn_inr == 0.0
    assert exercise_fill.gst_inr == 0.0
    assert exercise_fill.stt_inr == pytest.approx(400.0 * 150.0 * 0.001250, abs=1e-9)


def test_budget_2026_stt_expiry_day_settle_guard_exit_vega_and_excess_sharpe_rom() -> None:
    """Verify Budget 2026 STT rates, dte==0 settle guard, exit-day Vega attr, & Excess/RoM."""
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    sched_pre = resolve_cost_schedule(cost_cfg, date(2026, 3, 31))
    sched_apr = resolve_cost_schedule(cost_cfg, date(2026, 4, 1))
    assert sched_pre.version == "v2-placeholder-regime-b"
    assert sched_apr.version == "v3-placeholder-regime-c"

    opt_sell_pre = compute_fill_cost_pure(
        contract_symbol="NIFTY_OPT_PRE",
        instrument_type=InstrumentType.OPTIDX,
        side=OrderSide.SELL,
        trade_date=date(2026, 3, 31),
        quantity_lots=1,
        lot_size=65,
        reference_price=200.0,
        bid_ask_spread=0.0,
        tick_size=0.05,
        schedule=sched_pre,
    )
    opt_sell_apr = compute_fill_cost_pure(
        contract_symbol="NIFTY_OPT_APR",
        instrument_type=InstrumentType.OPTIDX,
        side=OrderSide.SELL,
        trade_date=date(2026, 4, 1),
        quantity_lots=1,
        lot_size=65,
        reference_price=200.0,
        bid_ask_spread=0.0,
        tick_size=0.05,
        schedule=sched_apr,
    )
    opt_sell_pre_turn = (200.0 - 0.05) * 65.0
    opt_sell_apr_turn = (200.0 - 0.05) * 65.0
    fut_sell_apr_turn = (25000.0 - 0.05) * 65.0
    assert opt_sell_pre.stt_inr == pytest.approx(opt_sell_pre_turn * 0.0010, abs=1e-9)
    assert opt_sell_apr.stt_inr == pytest.approx(opt_sell_apr_turn * 0.0015, abs=1e-9)

    fut_sell_apr = compute_fill_cost_pure(
        contract_symbol="NIFTY_FUT_APR",
        instrument_type=InstrumentType.FUTIDX,
        side=OrderSide.SELL,
        trade_date=date(2026, 4, 1),
        quantity_lots=1,
        lot_size=65,
        reference_price=25000.0,
        bid_ask_spread=0.0,
        tick_size=0.05,
        schedule=sched_apr,
    )
    assert fut_sell_apr.stt_inr == pytest.approx(fut_sell_apr_turn * 0.0005, abs=1e-9)

    # dte==0 SETTLE_PR=underlying_spot guard in engine.py prevents spot-scale exit buyback losses
    ce_row = {
        "instrument_type": "OPTIDX",
        "dte": 0,
        "underlying_spot": 26000.0,
        "strike_price": 25900.0,
        "option_type": "CE",
        "settle_price": 26000.0,
        "close": 100.0,
        "bid": 25980.5,
        "ask": 26019.5,
    }
    pe_row = {
        "instrument_type": "OPTIDX",
        "dte": 0,
        "underlying_spot": 26000.0,
        "strike_price": 25900.0,
        "option_type": "PE",
        "settle_price": 26000.0,
        "close": 0.1,
        "bid": 25980.5,
        "ask": 26019.5,
    }
    ce_ref, ce_sp = resolve_bar_reference_price(
        ce_row, side=OrderSide.BUY, fill_price_mode=FillPriceMode.SETTLE
    )
    pe_ref, pe_sp = resolve_bar_reference_price(
        pe_row, side=OrderSide.BUY, fill_price_mode=FillPriceMode.SETTLE
    )
    assert ce_ref == pytest.approx(100.0, abs=1e-9)
    assert ce_sp < 1.0
    assert pe_ref == pytest.approx(0.0, abs=1e-9)
    assert pe_sp == 0.0

    # Verify non-zero exit-day Vega attribution & Excess Sharpe / RoM metrics on synthetic backtest
    from ml.data_processing.chain_features import (
        build_daily_features_with_report,
        enrich_chain_with_black76,
    )
    from ml.data_processing.service import DataProcessingService
    from ml.training.config import load_strategy_config

    proc_svc = DataProcessingService()
    strat_cfg = load_strategy_config()
    loader = SyntheticDataLoader(strat_cfg)
    s_d, e_d = loader.available_date_range()
    raw = loader.load_eod_chain(s_d, e_d)
    enr = enrich_chain_with_black76(raw, strat_cfg, price_source="settle_price")
    feats, qual = build_daily_features_with_report(enr, strat_cfg, price_source="settle_price")
    dates = feats.get_column("trade_date").to_list()
    low_rv = pl.DataFrame(
        {"date": dates, "rv_forecast": [0.05] * len(dates), "fold_id": [0] * len(dates)}
    )
    lenient_cfg = strat_cfg.model_copy(
        update={
            "strategy": strat_cfg.strategy.model_copy(
                update={"iv_rank_entry_threshold": 0.0, "iv_rv_spread_entry_threshold": 0.0}
            )
        }
    )
    bt = run_eod_backtest(
        chain_df=enr,
        daily_features_df=feats,
        oos_forecasts_df=low_rv,
        strategy_config=lenient_cfg,
        cost_config=cost_cfg,
        pricing_kernel=proc_svc,
        run_config=BacktestRunConfig(require_warm_iv_rank=True, require_ok_quality_status=False),
        quality_report_df=qual,
        is_synthetic_data=True,
    )
    assert bt.trade_log.height >= 1
    assert np.isfinite(bt.metrics.net.excess_sharpe_ratio)
    assert bt.metrics.net.excess_sharpe_ratio < bt.metrics.net.sharpe_ratio
    assert np.isfinite(bt.metrics.net.return_on_avg_active_margin_pct)
    assert np.isfinite(bt.metrics.net.ann_return_on_avg_active_margin_pct)
    exit_days = bt.equity_curve.filter(pl.col("exit_reason").is_not_null())
    assert exit_days.height >= 1
    assert float(exit_days.get_column("vega_pnl_inr").abs().sum()) > 0.0


def test_vol_scaled_margin_shortfall_deleveraging_and_funding_adjusted_excess_metrics() -> None:
    """Verify VIX-scaled SPAN forces deleveraging on vol spike and ExcessSR models idle cash."""
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    strat_base = load_strategy_config()
    # Size 3 lots (~45% utilization at 12% SPAN on INR 25L, >100% under 4x VIX-scaled SPAN)
    strat_scaled = _custom_strategy_config(
        strat_base,
        iv_rank_entry_threshold=0.0,
        iv_rv_spread_entry_threshold=-0.5,
        base_straddle_lots=3,
    )

    from ml.data_processing.chain_features import (
        build_daily_features_with_report,
        enrich_chain_with_black76,
    )
    from ml.data_processing.service import DataProcessingService

    proc_svc = DataProcessingService()
    loader = SyntheticDataLoader(strat_scaled)
    s_d, e_d = loader.available_date_range()
    raw = loader.load_eod_chain(s_d, e_d)
    enr = enrich_chain_with_black76(raw, strat_scaled, price_source="settle_price")
    feats, qual = build_daily_features_with_report(enr, strat_scaled, price_source="settle_price")
    dates = sorted(feats.get_column("trade_date").to_list())
    fcst = pl.DataFrame(
        {"date": dates, "rv_forecast": [0.05] * len(dates), "fold_id": [0] * len(dates)}
    )

    # Calm 0.14 vol past 252-day warm-up so 3 lots enter, then VIX=0.60 regime spike mid-sample
    spike_idx = len(dates) // 2 + 25
    vol_map = {
        d: (0.14 if i < spike_idx else 0.60) for i, d in enumerate(dates)
    }

    res_fixed = run_eod_backtest(
        chain_df=enr,
        daily_features_df=feats,
        oos_forecasts_df=fcst,
        strategy_config=strat_scaled,
        cost_config=cost_cfg,
        pricing_kernel=proc_svc,
        run_config=BacktestRunConfig(
            require_warm_iv_rank=True,
            require_ok_quality_status=False,
            enable_vol_scaled_margin=False,
        ),
        quality_report_df=qual,
        is_synthetic_data=False,
    )
    res_vol = run_eod_backtest(
        chain_df=enr,
        daily_features_df=feats,
        oos_forecasts_df=fcst,
        strategy_config=strat_scaled,
        cost_config=cost_cfg,
        pricing_kernel=proc_svc,
        run_config=BacktestRunConfig(
            require_warm_iv_rank=True,
            require_ok_quality_status=False,
            enable_vol_scaled_margin=True,
            margin_vol_reference=0.15,
            margin_vol_max_multiplier=4.0,
            margin_vol_by_date=vol_map,
        ),
        quality_report_df=qual,
        is_synthetic_data=False,
    )

    # Fixed 12% SPAN allows entry, while 4x VIX spike must reject/shortfall more severely
    assert res_fixed.trade_log.height >= 1
    assert (
        len(res_vol.margin_shortfalls) + res_vol.rejected_orders.height
        > len(res_fixed.margin_shortfalls) + res_fixed.rejected_orders.height
    )
    assert res_vol.metrics.exposure.max_margin_utilization_pct >= (
        res_fixed.metrics.exposure.max_margin_utilization_pct
    )

    # Cash-yield funding adjustment: collateralized CAGR > derivatives CAGR, and flat = 0 excess
    from ml.evaluation.backtest.analytics.metrics import compute_metrics_for_series_pure

    assert res_fixed.metrics.net.collateralized_cagr_pct > res_fixed.metrics.net.cagr_pct
    flat_metrics = compute_metrics_for_series_pure(
        scope="NET",
        starting_capital_inr=2_500_000.0,
        daily_pnl_inr=np.zeros(252, dtype=np.float64),
        trade_pnls_inr=np.zeros(0, dtype=np.float64),
        excess_risk_free_rate_annual=0.065,
        required_margin_series_inr=np.zeros(252, dtype=np.float64),
    )
    assert flat_metrics.excess_sharpe_ratio == pytest.approx(0.0, abs=1e-12)
    assert flat_metrics.collateralized_cagr_pct == pytest.approx(6.5, rel=0.05)
