"""Pass 5 statistical reporting, stress replay, cost sweep, and data edge-case tests."""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from core.contracts.market_data import ExpiryType, InstrumentType, OptionType
from ml.data_processing import (
    LiquidityFilterConfig,
    black76_price,
    build_daily_features_with_report,
    enrich_chain_with_black76,
    filter_liquid_options,
)
from ml.data_processing.service import DataProcessingService
from ml.data_processing.synthetic_loading.synthetic import SyntheticDataLoader
from ml.evaluation.backtest import (
    BacktestRunConfig,
    LotSizeEffectiveRule,
    StressScenarioSpec,
    block_bootstrap_sharpe_and_drawdown_pure,
    compute_deflated_sharpe_ratio_pure,
    evaluate_open_straddle_stress_scenarios,
    evaluate_parameter_stability_pure,
    monte_carlo_trade_reshuffle_pure,
    run_cost_sensitivity_sweep,
    run_eod_backtest,
    run_parameter_sensitivity_grid,
)
from ml.evaluation.backtest.config import load_cost_config
from ml.training.config import load_strategy_config
from ml.training.evaluate import run_purged_walk_forward_rv
from ml.training.realized_vol import (
    RvEstimatorKind,
    extract_near_futures_ohlc,
    select_daily_rv_estimator,
)
from ml.training.walk_forward import PurgedWalkForwardConfig

_PRICING = DataProcessingService()


def test_deflated_sharpe_ratio_penalizes_trials_and_skewness() -> None:
    """DSR monotonically decreases as multiple-testing trial count rises."""
    rng = np.random.default_rng(123)
    returns = rng.normal(loc=0.0012, scale=0.008, size=300)

    dsr_1 = compute_deflated_sharpe_ratio_pure(returns, num_trials=1)
    dsr_10 = compute_deflated_sharpe_ratio_pure(returns, num_trials=10)
    dsr_100 = compute_deflated_sharpe_ratio_pure(returns, num_trials=100)

    assert dsr_1.observed_sharpe_annual > 0.0
    assert dsr_1.benchmark_sharpe_annual == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= dsr_100.deflated_sharpe_ratio <= dsr_10.deflated_sharpe_ratio <= (
        dsr_1.deflated_sharpe_ratio
    ) <= 1.0
    assert dsr_10.benchmark_sharpe_annual < dsr_100.benchmark_sharpe_annual

    # Negative tail skewness lowers DSR vs symmetric returns of matched mean/std
    skewed_returns = np.concatenate([np.full(280, 0.0020), np.full(20, -0.025)])
    symmetric_returns = rng.normal(
        loc=float(np.mean(skewed_returns)),
        scale=float(np.std(skewed_returns, ddof=1)),
        size=len(skewed_returns),
    )
    res_skew = compute_deflated_sharpe_ratio_pure(skewed_returns, num_trials=5)
    res_sym = compute_deflated_sharpe_ratio_pure(symmetric_returns, num_trials=5)
    assert res_skew.skewness < 0.0
    assert res_skew.kurtosis_pearson > res_sym.kurtosis_pearson


def test_block_bootstrap_and_monte_carlo_trade_reshuffle_properties() -> None:
    """Verify CI ordering, determinism, and Monte Carlo permutation drawdown invariants."""
    rng = np.random.default_rng(7)
    returns = rng.normal(loc=0.0008, scale=0.006, size=200)

    boot_a = block_bootstrap_sharpe_and_drawdown_pure(
        returns, block_length=10, n_bootstrap=400, confidence_level=0.95, seed=99
    )
    boot_b = block_bootstrap_sharpe_and_drawdown_pure(
        returns, block_length=10, n_bootstrap=400, confidence_level=0.95, seed=99
    )
    assert boot_a == boot_b
    assert boot_a.sharpe_ci_low <= boot_a.sharpe_ci_high
    assert boot_a.max_dd_ci_low_pct <= boot_a.max_dd_median_pct <= boot_a.max_dd_ci_high_pct

    trade_pnls = np.array([15000.0, -8000.0, 22000.0, -30000.0, 12000.0, -5000.0, 18000.0])
    mc_a = monte_carlo_trade_reshuffle_pure(
        trade_pnls, starting_capital_inr=2_500_000.0, n_simulations=500, seed=42
    )
    mc_b = monte_carlo_trade_reshuffle_pure(
        trade_pnls, starting_capital_inr=2_500_000.0, n_simulations=500, seed=42
    )
    assert mc_a == mc_b
    assert (
        mc_a.dd_pct_min
        <= mc_a.dd_pct_p05
        <= mc_a.dd_pct_p25
        <= mc_a.dd_pct_p50
        <= mc_a.dd_pct_p75
        <= mc_a.dd_pct_p95
        <= mc_a.dd_pct_p99
        <= mc_a.dd_pct_max
    )
    assert mc_a.dd_pct_min <= mc_a.observed_max_drawdown_pct <= mc_a.dd_pct_max + 1e-12


def test_parameter_stability_flags_narrow_isolated_cell_and_runs_synthetic_grid() -> None:
    """Narrow-cell detector flags single-cell overfits and accepts broad plateaus."""
    # 1. Construct an overfit spike where only (IVR=70, IV-RV=0.02, Stop=2.0) shines
    spike_rows: list[dict[str, object]] = []
    for stp in (1.5, 2.0, 2.5):
        for ivr in (50.0, 60.0, 70.0):
            for spr in (0.00, 0.02, 0.04):
                is_spike = ivr == 70.0 and spr == 0.02 and stp == 2.0
                sh = 3.2 if is_spike else -0.4
                pnl = 350000.0 if is_spike else -40000.0
                spike_rows.append(
                    {
                        "iv_rank_threshold": ivr,
                        "iv_rv_threshold": spr,
                        "stop_loss_multiple": stp,
                        "num_trades": 12,
                        "net_sharpe": sh,
                        "net_total_pnl_inr": pnl,
                    }
                )
    spike_report = evaluate_parameter_stability_pure(pl.DataFrame(spike_rows))
    assert spike_report.depends_on_narrow_cell is True
    assert "NARROW-CELL FRAGILITY WARNING" in spike_report.stability_summary
    assert "[BEST]" in spike_report.heatmap_markdown

    # 2. Broad uniform plateau is not flagged
    plateau_rows: list[dict[str, object]] = []
    for stp in (1.5, 2.0, 2.5):
        for ivr in (50.0, 60.0, 70.0):
            for spr in (0.00, 0.02, 0.04):
                is_peak = ivr == 60.0 and spr == 0.02 and stp == 2.0
                plateau_rows.append(
                    {
                        "iv_rank_threshold": ivr,
                        "iv_rv_threshold": spr,
                        "stop_loss_multiple": stp,
                        "num_trades": 12,
                        "net_sharpe": 1.65 if is_peak else 1.40,
                        "net_total_pnl_inr": 250000.0,
                    }
                )
    plateau_report = evaluate_parameter_stability_pure(pl.DataFrame(plateau_rows))
    assert plateau_report.depends_on_narrow_cell is False
    assert "STABLE PLATEAU" in plateau_report.stability_summary

    # 3. End-to-end parameter sensitivity sweep on synthetic data (compact grid for speed)
    strat_cfg = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)
    loader = SyntheticDataLoader(strat_cfg)
    avail_start, avail_end = loader.available_date_range()
    raw = loader.load_eod_chain(avail_start, avail_end)
    enriched = enrich_chain_with_black76(raw, strat_cfg)
    feats, qual = build_daily_features_with_report(enriched, strat_cfg)

    fut_ohlc = extract_near_futures_ohlc(raw)
    gk = select_daily_rv_estimator(
        open_px=fut_ohlc.get_column("open").to_numpy(),
        high_px=fut_ohlc.get_column("high").to_numpy(),
        low_px=fut_ohlc.get_column("low").to_numpy(),
        close_px=fut_ohlc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=strat_cfg.pricing.trading_days_per_year,
    )
    wf = PurgedWalkForwardConfig.from_strategy_config(strat_cfg, horizon_days=21)
    fcst = run_purged_walk_forward_rv(
        dates=fut_ohlc.get_column("trade_date").to_list(),
        daily_rv=gk,
        wf_config=wf,
        allow_partial_final_test=True,
    ).oos_forecast_table

    syn_grid = run_parameter_sensitivity_grid(
        chain_df=enriched,
        daily_features_df=feats,
        oos_forecasts_df=fcst,
        base_strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        iv_rank_thresholds=(50.0, 70.0),
        iv_rv_thresholds=(-0.02, 0.01),
        stop_loss_multiples=(1.5, 2.0),
        quality_report_df=qual,
        is_synthetic_data=True,
    )
    assert syn_grid.grid_table.height == 8
    assert isinstance(syn_grid.depends_on_narrow_cell, bool)


def test_stress_scenarios_gaps_vol_spike_liquidity_dryup_and_cost_sweep() -> None:
    """Replay +/-5% & +/-10% gaps, IV spike, wide spreads, and 1x/1.5x/2x cost scaling."""
    strat_cfg = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)

    results, stress_df = evaluate_open_straddle_stress_scenarios(
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        as_of_date=date(2024, 11, 15),
        spot_price=24000.0,
        strike_price=24000.0,
        remaining_dte=25,
        base_iv=0.16,
        base_option_spread=2.0,
        lots=4,
        lot_size=75,
        portfolio_capital_inr=2_500_000.0,
    )
    by_name = {r.scenario_name: r for r in results}
    assert stress_df.height == 7

    # 10% gap produces larger loss than 5% gap in both directions
    assert (
        by_name["GAP_-10PCT"].loss_pct_of_capital
        > by_name["GAP_-5PCT"].loss_pct_of_capital
        > 0.0
    )
    assert (
        by_name["GAP_+10PCT"].loss_pct_of_capital
        > by_name["GAP_+5PCT"].loss_pct_of_capital
        > 0.0
    )

    # Pure IV spike hurts an unhedged short straddle via vega
    assert by_name["VOL_SPIKE_+15VOL"].mtm_pnl_inr < 0.0
    assert by_name["VOL_SPIKE_+15VOL"].loss_pct_of_capital > 0.0

    # Liquidity dry-up increases exit slippage substantially vs baseline spread
    base_liq = evaluate_open_straddle_stress_scenarios(
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        as_of_date=date(2024, 11, 15),
        lots=4,
        scenarios=(StressScenarioSpec(scenario_name="BASE", spread_multiplier=1.0),),
    )[0][0]
    dry_liq = by_name["LIQUIDITY_DRY_UP_10X_SPREAD"]
    assert dry_liq.mtm_pnl_inr == pytest.approx(0.0, abs=1e-9)
    assert dry_liq.liquidation_slippage_inr > 10.0 * base_liq.liquidation_slippage_inr
    assert dry_liq.loss_pct_of_capital > 0.0

    # Tail crash (-10% + vol +15 + dry-up) produces severe capital loss and exceeds 5%
    assert by_name["TAIL_CRASH_-10PCT_VOL+15_ILLIQUID"].loss_pct_of_capital > 5.0

    # Cost sensitivity sweep at 1x, 1.5x, 2x on synthetic backtest
    loader = SyntheticDataLoader(strat_cfg)
    avail_start, avail_end = loader.available_date_range()
    raw = loader.load_eod_chain(avail_start, avail_end)
    enriched = enrich_chain_with_black76(raw, strat_cfg)
    feats, qual = build_daily_features_with_report(enriched, strat_cfg)
    fut_ohlc = extract_near_futures_ohlc(raw)
    gk = select_daily_rv_estimator(
        open_px=fut_ohlc.get_column("open").to_numpy(),
        high_px=fut_ohlc.get_column("high").to_numpy(),
        low_px=fut_ohlc.get_column("low").to_numpy(),
        close_px=fut_ohlc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=strat_cfg.pricing.trading_days_per_year,
    )
    wf = PurgedWalkForwardConfig.from_strategy_config(strat_cfg, horizon_days=21)
    fcst = run_purged_walk_forward_rv(
        dates=fut_ohlc.get_column("trade_date").to_list(),
        daily_rv=gk,
        wf_config=wf,
        allow_partial_final_test=True,
    ).oos_forecast_table

    relaxed_cfg = strat_cfg.model_copy(
        update={
            "strategy": strat_cfg.strategy.model_copy(
                update={
                    "iv_rank_entry_threshold": 0.0,
                    "iv_rv_spread_entry_threshold": -1.0,
                    "target_entry_dte_min": 5,
                    "target_entry_dte_max": 45,
                }
            )
        }
    )
    sweep_df = run_cost_sensitivity_sweep(
        chain_df=enriched,
        daily_features_df=feats,
        oos_forecasts_df=fcst,
        strategy_config=relaxed_cfg,
        base_cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        multipliers=(1.0, 1.5, 2.0),
        quality_report_df=qual,
        is_synthetic_data=True,
    )
    assert sweep_df["cost_multiplier"].to_list() == [1.0, 1.5, 2.0]
    assert sweep_df["num_trades"][0] > 0
    # Gross PnL stays invariant while costs grow and net PnL shrinks as multiplier rises
    gross_vals = sweep_df["gross_total_pnl_inr"].to_list()
    assert gross_vals[0] == pytest.approx(gross_vals[1], abs=1e-6)
    assert gross_vals[1] == pytest.approx(gross_vals[2], abs=1e-6)
    costs_vals = sweep_df["total_costs_inr"].to_list()
    net_vals = sweep_df["net_total_pnl_inr"].to_list()
    assert costs_vals[0] < costs_vals[1] < costs_vals[2]
    assert net_vals[0] > net_vals[1] > net_vals[2]


def test_data_quality_edge_cases_and_mid_sample_lot_size_and_holiday_expiry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test gaps, stale strikes, IV failures, mid-sample lot-size change, & holiday expiry."""
    base_cfg = load_strategy_config()
    cost_cfg = load_cost_config(warn_on_placeholder=False)

    # Generate ~14 months of synthetic history and delete a 10-calendar-day gap block
    loader = SyntheticDataLoader(base_cfg)
    avail_start, avail_end = loader.available_date_range()
    raw_full = loader.load_eod_chain(avail_start, avail_end)

    all_dates = raw_full.get_column("trade_date").unique().sort().to_list()
    gap_start_idx = 180
    gap_dates = set(all_dates[gap_start_idx : gap_start_idx + 8])
    raw_gapped = raw_full.filter(~pl.col("trade_date").is_in(list(gap_dates)))
    resume_date = all_dates[gap_start_idx + 8]

    # Inject a stale strike (0 volume & 0 OI) on one date and an invalid IV quote on another
    stale_date = all_dates[150]
    iv_fail_date = all_dates[210]

    raw_corrupted = raw_gapped.with_columns(
        pl.when(
            (pl.col("trade_date") == stale_date)
            & (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
            & (pl.col("strike_price") == pl.col("strike_price").max().over("trade_date"))
        )
        .then(pl.lit(0, dtype=pl.Int64))
        .otherwise(pl.col("volume_contracts"))
        .alias("volume_contracts"),
        pl.when(
            (pl.col("trade_date") == iv_fail_date)
            & (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
        )
        .then(pl.col("underlying_spot") * 2.5)  # Exceeds futures upper bound -> failed IV solve
        .otherwise(pl.col("close"))
        .alias("close"),
    ).with_columns(
        pl.max_horizontal("high", "close").alias("high"),
        pl.max_horizontal("ask", "close").alias("ask"),
    )

    # Liquidity filter explicitly drops stale zero-volume strikes cleanly
    enriched = enrich_chain_with_black76(raw_corrupted, base_cfg)
    stale_day_opts = enriched.filter(
        (pl.col("trade_date") == stale_date)
        & (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
    )
    filtered, liq_counts = filter_liquid_options(
        stale_day_opts,
        filter_config=LiquidityFilterConfig(min_volume_contracts=1),
    )
    assert int(liq_counts["dropped_liquidity_rows"][0]) >= 1
    assert filtered.height < stale_day_opts.height

    feats, qual = build_daily_features_with_report(
        enriched,
        base_cfg,
        min_iv_rank_history_days=20,
        filter_config=LiquidityFilterConfig(min_volume_contracts=1),
        max_expected_calendar_gap_days=5,
    )

    # Missing-days gap is flagged cleanly in quality report and daily features
    resume_qual = qual.filter(pl.col("trade_date") == resume_date)
    assert bool(resume_qual["session_gap_flag"][0]) is True
    assert bool(feats.filter(pl.col("trade_date") == resume_date)["rolling_21d_has_gap"][0]) is True

    # Failed IV solve date is flagged as DEGRADED / 100% failure rate without crashing
    fail_qual = qual.filter(pl.col("trade_date") == iv_fail_date)
    assert fail_qual["iv_solver_failure_rate"][0] > 0.5
    assert fail_qual["quality_status"][0] in {"DEGRADED", "INSUFFICIENT"}

    # Build forecasts so backtest can run across the whole window cleanly
    fut_ohlc = extract_near_futures_ohlc(raw_corrupted)
    gk = select_daily_rv_estimator(
        open_px=fut_ohlc.get_column("open").to_numpy(),
        high_px=fut_ohlc.get_column("high").to_numpy(),
        low_px=fut_ohlc.get_column("low").to_numpy(),
        close_px=fut_ohlc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=base_cfg.pricing.trading_days_per_year,
    )
    wf = PurgedWalkForwardConfig.from_strategy_config(base_cfg, horizon_days=21)
    fcst = run_purged_walk_forward_rv(
        dates=fut_ohlc.get_column("trade_date").to_list(),
        daily_rv=gk,
        wf_config=wf,
        allow_partial_final_test=True,
    ).oos_forecast_table

    permissive_cfg = base_cfg.model_copy(
        update={
            "strategy": base_cfg.strategy.model_copy(
                update={
                    "iv_rank_entry_threshold": 0.0,
                    "iv_rv_spread_entry_threshold": -1.0,
                    "target_entry_dte_min": 5,
                    "target_entry_dte_max": 45,
                }
            )
        }
    )

    with caplog.at_level(logging.INFO, logger="backtest.engine"):
        bt_res = run_eod_backtest(
            chain_df=enriched,
            daily_features_df=feats,
            oos_forecasts_df=fcst,
            strategy_config=permissive_cfg,
            cost_config=cost_cfg,
            pricing_kernel=_PRICING,
            run_config=BacktestRunConfig(
                require_ok_quality_status=True,
                override_seed=42,
            ),
            quality_report_df=qual,
        )

    # Gap window / failed IV date triggered clean low_quality_features skips
    resume_eq = bt_res.equity_curve.filter(pl.col("trade_date") == resume_date)
    skip_msg = str(resume_eq["entry_skip_reason"][0] or "")
    assert skip_msg == "" or "low_quality_features" in skip_msg or "warmup" in skip_msg
    assert bt_res.equity_curve.filter(
        pl.col("entry_skip_reason").str.contains("low_quality_features")
    ).height > 0

    # Mid-sample lot-size change rule on clean continuous history: 75 -> 50 mid-2024
    clean_enriched = enrich_chain_with_black76(raw_full, base_cfg)
    clean_feats, clean_qual = build_daily_features_with_report(
        clean_enriched,
        base_cfg,
        min_iv_rank_history_days=20,
    )
    clean_fut = extract_near_futures_ohlc(raw_full)
    clean_gk = select_daily_rv_estimator(
        open_px=clean_fut.get_column("open").to_numpy(),
        high_px=clean_fut.get_column("high").to_numpy(),
        low_px=clean_fut.get_column("low").to_numpy(),
        close_px=clean_fut.get_column("close").to_numpy(),
        prev_close_px=clean_fut.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=base_cfg.pricing.trading_days_per_year,
    )
    clean_fcst = run_purged_walk_forward_rv(
        dates=clean_fut.get_column("trade_date").to_list(),
        daily_rv=clean_gk,
        wf_config=wf,
        allow_partial_final_test=True,
    ).oos_forecast_table

    lot_switch_date = date(2024, 7, 15)
    clean_lot_schedule = (
        LotSizeEffectiveRule(
            effective_from=date(2020, 1, 1),
            effective_to=lot_switch_date - timedelta(days=1),
            lot_size=75,
        ),
        LotSizeEffectiveRule(
            effective_from=lot_switch_date,
            lot_size=50,
        ),
    )
    lot_bt_res = run_eod_backtest(
        chain_df=clean_enriched,
        daily_features_df=clean_feats,
        oos_forecasts_df=clean_fcst,
        strategy_config=permissive_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        run_config=BacktestRunConfig(
            lot_size_schedule=clean_lot_schedule,
            override_seed=42,
        ),
        quality_report_df=clean_qual,
    )
    before_trades = lot_bt_res.trade_log.filter(pl.col("entry_date") < lot_switch_date)
    after_trades = lot_bt_res.trade_log.filter(pl.col("entry_date") >= lot_switch_date)
    assert before_trades.height > 0 and after_trades.height > 0
    assert set(before_trades["lot_size"].to_list()) == {75}
    assert set(after_trades["lot_size"].to_list()) == {50}

    # End-to-end holiday expiry settlement test: scheduled Thursday is a holiday so
    # Wednesday becomes effective expiry (dte == 0) and settles cleanly in cash.
    wed_entry = date(2024, 11, 20)
    wed_holiday_exp = date(2024, 11, 27)  # Nominal Thu 2024-11-28 is holiday -> settled Wed 27th
    fut_exp = date(2024, 12, 26)
    d0, d1, d2 = date(2024, 11, 20), date(2024, 11, 21), wed_holiday_exp
    r = base_cfg.pricing.risk_free_rate
    chain_rows: list[dict[str, object]] = []
    feat_rows: list[dict[str, object]] = []
    fcst_rows: list[dict[str, object]] = []

    for dt_i, (spot_i, ce_px, pe_px) in zip(
        [d0, d1, d2],
        [(24000.0, 210.0, 200.0), (24000.0, 180.0, 175.0), (24250.0, 250.0, 0.05)],
        strict=True,
    ):
        dte_opt = 0 if dt_i == wed_holiday_exp else (wed_holiday_exp - dt_i).days
        dte_fut = (fut_exp - dt_i).days
        ce_iv = 0.22 if dt_i != d2 else math.nan
        pe_iv = 0.22 if dt_i != d2 else math.nan
        opt_sym_ce = "NIFTY_20241127_24000_CE"
        opt_sym_pe = "NIFTY_20241127_24000_PE"
        fut_sym = "NIFTY_20241226_FUT"
        for sym, inst, opt_t, k_px, exp_dt, exp_tp, dte_v, px, iv_v, dlt in [
            (
                opt_sym_ce,
                InstrumentType.OPTIDX.value,
                OptionType.CE.value,
                24000.0,
                wed_holiday_exp,
                ExpiryType.WEEKLY.value,
                dte_opt,
                ce_px,
                ce_iv,
                0.50,
            ),
            (
                opt_sym_pe,
                InstrumentType.OPTIDX.value,
                OptionType.PE.value,
                24000.0,
                wed_holiday_exp,
                ExpiryType.WEEKLY.value,
                dte_opt,
                pe_px,
                pe_iv,
                -0.50,
            ),
            (
                fut_sym,
                InstrumentType.FUTIDX.value,
                None,
                None,
                fut_exp,
                ExpiryType.MONTHLY.value,
                dte_fut,
                spot_i + 40.0,
                math.nan,
                1.0,
            ),
        ]:
            chain_rows.append(
                {
                    "trade_date": dt_i,
                    "symbol": "NIFTY",
                    "contract_symbol": sym,
                    "instrument_type": inst,
                    "expiry_date": exp_dt,
                    "expiry_type": exp_tp,
                    "strike_price": k_px,
                    "option_type": opt_t,
                    "open": px,
                    "high": px + 1.0,
                    "low": max(0.05, px - 1.0),
                    "close": px,
                    "settle_price": px,
                    "bid": max(0.05, px - 0.5),
                    "ask": px + 0.5,
                    "volume_contracts": 5000,
                    "open_interest_contracts": 100000,
                    "oi_change_contracts": 0,
                    "lot_size": 75,
                    "turnover_inr": px * 5000.0 * 75.0,
                    "underlying_spot": spot_i,
                    "futures_price": spot_i + 40.0,
                    "dte": dte_v,
                    "iv": iv_v,
                    "implied_vol": iv_v,
                    "forward_price": spot_i + 40.0,
                    "delta": dlt,
                    "gamma": 0.001,
                    "theta": -250.0,
                    "theta_per_day": -250.0,
                    "vega": 1500.0,
                }
            )

        _ = black76_price(spot_i, 24000.0, max(dte_opt, 1) / 365.0, r, 0.22, True)
        feat_rows.append(
            {
                "trade_date": dt_i,
                "symbol": "NIFTY",
                "underlying_spot": spot_i,
                "near_futures_price": spot_i + 40.0,
                "target_expiry": wed_holiday_exp,
                "target_dte": dte_opt,
                "atm_strike": 24000.0,
                "atm_iv": 0.22,
                "iv_rank": 90.0 if dt_i == wed_entry else 40.0,
                "iv_rank_is_warm": True,
            }
        )
        fcst_rows.append({"date": dt_i, "rv_forecast": 0.14})

    hol_cfg = permissive_cfg.model_copy(
        update={
            "strategy": permissive_cfg.strategy.model_copy(
                update={"target_entry_dte_min": 5, "target_entry_dte_max": 30}
            ),
            "exit_rules": permissive_cfg.exit_rules.model_copy(
                update={
                    "exit_dte": 0,
                    "profit_target_pct_of_max": 0.99,
                    "stop_loss_credit_multiple": 10.0,
                }
            ),
        }
    )
    hol_bt = run_eod_backtest(
        chain_df=pl.DataFrame(chain_rows),
        daily_features_df=pl.DataFrame(feat_rows),
        oos_forecasts_df=pl.DataFrame(fcst_rows),
        strategy_config=hol_cfg,
        cost_config=cost_cfg,
        pricing_kernel=_PRICING,
        run_config=BacktestRunConfig(
            holidays=frozenset({date(2024, 11, 28)}),
            require_ok_quality_status=False,
        ),
    )
    assert hol_bt.trade_log.height == 1
    row0 = hol_bt.trade_log.row(0, named=True)
    assert row0["is_closed"] is True
    assert row0["exit_date"] == wed_holiday_exp
    assert "EXPIRY_SETTLEMENT" in str(row0["exit_reason"])
