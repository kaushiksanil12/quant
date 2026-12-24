"""Tests for chain enrichment, point-in-time IVR, IV-RV, basis, PCR, and OI buildup."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from core.contracts.market_data import (
    DERIVATIVE_TICK_POLARS_SCHEMA,
    ExpiryType,
    InstrumentType,
    OptionType,
)
from core.contracts.models import StrategyConfig
from ml.data_processing import (
    LiquidityFilterConfig,
    black76_price,
    build_daily_features_with_report,
    build_daily_market_features,
    check_trading_day_gaps_pure,
    compute_rolling_iv_percentile_pure,
    compute_rolling_iv_rank_pure,
    compute_trailing_rv_pure,
    enrich_chain_with_black76,
    interpolate_constant_maturity_total_variance,
    query_daily_features_duckdb,
    write_daily_features_parquet,
)
from ml.data_processing.chain_features import (
    compute_expiry_surface_metrics,
    filter_liquid_options,
)
from ml.data_processing.synthetic_loading.synthetic import SyntheticNiftyGenerator
from ml.training.config import load_strategy_config


def test_rolling_features_use_no_future_data(default_strategy_config: StrategyConfig) -> None:
    syn_80 = default_strategy_config.synthetic.model_copy(
        update={"num_trading_days": 80, "num_strikes_each_side": 6}
    )
    cfg = default_strategy_config.model_copy(update={"synthetic": syn_80})
    gen = SyntheticNiftyGenerator(cfg, start_date=date(2024, 1, 1))
    full_chain = gen.generate(emit_warning=False)

    trading_dates = (
        full_chain.select("trade_date").unique().sort("trade_date").get_column("trade_date")
    )
    cutoff_date = trading_dates[49]

    # 1) Full run sliced at cutoff_date
    full_features, full_report = build_daily_features_with_report(
        full_chain, cfg, min_iv_rank_history_days=15
    )
    sliced_full = full_features.filter(pl.col("trade_date") <= cutoff_date)
    sliced_report = full_report.filter(pl.col("trade_date") <= cutoff_date)

    # 2) Truncated chain containing only history up to cutoff_date
    truncated_chain = full_chain.filter(pl.col("trade_date") <= cutoff_date)
    truncated_features, truncated_report = build_daily_features_with_report(
        truncated_chain, cfg, min_iv_rank_history_days=15
    )

    # 3) Future-corrupted chain where all dates > cutoff_date suffer extreme 10x/0.1x shocks
    corrupted_chain = full_chain.with_columns(
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("underlying_spot") * 3.0)
        .otherwise(pl.col("underlying_spot"))
        .alias("underlying_spot"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("close") * 4.0)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("high") * 4.0)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("open") * 4.0)
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("low") * 4.0)
        .otherwise(pl.col("low"))
        .alias("low"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("settle_price") * 4.0)
        .otherwise(pl.col("settle_price"))
        .alias("settle_price"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("bid") * 4.0)
        .otherwise(pl.col("bid"))
        .alias("bid"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("ask") * 4.0)
        .otherwise(pl.col("ask"))
        .alias("ask"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("open_interest_contracts") * 10)
        .otherwise(pl.col("open_interest_contracts"))
        .alias("open_interest_contracts"),
        pl.when(pl.col("trade_date") > cutoff_date)
        .then(pl.col("volume_contracts") * 10)
        .otherwise(pl.col("volume_contracts"))
        .alias("volume_contracts"),
    )
    corrupted_features = build_daily_market_features(
        corrupted_chain, cfg, min_iv_rank_history_days=15
    ).filter(pl.col("trade_date") <= cutoff_date)

    assert_frame_equal(sliced_full, truncated_features)
    assert_frame_equal(sliced_report, truncated_report)
    assert_frame_equal(sliced_full, corrupted_features)

    # Also verify pure rolling array helpers are strictly causal under future perturbation
    ivs = np.array([0.12, 0.14, 0.16, 0.13, 0.18, 0.25, 0.10])
    ivr_clean, _ = compute_rolling_iv_rank_pure(ivs, lookback_days=4, min_history_days=3)
    ivs_perturbed = ivs.copy()
    ivs_perturbed[5:] = [0.99, 0.01]
    ivr_pert, _ = compute_rolling_iv_rank_pure(ivs_perturbed, lookback_days=4, min_history_days=3)
    np.testing.assert_allclose(ivr_clean[:5], ivr_pert[:5], equal_nan=True)

    spots = np.array([24000.0, 24100.0, 23950.0, 24200.0, 24300.0, 35000.0])
    rv_clean = compute_trailing_rv_pure(spots, window_days=3, trading_days_per_year=252)
    spots_pert = spots.copy()
    spots_pert[-1] = 10000.0
    rv_pert = compute_trailing_rv_pure(spots_pert, window_days=3, trading_days_per_year=252)
    np.testing.assert_allclose(rv_clean[:-1], rv_pert[:-1], equal_nan=True)


def test_pure_iv_rank_and_trailing_rv_values() -> None:
    ivs = np.array([0.10, 0.12, 0.14, 0.16, 0.13, 0.16])
    ivr, warm = compute_rolling_iv_rank_pure(ivs, lookback_days=4, min_history_days=2)

    assert np.isnan(ivr[0])
    assert ivr[1] == 100.0  # [0.10, 0.12] -> 0.12 is max
    assert ivr[3] == 100.0  # [0.10..0.16] -> 0.16 is max
    assert warm[3] is np.bool_(True)
    # At idx=4: window=[0.12, 0.14, 0.16, 0.13], min=0.12, max=0.16, curr=0.13 -> 25.0
    assert ivr[4] == pytest.approx(25.0)

    # Constant IV series avoids 0/0 division and yields 50.0
    flat_ivr, _ = compute_rolling_iv_rank_pure(
        np.array([0.15, 0.15, 0.15]), lookback_days=3, min_history_days=2
    )
    assert flat_ivr[2] == 50.0

    # Trailing RV on constant log-return series matches exact theoretical value
    daily_ret = 0.01
    spots = 24000.0 * np.exp(daily_ret * np.arange(6))
    rv = compute_trailing_rv_pure(spots, window_days=3, trading_days_per_year=252)
    assert np.isnan(rv[2])
    expected_rv = daily_ret * np.sqrt(252.0)
    np.testing.assert_allclose(rv[3:], expected_rv, rtol=1e-12)


def test_enriched_chain_and_daily_features_completeness(
    compact_strategy_config: StrategyConfig,
) -> None:
    gen = SyntheticNiftyGenerator(compact_strategy_config, start_date=date(2024, 1, 1))
    chain = gen.generate(emit_warning=False)

    enriched = enrich_chain_with_black76(chain, compact_strategy_config)
    sources = set(enriched.get_column("forward_source").unique().to_list())
    assert "FUTIDX" in sources
    assert "PCP_IMPLIED" in sources

    active_opts = enriched.filter(
        (pl.col("instrument_type") == "OPTIDX") & (pl.col("dte") > 0)
    )
    assert active_opts.get_column("implied_vol").null_count() == 0
    assert active_opts.get_column("delta").null_count() == 0
    assert active_opts.get_column("gamma").null_count() == 0
    assert active_opts.get_column("theta_per_day").null_count() == 0
    assert active_opts.get_column("vega").null_count() == 0
    assert active_opts.filter(pl.col("spot_bs_diverges_flag")).height > 0

    daily = build_daily_market_features(
        enriched, compact_strategy_config, min_iv_rank_history_days=10
    )
    assert daily.height == 45

    expected_cols = {
        "trade_date",
        "symbol",
        "underlying_spot",
        "near_fut_contract",
        "near_fut_expiry",
        "near_fut_dte",
        "near_fut_close",
        "near_fut_basis_pts",
        "near_fut_basis_pct",
        "near_fut_annualized_basis",
        "next_fut_close",
        "fut_calendar_spread_pts",
        "near_fut_price_change_pct",
        "near_fut_oi_change_contracts",
        "fut_oi_total",
        "fut_oi_change_total",
        "fut_oi_buildup_regime",
        "target_expiry",
        "target_dte",
        "atm_strike",
        "atm_iv",
        "front_weekly_atm_iv",
        "near_monthly_atm_iv",
        "iv_term_slope",
        "iv_rank",
        "iv_rank_is_warm",
        "rv_5d",
        "rv_21d",
        "rv_63d",
        "iv_rv_spread",
        "pcr_oi",
        "pcr_volume",
        "near_expiry_pcr_oi",
        "ce_oi_total",
        "pe_oi_total",
        "ce_oi_change_total",
        "pe_oi_change_total",
        "net_oi_buildup_pe_minus_ce",
    }
    assert expected_cols.issubset(set(daily.columns))

    # Basis and IV-RV spread identities hold row-by-row
    basis_diff = (
        daily.get_column("near_fut_close") - daily.get_column("underlying_spot")
    ) - daily.get_column("near_fut_basis_pts")
    assert float(basis_diff.abs().max()) < 1e-9  # type: ignore[arg-type]

    warm_rows = daily.filter(pl.col("iv_rv_spread").is_not_null())
    assert warm_rows.height > 0
    spread_err = (
        warm_rows.get_column("atm_iv") - warm_rows.get_column("rv_21d")
    ) - warm_rows.get_column("iv_rv_spread")
    assert float(spread_err.abs().max()) < 1e-12  # type: ignore[arg-type]
    assert set(daily.get_column("fut_oi_buildup_regime").unique().to_list()).issubset(
        {"UNKNOWN", "LONG_BUILDUP", "SHORT_BUILDUP", "SHORT_COVERING", "LONG_UNWINDING", "FLAT"}
    )


def test_single_expiry_futures_and_oi_buildup_regimes(
    compact_strategy_config: StrategyConfig,
) -> None:
    # Restrict synthetic chain to 1 monthly futures expiry per day to test single-row slice(1, 1)
    gen = SyntheticNiftyGenerator(compact_strategy_config, start_date=date(2024, 1, 1))
    chain = gen.generate(emit_warning=False)

    min_fut_exp = (
        chain.filter(pl.col("instrument_type") == "FUTIDX")
        .group_by("trade_date")
        .agg(pl.col("expiry_date").min().alias("keep_exp"))
    )
    single_fut_chain = (
        chain.filter(pl.col("instrument_type") == "OPTIDX")
        .vstack(
            chain.filter(pl.col("instrument_type") == "FUTIDX")
            .join(min_fut_exp, on="trade_date", how="inner")
            .filter(pl.col("expiry_date") == pl.col("keep_exp"))
            .drop("keep_exp")
        )
        .sort(
            ["trade_date", "expiry_date", "instrument_type", "strike_price", "option_type"],
            nulls_last=False,
        )
    )
    daily = build_daily_market_features(
        single_fut_chain, compact_strategy_config, min_iv_rank_history_days=10
    )
    assert daily.height == 45
    assert daily.get_column("next_fut_close").null_count() == 45


def test_constant_maturity_interpolation_on_flat_vol_chain(
    default_strategy_config: StrategyConfig,
) -> None:
    # Pure analytical total-variance checks (flat vol vs term structure)
    cm_flat, method_flat = interpolate_constant_maturity_total_variance(
        [14.0, 42.0], [0.22, 0.22], target_dte=30.0
    )
    assert method_flat == "INTERPOLATED"
    assert cm_flat == pytest.approx(0.22, abs=1e-12)

    cm_term, method_term = interpolate_constant_maturity_total_variance(
        [15.0, 45.0], [0.20, 0.26], target_dte=30.0
    )
    expected_term = float(np.sqrt((0.5 * ((0.20**2) * 15.0 + (0.26**2) * 45.0)) / 30.0))
    assert method_term == "INTERPOLATED"
    assert cm_term == pytest.approx(expected_term, abs=1e-12)

    # Full end-to-end chain test at exact flat vol = 0.22 across 14 DTE and 42 DTE expiries
    t_date = date(2024, 6, 3)
    spot = 24000.0
    r = default_strategy_config.pricing.risk_free_rate
    q = default_strategy_config.pricing.dividend_yield
    cal_days = float(default_strategy_config.pricing.calendar_days_per_year)
    flat_vol = 0.22
    strikes = np.arange(22800.0, 25250.0, 50.0)

    rows: list[dict[str, object]] = []
    for dte, exp_type in ((14, ExpiryType.WEEKLY), (42, ExpiryType.MONTHLY)):
        exp_date = t_date + timedelta(days=dte)
        t_years = dte / cal_days
        fwd = spot * float(np.exp((r - q) * t_years))

        if exp_type == ExpiryType.MONTHLY:
            rows.append(
                {
                    "trade_date": t_date,
                    "symbol": "NIFTY",
                    "contract_symbol": f"NIFTY_{exp_date.strftime('%Y%m%d')}_FUT",
                    "instrument_type": InstrumentType.FUTIDX.value,
                    "expiry_date": exp_date,
                    "expiry_type": exp_type.value,
                    "dte": dte,
                    "strike_price": None,
                    "option_type": None,
                    "open": fwd,
                    "high": fwd,
                    "low": fwd,
                    "close": fwd,
                    "settle_price": fwd,
                    "bid": fwd - 0.5,
                    "ask": fwd + 0.5,
                    "volume_contracts": 100_000,
                    "open_interest_contracts": 100_000,
                    "oi_change_contracts": 0,
                    "lot_size": 75,
                    "turnover_inr": fwd * 100_000 * 75,
                    "underlying_spot": spot,
                }
            )

        for opt_type, is_call in ((OptionType.CE, True), (OptionType.PE, False)):
            pxs = black76_price(fwd, strikes, t_years, r, flat_vol, is_call)
            exp_tag = exp_date.strftime("%Y%m%d")
            for k, px in zip(strikes, pxs, strict=True):
                px_val = float(px)
                rows.append(
                    {
                        "trade_date": t_date,
                        "symbol": "NIFTY",
                        "contract_symbol": f"NIFTY_{exp_tag}_{round(k)}_{opt_type.value}",
                        "instrument_type": InstrumentType.OPTIDX.value,
                        "expiry_date": exp_date,
                        "expiry_type": exp_type.value,
                        "dte": dte,
                        "strike_price": float(k),
                        "option_type": opt_type.value,
                        "open": px_val,
                        "high": px_val,
                        "low": px_val,
                        "close": px_val,
                        "settle_price": px_val,
                        "bid": max(0.0, px_val - 0.25),
                        "ask": px_val + 0.25,
                        "volume_contracts": 5_000,
                        "open_interest_contracts": 10_000,
                        "oi_change_contracts": 0,
                        "lot_size": 75,
                        "turnover_inr": px_val * 5_000 * 75,
                        "underlying_spot": spot,
                    }
                )

    flat_chain = pl.DataFrame(rows, schema=DERIVATIVE_TICK_POLARS_SCHEMA).sort(
        ["trade_date", "expiry_date", "instrument_type", "strike_price", "option_type"],
        nulls_last=False,
    )
    daily, report = build_daily_features_with_report(flat_chain, default_strategy_config)
    assert daily["cm_30d_method"][0] == "INTERPOLATED"
    assert daily["cm_30d_atm_iv"][0] == pytest.approx(flat_vol, abs=1e-5)
    assert daily["atm_iv"][0] == pytest.approx(flat_vol, abs=1e-5)
    assert daily["cm_30d_skew_25d"][0] == pytest.approx(0.0, abs=1e-5)
    assert daily["target_skew_25d"][0] == pytest.approx(0.0, abs=1e-5)
    assert report["quality_status"][0] == "OK"


def test_no_nan_or_null_after_warmup_and_iv_percentile(
    default_strategy_config: StrategyConfig,
) -> None:
    syn_100 = default_strategy_config.synthetic.model_copy(
        update={"num_trading_days": 100, "num_strikes_each_side": 14}
    )
    cfg = default_strategy_config.model_copy(
        update={
            "synthetic": syn_100,
            "strategy": default_strategy_config.strategy.model_copy(
                update={"iv_rank_lookback_days": 30}
            ),
        }
    )
    gen = SyntheticNiftyGenerator(cfg, start_date=date(2023, 11, 1))
    chain = gen.generate(emit_warning=False)

    daily, report = build_daily_features_with_report(
        chain, cfg, min_iv_rank_history_days=20
    )
    post_warmup = daily.filter(pl.col("iv_rank_is_warm") & pl.col("rv_63d").is_not_null())
    assert post_warmup.height >= 30

    required_float_cols = [
        "underlying_spot",
        "near_fut_close",
        "near_fut_basis_pts",
        "near_fut_basis_pct",
        "near_fut_annualized_basis",
        "atm_iv",
        "cm_30d_atm_iv",
        "target_skew_25d",
        "cm_30d_skew_25d",
        "iv_rank",
        "iv_percentile",
        "cm_30d_iv_rank",
        "cm_30d_iv_percentile",
        "rv_5d",
        "rv_21d",
        "rv_63d",
        "iv_rv_spread",
        "cm_30d_iv_rv_spread",
        "pcr_oi",
        "pcr_volume",
        "near_expiry_pcr_oi",
    ]
    for col in required_float_cols:
        series = post_warmup.get_column(col)
        assert series.null_count() == 0, f"Null found in {col}"
        assert series.is_nan().sum() == 0, f"NaN found in {col}"

    # Verify IV percentile properties on controlled series
    ivp, ivp_warm = compute_rolling_iv_percentile_pure(
        np.array([0.10, 0.12, 0.14, 0.16, 0.13, 0.09]), lookback_days=4, min_history_days=2
    )
    assert np.isnan(ivp[0])
    assert ivp[3] == pytest.approx(100.0)
    assert ivp_warm[3] is np.bool_(True)
    assert ivp[5] == pytest.approx(0.0)
    assert report.filter(pl.col("quality_status") == "OK").height == 100


def test_liquidity_filter_logging_gap_check_and_partitioned_duckdb(
    tmp_path: Path,
    default_strategy_config: StrategyConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    syn_70 = default_strategy_config.synthetic.model_copy(
        update={"num_trading_days": 70, "num_strikes_each_side": 10}
    )
    cfg = default_strategy_config.model_copy(update={"synthetic": syn_70})
    gen = SyntheticNiftyGenerator(cfg, start_date=date(2023, 11, 15))
    chain = gen.generate(emit_warning=False)

    # Inject: (a) a stale zero-volume quote, (b) an arbitrage-violating close -> IV failure,
    # and (c) drop 6 trading days in the middle to trigger a trading-day gap warning.
    dates = chain.select("trade_date").unique().sort("trade_date").get_column("trade_date")
    first_date = dates[0]
    gap_drop_dates = dates.slice(20, 6).to_list()

    modified_chain = chain.filter(~pl.col("trade_date").is_in(gap_drop_dates)).with_columns(
        pl.when(
            (pl.col("trade_date") == first_date)
            & (pl.col("instrument_type") == "OPTIDX")
            & (pl.col("dte") > 0)
            & (pl.col("option_type") == "CE")
            & (pl.col("strike_price") == pl.col("strike_price").max().over("trade_date"))
        )
        .then(0)
        .otherwise(pl.col("volume_contracts"))
        .alias("volume_contracts"),
        pl.when(
            (pl.col("trade_date") == first_date)
            & (pl.col("instrument_type") == "OPTIDX")
            & (pl.col("dte") > 0)
            & (pl.col("option_type") == "PE")
            & (pl.col("strike_price") == pl.col("strike_price").min().over("trade_date"))
        )
        .then(pl.col("underlying_spot") * 2.0)  # Exceeds black76 upper bound -> IV fails
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    modified_chain = modified_chain.with_columns(
        pl.max_horizontal("high", "close").alias("high"),
        pl.max_horizontal("ask", "close").alias("ask"),
    )

    with caplog.at_level(logging.INFO, logger="ml.data_processing.chain_features"):
        daily, report = build_daily_features_with_report(
            modified_chain,
            cfg,
            min_iv_rank_history_days=10,
            filter_config=LiquidityFilterConfig(min_volume_contracts=1),
            max_expected_calendar_gap_days=5,
        )

    assert any(
        "dropped_liquidity=" in rec.message and "iv_failures=" in rec.message
        for rec in caplog.records
    )
    assert any("trading-day gap(s)" in rec.message for rec in caplog.records)

    day0_rep = report.filter(pl.col("trade_date") == first_date)
    assert day0_rep["dropped_liquidity_rows"][0] >= 1
    assert day0_rep["iv_solver_failures"][0] >= 1

    assert report.filter(pl.col("session_gap_flag")).height == 1
    assert daily.filter(pl.col("rolling_21d_has_gap")).height >= 1

    # Direct pure gap-check verification
    g_days, g_flag, g_roll = check_trading_day_gaps_pure(
        [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 12)],
        max_expected_calendar_gap_days=5,
        rolling_window_days=2,
    )
    assert g_days.tolist() == [0, 1, 10]
    assert g_flag.tolist() == [False, False, True]
    assert g_roll.tolist() == [False, False, True]

    # Year-partitioned Parquet + DuckDB hive query across 2023 & 2024
    out_dir = tmp_path / "daily_features_pq"
    write_daily_features_parquet(daily, out_dir)
    assert (out_dir / "year=2023").is_dir()
    assert (out_dir / "year=2024").is_dir()

    duck_by_year = query_daily_features_duckdb(
        out_dir,
        """
        SELECT year, COUNT(*) AS n_days, AVG(cm_30d_atm_iv) AS avg_cm30_iv
        FROM daily_features
        GROUP BY year
        ORDER BY year
        """,
    )
    assert duck_by_year.get_column("year").to_list() == [2023, 2024]
    assert sum(duck_by_year.get_column("n_days").to_list()) == daily.height


def test_feature_layer_detects_full_sample_lookahead_leak() -> None:
    """Verify deliberate full-sample lookahead leakage in features is caught by prefix audit."""
    cfg = load_strategy_config()
    gen = SyntheticNiftyGenerator(cfg)
    raw = gen.generate(date(2024, 1, 1), date(2024, 6, 28))
    enriched = enrich_chain_with_black76(raw, cfg)

    clean_full, _ = build_daily_features_with_report(enriched, cfg, min_iv_rank_history_days=10)
    dates_sorted = clean_full.get_column("trade_date").sort().to_list()
    cutoff_date = dates_sorted[len(dates_sorted) // 2]

    trunc_raw = raw.filter(pl.col("trade_date") <= cutoff_date)
    trunc_enriched = enrich_chain_with_black76(trunc_raw, cfg)
    clean_trunc, _ = build_daily_features_with_report(
        trunc_enriched, cfg, min_iv_rank_history_days=10
    )

    # Clean causal pipeline must match prefix recomputation bit-for-bit
    clean_slice = clean_full.filter(pl.col("trade_date") <= cutoff_date)
    assert_frame_equal(clean_slice, clean_trunc)

    # Deliberately inject a classic feature-layer lookahead leak:
    # compute full-sample min/max IV rank using future observations beyond cutoff_date.
    atm_series = clean_full.get_column("atm_iv").to_numpy()
    full_min = float(np.nanmin(atm_series))
    full_max = float(np.nanmax(atm_series))
    leaked_ivr = 100.0 * (clean_full.get_column("atm_iv") - full_min) / (full_max - full_min)
    leaked_full = clean_full.with_columns(
        leaked_ivr.alias("iv_rank"),
        clean_full.get_column("atm_iv").shift(-1).alias("leaked_next_day_atm_iv"),
    )
    leaked_slice = leaked_full.filter(pl.col("trade_date") <= cutoff_date).select(
        clean_trunc.columns
    )

    # Prefix truncation comparison must detect the injected future information immediately
    max_raw = (
        (leaked_slice.get_column("iv_rank") - clean_trunc.get_column("iv_rank"))
        .drop_nulls()
        .abs()
        .max()
    )
    assert isinstance(max_raw, (int, float))
    assert float(max_raw) > 1e-6
    with pytest.raises(AssertionError):
        assert_frame_equal(leaked_slice, clean_trunc)


def test_traded_only_iv_failure_denominator_settle_pcp_and_atm_liquidity_guards(
    default_strategy_config: StrategyConfig,
) -> None:
    """Verify traded-only IV failure denominator, settle PCP outlier guard, & ATM pairing."""
    td = date(2024, 3, 14)
    exp_monthly = date(2024, 4, 25)
    exp_dead_weekly = date(2024, 4, 18)
    exp_noisy_weekly = date(2024, 3, 21)
    spot = 22000.0
    r = default_strategy_config.pricing.risk_free_rate
    q = default_strategy_config.pricing.dividend_yield
    rows: list[dict[str, object]] = []

    def _add_opt(
        *,
        exp: date,
        dte: int,
        strike: float,
        opt: str,
        close_px: float,
        settle_px: float,
        vol: int,
        oi: int = 1000,
    ) -> None:
        sym = f"NIFTY_{exp.strftime('%Y%m%d')}_{int(strike)}_{opt}"
        rows.append(
            {
                "trade_date": td,
                "symbol": "NIFTY",
                "contract_symbol": sym,
                "instrument_type": "OPTIDX",
                "expiry_date": exp,
                "expiry_type": "MONTHLY" if exp == exp_monthly else "WEEKLY",
                "dte": dte,
                "strike_price": strike,
                "option_type": opt,
                "open": settle_px,
                "high": settle_px,
                "low": settle_px,
                "close": close_px,
                "settle_price": settle_px,
                "bid": max(0.0, settle_px - 0.5),
                "ask": settle_px + 0.5,
                "volume_contracts": vol,
                "open_interest_contracts": oi,
                "oi_change_contracts": 0,
                "lot_size": 50,
                "turnover_inr": settle_px * vol * 50.0,
                "underlying_spot": spot,
            }
        )

    # Liquid Monthly: 3 ATM pairs + 8 zero-volume stale intrinsic-violating rows
    t_m = 42.0 / 365.0
    fwd_m = spot * float(np.exp((r - q) * t_m))
    rows.append(
        {
            "trade_date": td,
            "symbol": "NIFTY",
            "contract_symbol": f"NIFTY_{exp_monthly.strftime('%Y%m%d')}_FUT",
            "instrument_type": "FUTIDX",
            "expiry_date": exp_monthly,
            "expiry_type": "MONTHLY",
            "dte": 42,
            "strike_price": None,
            "option_type": None,
            "open": fwd_m,
            "high": fwd_m,
            "low": fwd_m,
            "close": fwd_m,
            "settle_price": fwd_m,
            "bid": fwd_m - 0.5,
            "ask": fwd_m + 0.5,
            "volume_contracts": 50000,
            "open_interest_contracts": 100000,
            "oi_change_contracts": 0,
            "lot_size": 50,
            "turnover_inr": fwd_m * 50000.0 * 50.0,
            "underlying_spot": spot,
        }
    )
    for k in (21900.0, 22000.0, 22100.0):
        c_px = float(black76_price(fwd_m, k, t_m, r, 0.16, True).item())
        p_px = float(black76_price(fwd_m, k, t_m, r, 0.16, False).item())
        _add_opt(
            exp=exp_monthly, dte=42, strike=k, opt="CE", close_px=c_px, settle_px=c_px, vol=250
        )
        _add_opt(
            exp=exp_monthly, dte=42, strike=k, opt="PE", close_px=p_px, settle_px=p_px, vol=250
        )
    for idx in range(8):
        _add_opt(
            exp=exp_monthly,
            dte=42,
            strike=20000.0 + 50.0 * idx,
            opt="CE",
            close_px=1.0,
            settle_px=1.0,
            vol=0,
            oi=5000,
        )

    # Dead far-OTM weekly (1 single CE traded +15% OTM -> must never be selected as ATM)
    _add_opt(
        exp=exp_dead_weekly,
        dte=35,
        strike=25300.0,
        opt="CE",
        close_px=25.0,
        settle_px=25.0,
        vol=1,
        oi=10,
    )

    # Noisy 1-pair weekly violating carry by > 2% -> PCP_IMPLIED must reject to CARRY_THEORETICAL
    _add_opt(
        exp=exp_noisy_weekly,
        dte=7,
        strike=22000.0,
        opt="CE",
        close_px=80.0,
        settle_px=80.0,
        vol=2,
        oi=20,
    )
    _add_opt(
        exp=exp_noisy_weekly,
        dte=7,
        strike=22000.0,
        opt="PE",
        close_px=650.0,
        settle_px=650.0,
        vol=2,
        oi=20,
    )

    raw_df = pl.DataFrame(rows, schema=DERIVATIVE_TICK_POLARS_SCHEMA)
    enriched = enrich_chain_with_black76(
        raw_df, default_strategy_config, price_source="settle_price"
    )

    noisy_src = (
        enriched.filter(pl.col("expiry_date") == exp_noisy_weekly)
        .get_column("forward_source")
        .unique()
        .to_list()
    )
    assert noisy_src == ["CARRY_THEORETICAL"]

    liquid_df, counts_df = filter_liquid_options(
        enriched,
        filter_config=LiquidityFilterConfig(
            min_volume_contracts=1, min_open_interest_contracts=0
        ),
        price_source="settle_price",
    )
    assert counts_df.height == 1
    assert counts_df.get_column("iv_solver_failures")[0] == 0
    assert counts_df.get_column("iv_solver_failure_rate")[0] == pytest.approx(0.0, abs=1e-12)

    per_exp, _ = compute_expiry_surface_metrics(liquid_df)
    assert exp_dead_weekly not in per_exp.get_column("expiry_date").to_list()
    assert exp_monthly in per_exp.get_column("expiry_date").to_list()
