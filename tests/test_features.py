"""Tests for chain enrichment, point-in-time IVR, IV-RV, basis, PCR, and OI buildup."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from configs import StrategyConfig
from data import SyntheticNiftyGenerator
from features import (
    build_daily_market_features,
    compute_rolling_iv_rank_pure,
    compute_trailing_rv_pure,
    enrich_chain_with_black76,
)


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
    full_features = build_daily_market_features(full_chain, cfg, min_iv_rank_history_days=15)
    sliced_full = full_features.filter(pl.col("trade_date") <= cutoff_date)

    # 2) Truncated chain containing only history up to cutoff_date
    truncated_chain = full_chain.filter(pl.col("trade_date") <= cutoff_date)
    truncated_features = build_daily_market_features(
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
