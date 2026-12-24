"""Point-in-time NSE option chain enrichment, surface metrics, quality audit, and Parquet I/O.

All rolling computations (IV Rank, IV Percentile, constant-maturity total-variance
interpolation, 25-delta skew, realized volatility, IV-RV spread, basis, PCR, and
OI buildup) are strictly causal: features at ``trade_date = t`` depend solely on
market data with ``trade_date <= t``.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.market_data import validate_eod_chain_frame
from core.contracts.models import StrategyConfig
from core.contracts.processing import LiquidityFilterConfig
from ml.data_processing.pricing import (
    black76_greeks,
    compare_black76_vs_spot_bs,
    implied_volatility_from_config,
)

logger = logging.getLogger(__name__)

DEFAULT_CONSTANT_MATURITY_DAYS: float = 30.0
DEFAULT_MAX_CALENDAR_GAP_DAYS: int = 5
DEFAULT_MAX_IV_FAIL_RATE_WARN: float = 0.25
DEFAULT_LIQUIDITY_FILTER = LiquidityFilterConfig()
_DELTA_25_TARGET: float = 0.25
_DELTA_WING_MIN: float = 0.12
_DELTA_WING_MAX: float = 0.38


def compute_rolling_iv_rank_pure(
    atm_iv: npt.ArrayLike,
    lookback_days: int,
    *,
    min_history_days: int = 20,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Compute strictly causal rolling IV Rank over a trailing ``lookback_days`` window.

    Operates purely on a 1D NumPy array with no pandas or global state so it can be
    directly ported to Rust/C++20. For index ``i``, only ``atm_iv[:i + 1]`` is read.
    """
    if lookback_days < 2:
        raise ValueError("lookback_days must be >= 2.")
    if min_history_days < 1 or min_history_days > lookback_days:
        raise ValueError("min_history_days must satisfy 1 <= min_history_days <= lookback_days.")

    series = np.asarray(atm_iv, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"atm_iv must be 1D, got shape {series.shape}.")

    n = series.shape[0]
    iv_rank = np.full(n, np.nan, dtype=np.float64)
    is_warm = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        curr = series[i]
        if not np.isfinite(curr):
            continue
        start = max(0, i - lookback_days + 1)
        window = series[start : i + 1]
        finite_vals = window[np.isfinite(window)]
        count = finite_vals.shape[0]
        if count < min_history_days:
            continue
        iv_min = float(np.min(finite_vals))
        iv_max = float(np.max(finite_vals))
        if iv_max > iv_min:
            iv_rank[i] = float(np.clip(100.0 * (curr - iv_min) / (iv_max - iv_min), 0.0, 100.0))
        else:
            iv_rank[i] = 50.0
        is_warm[i] = count >= lookback_days

    return iv_rank, is_warm


def compute_rolling_iv_percentile_pure(
    atm_iv: npt.ArrayLike,
    lookback_days: int,
    *,
    min_history_days: int = 20,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Compute strictly causal rolling IV Percentile over a trailing ``lookback_days`` window.

    Uses mid-rank empirical percentile over prior finite observations in the trailing
    window: ``100 * (count(prior < curr) + 0.5 * count(prior == curr)) / len(prior)``.
    For index ``i``, only ``atm_iv[:i + 1]`` is read.
    """
    if lookback_days < 2:
        raise ValueError("lookback_days must be >= 2.")
    if min_history_days < 2 or min_history_days > lookback_days:
        raise ValueError("min_history_days must satisfy 2 <= min_history_days <= lookback_days.")

    series = np.asarray(atm_iv, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"atm_iv must be 1D, got shape {series.shape}.")

    n = series.shape[0]
    iv_pct = np.full(n, np.nan, dtype=np.float64)
    is_warm = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        curr = series[i]
        if not np.isfinite(curr):
            continue
        start = max(0, i - lookback_days + 1)
        window = series[start : i + 1]
        finite_vals = window[np.isfinite(window)]
        count = finite_vals.shape[0]
        if count < min_history_days:
            continue
        # Last finite value in causal window ending at i is curr itself
        prior = finite_vals[:-1]
        if prior.shape[0] == 0:
            continue
        less_count = float(np.sum(prior < curr))
        equal_count = float(np.sum(prior == curr))
        iv_pct[i] = float(
            np.clip(100.0 * (less_count + 0.5 * equal_count) / float(prior.shape[0]), 0.0, 100.0)
        )
        is_warm[i] = count >= lookback_days

    return iv_pct, is_warm


def compute_trailing_rv_pure(
    spot_closes: npt.ArrayLike,
    window_days: int,
    *,
    trading_days_per_year: int = 252,
) -> npt.NDArray[np.float64]:
    """Compute strictly causal trailing annualized realized volatility from spot closes.

    Uses zero-mean root-mean-square log returns over ``[t - window_days + 1, t]``.
    Returns ``NaN`` until ``window_days`` daily log returns are available.
    """
    if window_days < 1:
        raise ValueError("window_days must be >= 1.")
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    spots = np.asarray(spot_closes, dtype=np.float64)
    if spots.ndim != 1:
        raise ValueError(f"spot_closes must be 1D, got shape {spots.shape}.")

    n = spots.shape[0]
    rv = np.full(n, np.nan, dtype=np.float64)
    if n <= window_days:
        return rv

    log_ret = np.full(n, np.nan, dtype=np.float64)
    valid_pair = (
        (spots[1:] > 0.0)
        & (spots[:-1] > 0.0)
        & np.isfinite(spots[1:])
        & np.isfinite(spots[:-1])
    )
    safe_prev = np.where(valid_pair, spots[:-1], 1.0)
    log_ret[1:] = np.where(valid_pair, np.log(spots[1:] / safe_prev), np.nan)

    ann = float(trading_days_per_year)
    for i in range(window_days, n):
        win = log_ret[i - window_days + 1 : i + 1]
        if np.all(np.isfinite(win)):
            rv[i] = float(np.sqrt(ann * np.mean(win * win)))

    return rv


def check_trading_day_gaps_pure(
    trade_dates: Sequence[date],
    *,
    max_expected_calendar_gap_days: int = DEFAULT_MAX_CALENDAR_GAP_DAYS,
    rolling_window_days: int = 21,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Detect abnormal calendar gaps across ordered trading dates for rolling-window safety.

    Returns:
        ``(calendar_gap_days, session_gap_flag, rolling_window_has_gap)`` all causal
        at each index ``i``.
    """
    if max_expected_calendar_gap_days < 1:
        raise ValueError("max_expected_calendar_gap_days must be >= 1.")
    if rolling_window_days < 1:
        raise ValueError("rolling_window_days must be >= 1.")

    n = len(trade_dates)
    gaps = np.zeros(n, dtype=np.int32)
    session_gap_flag = np.zeros(n, dtype=np.bool_)
    rolling_has_gap = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return gaps, session_gap_flag, rolling_has_gap

    for i in range(1, n):
        delta_days = (trade_dates[i] - trade_dates[i - 1]).days
        if delta_days < 0:
            raise ValueError("trade_dates must be sorted in non-decreasing chronological order.")
        gaps[i] = delta_days
        if delta_days > max_expected_calendar_gap_days:
            session_gap_flag[i] = True

    for i in range(n):
        start = max(0, i - rolling_window_days + 1)
        rolling_has_gap[i] = bool(np.any(session_gap_flag[start : i + 1]))

    return gaps, session_gap_flag, rolling_has_gap


def interpolate_constant_maturity_total_variance(
    dtes: npt.ArrayLike,
    ivs: npt.ArrayLike,
    target_dte: float = DEFAULT_CONSTANT_MATURITY_DAYS,
) -> tuple[float, str]:
    """Interpolate implied volatility at ``target_dte`` via linear total variance ``sigma^2 * dte``.

    Guarantees flat-vol invariance (constant ``sigma_0`` across maturities returns
    ``sigma_0`` exactly) and strictly positive variance across convex combinations.
    Falls back to flat boundary clamping when ``target_dte`` lies outside observed tenors.
    """
    if target_dte <= 0.0:
        raise ValueError("target_dte must be positive.")

    d_arr = np.asarray(dtes, dtype=np.float64)
    v_arr = np.asarray(ivs, dtype=np.float64)
    valid = np.isfinite(d_arr) & np.isfinite(v_arr) & (d_arr > 0.0) & (v_arr > 0.0)
    if not np.any(valid):
        return float("nan"), "UNAVAILABLE"

    d_v = d_arr[valid]
    v_v = v_arr[valid]
    order = np.argsort(d_v)
    d_sorted = d_v[order]
    v_sorted = v_v[order]

    exact_mask = np.isclose(d_sorted, target_dte, rtol=0.0, atol=1e-9)
    if np.any(exact_mask):
        return float(np.mean(v_sorted[exact_mask])), "EXACT"

    below = d_sorted < target_dte
    above = d_sorted > target_dte
    if np.any(below) and np.any(above):
        idx_lo = int(np.flatnonzero(below)[-1])
        idx_hi = int(np.flatnonzero(above)[0])
        d1, v1 = float(d_sorted[idx_lo]), float(v_sorted[idx_lo])
        d2, v2 = float(d_sorted[idx_hi]), float(v_sorted[idx_hi])
        w1 = (v1 * v1) * d1
        w2 = (v2 * v2) * d2
        alpha = (target_dte - d1) / (d2 - d1)
        w_target = (1.0 - alpha) * w1 + alpha * w2
        return float(np.sqrt(max(w_target, 0.0) / target_dte)), "INTERPOLATED"

    if np.all(above):
        return float(v_sorted[0]), "BOUNDARY_CLAMP"
    return float(v_sorted[-1]), "BOUNDARY_CLAMP"


def _infer_forward_curve_frame(
    chain_df: pl.DataFrame,
    config: StrategyConfig,
    *,
    price_source: Literal["close", "settle_price", "mid"],
) -> pl.DataFrame:
    """Resolve same-day forward price ``F`` per ``(trade_date, expiry_date)`` without lookahead.

    Priority order per ``(trade_date, expiry_date)``:
      1. Observed monthly ``FUTIDX`` contract price (``FUTIDX``).
      2. Put-call parity implied forward from near-ATM CE/PE pairs (``PCP_IMPLIED``),
         preferring actively traded (``volume_contracts > 0``) pairs cleanly over stale rows.
      3. Theoretical cost-of-carry forward ``spot * exp((r - q) * T)`` (``CARRY_THEORETICAL``).
    """
    r = config.pricing.risk_free_rate
    q = config.pricing.dividend_yield
    cal_days = float(config.pricing.calendar_days_per_year)

    price_expr = (
        pl.when((pl.col("bid") > 0.0) & (pl.col("ask") >= pl.col("bid")))
        .then(0.5 * (pl.col("bid") + pl.col("ask")))
        .otherwise(pl.col("close"))
        if price_source == "mid"
        else (pl.col("settle_price") if price_source == "settle_price" else pl.col("close"))
    )

    fut_forwards = (
        chain_df.filter(pl.col("instrument_type") == "FUTIDX")
        .with_columns(price_expr.alias("_fut_px"))
        .group_by(["trade_date", "expiry_date"])
        .agg(pl.col("_fut_px").first().alias("fut_forward"))
    )

    opt_quotes = chain_df.filter(pl.col("instrument_type") == "OPTIDX").with_columns(
        price_expr.alias("ref_px")
    )
    calls = opt_quotes.filter(pl.col("option_type") == "CE").select(
        [
            "trade_date",
            "expiry_date",
            "dte",
            "strike_price",
            "underlying_spot",
            pl.col("volume_contracts").alias("ce_vol"),
            pl.col("ref_px").alias("ce_px"),
        ]
    )
    puts = opt_quotes.filter(pl.col("option_type") == "PE").select(
        [
            "trade_date",
            "expiry_date",
            "strike_price",
            pl.col("volume_contracts").alias("pe_vol"),
            pl.col("ref_px").alias("pe_px"),
        ]
    )

    pcp_band_tol = 0.015
    paired = (
        calls.join(puts, on=["trade_date", "expiry_date", "strike_price"], how="inner")
        .filter((pl.col("ce_px") > 0.0) & (pl.col("pe_px") > 0.0))
        .with_columns(
            (pl.col("strike_price") - pl.col("underlying_spot")).abs().alias("abs_moneyness"),
            (
                pl.col("strike_price")
                + ((pl.col("dte").cast(pl.Float64) / cal_days) * r).exp()
                * (pl.col("ce_px") - pl.col("pe_px"))
            ).alias("pcp_f"),
            (
                pl.col("underlying_spot")
                * (((pl.col("dte").cast(pl.Float64) / cal_days) * (r - q)).exp())
            ).alias("carry_f"),
            ((pl.col("ce_vol") > 0) & (pl.col("pe_vol") > 0)).alias("both_traded"),
        )
        .filter(
            (pl.col("pcp_f") > 0.0)
            & (pl.col("carry_f") > 0.0)
            & (((pl.col("pcp_f") - pl.col("carry_f")).abs() / pl.col("carry_f")) <= pcp_band_tol)
        )
        .sort(["trade_date", "expiry_date", "abs_moneyness"])
    )
    pcp_liquid = (
        paired.filter(pl.col("both_traded"))
        .group_by(["trade_date", "expiry_date"])
        .agg(
            pl.len().alias("_pcp_pair_count"),
            pl.col("pcp_f").head(5).median().alias("pcp_liquid_forward"),
        )
        .filter(pl.col("_pcp_pair_count") >= 2)
        .drop("_pcp_pair_count")
    )

    expiries = (
        chain_df.select(["trade_date", "expiry_date", "dte", "underlying_spot"])
        .unique(subset=["trade_date", "expiry_date"])
        .join(fut_forwards, on=["trade_date", "expiry_date"], how="left")
        .join(pcp_liquid, on=["trade_date", "expiry_date"], how="left")
        .with_columns(
            pl.col("pcp_liquid_forward").alias("pcp_forward"),
            (
                pl.col("underlying_spot")
                * (((pl.col("dte").cast(pl.Float64) / cal_days) * (r - q)).exp())
            ).alias("carry_forward"),
        )
        .with_columns(
            pl.coalesce(["fut_forward", "pcp_forward", "carry_forward"]).alias("forward_price"),
            pl.when(pl.col("fut_forward").is_not_null())
            .then(pl.lit("FUTIDX"))
            .when(pl.col("pcp_forward").is_not_null())
            .then(pl.lit("PCP_IMPLIED"))
            .otherwise(pl.lit("CARRY_THEORETICAL"))
            .alias("forward_source"),
        )
        .select(["trade_date", "expiry_date", "forward_price", "forward_source"])
    )
    return expiries


def enrich_chain_with_black76(
    chain_df: pl.DataFrame,
    config: StrategyConfig,
    *,
    price_source: Literal["close", "settle_price", "mid"] = "close",
) -> pl.DataFrame:
    """Attach Black-76 forward prices, IVs, Greeks, and spot-BS divergence flags to an EOD chain.

    Every quantity is computed strictly within each ``(trade_date, expiry_date)``.
    """
    validated = validate_eod_chain_frame(chain_df)
    if validated.height == 0:
        return validated.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("forward_price"),
            pl.lit(None, dtype=pl.String).alias("forward_source"),
            pl.lit(None, dtype=pl.Float64).alias("time_to_expiry_years"),
            pl.lit(None, dtype=pl.Float64).alias("implied_vol"),
            pl.lit(None, dtype=pl.Float64).alias("delta"),
            pl.lit(None, dtype=pl.Float64).alias("gamma"),
            pl.lit(None, dtype=pl.Float64).alias("theta_annual"),
            pl.lit(None, dtype=pl.Float64).alias("theta_per_day"),
            pl.lit(None, dtype=pl.Float64).alias("vega"),
            pl.lit(None, dtype=pl.Float64).alias("vega_per_pct"),
            pl.lit(None, dtype=pl.Boolean).alias("spot_bs_diverges_flag"),
        )

    cal_days = float(config.pricing.calendar_days_per_year)
    forward_map = _infer_forward_curve_frame(validated, config, price_source=price_source)

    base = validated.join(forward_map, on=["trade_date", "expiry_date"], how="left").with_columns(
        (pl.col("dte").cast(pl.Float64) / cal_days).alias("time_to_expiry_years")
    )

    is_opt_mask = (base.get_column("instrument_type") == "OPTIDX").to_numpy()
    n = base.height

    implied_vol = np.full(n, np.nan, dtype=np.float64)
    delta = np.full(n, np.nan, dtype=np.float64)
    gamma = np.full(n, np.nan, dtype=np.float64)
    theta_annual = np.full(n, np.nan, dtype=np.float64)
    theta_per_day = np.full(n, np.nan, dtype=np.float64)
    vega = np.full(n, np.nan, dtype=np.float64)
    vega_per_pct = np.full(n, np.nan, dtype=np.float64)
    diverges_flag = np.zeros(n, dtype=np.bool_)

    if np.any(is_opt_mask):
        opt_idx = np.flatnonzero(is_opt_mask)
        if price_source == "mid":
            bid_arr = base.get_column("bid").to_numpy()[opt_idx]
            ask_arr = base.get_column("ask").to_numpy()[opt_idx]
            close_arr = base.get_column("close").to_numpy()[opt_idx]
            valid_quote = (bid_arr > 0.0) & (ask_arr >= bid_arr)
            mkt_px = np.where(valid_quote, 0.5 * (bid_arr + ask_arr), close_arr)
        elif price_source == "settle_price":
            mkt_px = base.get_column("settle_price").to_numpy()[opt_idx]
        else:
            mkt_px = base.get_column("close").to_numpy()[opt_idx]

        fwd_opt = base.get_column("forward_price").to_numpy()[opt_idx]
        strike_opt = base.get_column("strike_price").fill_null(0.0).to_numpy()[opt_idx]
        t_opt = base.get_column("time_to_expiry_years").to_numpy()[opt_idx]
        spot_opt = base.get_column("underlying_spot").to_numpy()[opt_idx]
        is_call_opt = (base.get_column("option_type").fill_null("") == "CE").to_numpy()[opt_idx]

        iv_opt = implied_volatility_from_config(
            market_price=mkt_px,
            forward=fwd_opt,
            strike=strike_opt,
            time_to_expiry_years=t_opt,
            is_call=is_call_opt,
            pricing_config=config.pricing,
        )
        greeks_opt = black76_greeks(
            forward=fwd_opt,
            strike=strike_opt,
            time_to_expiry_years=t_opt,
            risk_free_rate=config.pricing.risk_free_rate,
            vol=iv_opt,
            is_call=is_call_opt,
            calendar_days_per_year=config.pricing.calendar_days_per_year,
        )
        spot_div = compare_black76_vs_spot_bs(
            spot=spot_opt,
            forward=fwd_opt,
            strike=strike_opt,
            time_to_expiry_years=t_opt,
            risk_free_rate=config.pricing.risk_free_rate,
            dividend_yield=config.pricing.dividend_yield,
            vol=iv_opt,
            is_call=is_call_opt,
        )
        if np.any(spot_div.diverges_mask):
            logger.info(
                "Black-76 vs spot-BS divergence flagged on %d/%d option rows "
                "(max_delta_diff=%.6f, max_naive_price_diff=%.4f).",
                int(np.sum(spot_div.diverges_mask)),
                len(opt_idx),
                spot_div.max_abs_delta_diff,
                spot_div.max_abs_price_diff_naive_spot,
            )

        implied_vol[opt_idx] = iv_opt
        delta[opt_idx] = greeks_opt.delta
        gamma[opt_idx] = greeks_opt.gamma
        theta_annual[opt_idx] = greeks_opt.theta
        theta_per_day[opt_idx] = greeks_opt.theta_per_day
        vega[opt_idx] = greeks_opt.vega
        vega_per_pct[opt_idx] = greeks_opt.vega_per_pct
        diverges_flag[opt_idx] = spot_div.diverges_mask

    return base.with_columns(
        pl.Series("implied_vol", implied_vol).fill_nan(None),
        pl.Series("delta", delta).fill_nan(None),
        pl.Series("gamma", gamma).fill_nan(None),
        pl.Series("theta_annual", theta_annual).fill_nan(None),
        pl.Series("theta_per_day", theta_per_day).fill_nan(None),
        pl.Series("vega", vega).fill_nan(None),
        pl.Series("vega_per_pct", vega_per_pct).fill_nan(None),
        pl.Series("spot_bs_diverges_flag", diverges_flag),
    )


def filter_liquid_options(
    enriched_df: pl.DataFrame,
    *,
    filter_config: LiquidityFilterConfig = DEFAULT_LIQUIDITY_FILTER,
    price_source: Literal["close", "settle_price", "mid"] = "close",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Filter illiquid/stale option rows prior to ATM and skew fitting and log per-day stats.

    Counts IV-solver failures strictly over actively traded options matching
    ``quality.py`` (``dte >= min_dte``, ``volume_contracts >= min_volume_contracts``,
    and positive reference price), preventing untraded stale deep-ITM quotes from
    inflating the failure rate denominator.
    """
    ref_px_expr = (
        pl.when((pl.col("bid") > 0.0) & (pl.col("ask") >= pl.col("bid")))
        .then(0.5 * (pl.col("bid") + pl.col("ask")))
        .otherwise(pl.col("close"))
        if price_source == "mid"
        else (pl.col("settle_price") if price_source == "settle_price" else pl.col("close"))
    )
    mid_quote = 0.5 * (pl.col("bid") + pl.col("ask"))
    rel_spread_expr = (
        pl.when(mid_quote > 0.0)
        .then((pl.col("ask") - pl.col("bid")) / mid_quote)
        .otherwise(float("inf"))
    )

    quote_ok_expr = (
        (pl.col("ask") >= pl.col("bid")) & (pl.col("bid") >= 0.0) & (pl.col("ask") > 0.0)
        if filter_config.require_valid_quote
        else pl.lit(True)
    )

    opts = enriched_df.filter(pl.col("instrument_type") == "OPTIDX").with_columns(
        ref_px_expr.alias("_ref_px"),
        rel_spread_expr.alias("_rel_spread"),
    )

    settle_div_ok_expr = (
        pl.when(pl.col("close") > 0.0)
        .then(
            ((pl.col("settle_price") - pl.col("close")).abs() / pl.col("close"))
            <= float(filter_config.max_settle_close_divergence_pct)
        )
        .otherwise(True)
        if (
            price_source == "settle_price"
            and filter_config.max_settle_close_divergence_pct is not None
        )
        else pl.lit(True)
    )

    liquid_cond = (
        (pl.col("dte") >= filter_config.min_dte)
        & (pl.col("_ref_px") >= filter_config.min_price_inr)
        & (pl.col("volume_contracts") >= filter_config.min_volume_contracts)
        & (pl.col("open_interest_contracts") >= filter_config.min_open_interest_contracts)
        & (pl.col("_rel_spread") <= filter_config.max_relative_spread)
        & quote_ok_expr
        & settle_div_ok_expr
        & pl.col("implied_vol").is_not_null()
        & pl.col("delta").is_not_null()
        & pl.col("forward_price").is_not_null()
    )

    active_traded_cond = (
        (pl.col("dte") >= filter_config.min_dte)
        & (pl.col("volume_contracts") >= filter_config.min_volume_contracts)
        & (pl.col("_ref_px") > 0.0)
    )
    iv_fail_cond = active_traded_cond & pl.col("implied_vol").is_null()
    liq_drop_cond = (pl.col("dte") >= filter_config.min_dte) & (~iv_fail_cond) & (~liquid_cond)

    per_day_counts = (
        enriched_df.group_by("trade_date")
        .agg(
            pl.len().cast(pl.Int64).alias("total_rows"),
            (pl.col("instrument_type") == "FUTIDX").sum().cast(pl.Int64).alias("fut_rows"),
            (pl.col("instrument_type") == "OPTIDX").sum().cast(pl.Int64).alias("opt_rows"),
            (
                (pl.col("instrument_type") == "OPTIDX")
                & (pl.col("dte") >= filter_config.min_dte)
                & (pl.col("volume_contracts") >= filter_config.min_volume_contracts)
                & (ref_px_expr > 0.0)
            )
            .sum()
            .cast(pl.Int64)
            .alias("active_opt_rows"),
            pl.col("spot_bs_diverges_flag")
            .fill_null(False)
            .sum()
            .cast(pl.Int64)
            .alias("spot_bs_divergence_rows"),
        )
        .join(
            opts.group_by("trade_date").agg(
                iv_fail_cond.sum().cast(pl.Int64).alias("iv_solver_failures"),
                liq_drop_cond.sum().cast(pl.Int64).alias("dropped_liquidity_rows"),
                liquid_cond.sum().cast(pl.Int64).alias("retained_liquid_opt_rows"),
            ),
            on="trade_date",
            how="left",
        )
        .with_columns(
            pl.col("iv_solver_failures").fill_null(0),
            pl.col("dropped_liquidity_rows").fill_null(0),
            pl.col("retained_liquid_opt_rows").fill_null(0),
        )
        .with_columns(
            pl.when(pl.col("active_opt_rows") > 0)
            .then(
                pl.col("iv_solver_failures").cast(pl.Float64)
                / pl.col("active_opt_rows").cast(pl.Float64)
            )
            .otherwise(0.0)
            .alias("iv_solver_failure_rate")
        )
        .sort("trade_date")
    )

    for row in per_day_counts.iter_rows(named=True):
        t_date = row["trade_date"]
        dropped = int(row["dropped_liquidity_rows"])
        iv_fail = int(row["iv_solver_failures"])
        retained = int(row["retained_liquid_opt_rows"])
        fail_rate = float(row["iv_solver_failure_rate"])
        logger.info(
            "trade_date=%s | active_opts=%d | dropped_liquidity=%d | iv_failures=%d | retained=%d",
            t_date,
            int(row["active_opt_rows"]),
            dropped,
            iv_fail,
            retained,
        )
        if retained == 0 or fail_rate > DEFAULT_MAX_IV_FAIL_RATE_WARN:
            logger.warning(
                "Data quality degradation on trade_date=%s: retained=%d, iv_failure_rate=%.2f%%",
                t_date,
                retained,
                fail_rate * 100.0,
            )

    liquid_opts = opts.filter(liquid_cond).drop(["_ref_px", "_rel_spread"])
    return liquid_opts, per_day_counts


def _extract_target_delta_iv(
    deltas: npt.NDArray[np.float64],
    ivs: npt.NDArray[np.float64],
    target_abs_delta: float,
    *,
    is_call: bool,
) -> float:
    """Interpolate IV at ``+target_abs_delta`` (CE) or ``-target_abs_delta`` (PE) cleanly."""
    if deltas.shape[0] == 0:
        return float("nan")
    target = target_abs_delta if is_call else -target_abs_delta
    order = np.argsort(deltas)
    d_s = deltas[order]
    v_s = ivs[order]

    min_d = float(d_s[0])
    max_d = float(d_s[-1])
    low_bound = _DELTA_WING_MIN if is_call else -_DELTA_WING_MAX
    high_bound = _DELTA_WING_MAX if is_call else -_DELTA_WING_MIN
    if max_d < low_bound or min_d > high_bound:
        return float("nan")

    return float(np.interp(target, d_s, v_s))


def compute_expiry_surface_metrics(
    liquid_opt_df: pl.DataFrame,
    *,
    target_cm_days: float = DEFAULT_CONSTANT_MATURITY_DAYS,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute per-expiry ATM IV and 25-delta skew plus daily constant-maturity metrics.

    Note:
        25-delta put-call skew is defined as ``iv_25d_put - iv_25d_call`` (positive
        when OTM puts trade richer than OTM calls).
    """
    if liquid_opt_df.height == 0:
        empty_per_exp = pl.DataFrame(
            schema={
                "trade_date": pl.Date(),
                "expiry_date": pl.Date(),
                "expiry_type": pl.String(),
                "dte": pl.Int32(),
                "atm_strike_cand": pl.Float64(),
                "expiry_atm_iv": pl.Float64(),
                "iv_25d_call": pl.Float64(),
                "iv_25d_put": pl.Float64(),
                "skew_25d": pl.Float64(),
            }
        )
        empty_cm = pl.DataFrame(
            schema={
                "trade_date": pl.Date(),
                "cm_30d_atm_iv": pl.Float64(),
                "cm_30d_iv_25d_put": pl.Float64(),
                "cm_30d_iv_25d_call": pl.Float64(),
                "cm_30d_skew_25d": pl.Float64(),
                "cm_30d_method": pl.String(),
                "valid_expiries_count": pl.Int64(),
            }
        )
        return empty_per_exp, empty_cm

    with_dist = liquid_opt_df.with_columns(
        (pl.col("strike_price") - pl.col("forward_price")).abs().alias("abs_fwd_dist"),
        (
            (pl.col("strike_price") - pl.col("forward_price")).abs()
            / pl.col("forward_price").clip(lower_bound=1.0)
        ).alias("rel_fwd_dist"),
    )

    near_atm_paired = (
        with_dist.filter(pl.col("rel_fwd_dist") <= 0.02)
        .group_by(["trade_date", "expiry_date", "strike_price"])
        .agg(
            (pl.col("option_type") == "CE").any().alias("_has_ce"),
            (pl.col("option_type") == "PE").any().alias("_has_pe"),
            pl.col("abs_fwd_dist").first().alias("_abs_dist"),
        )
        .sort(["trade_date", "expiry_date", "_abs_dist", "strike_price"])
        .group_by(["trade_date", "expiry_date"], maintain_order=True)
        .agg(
            pl.col("_has_ce").any().alias("_exp_has_ce"),
            pl.col("_has_pe").any().alias("_exp_has_pe"),
            pl.col("strike_price").filter(pl.col("_has_ce") & pl.col("_has_pe")).first().alias(
                "_paired_atm_k"
            ),
        )
        .filter(
            pl.col("_exp_has_ce")
            & pl.col("_exp_has_pe")
            & pl.col("_paired_atm_k").is_not_null()
        )
        .select(["trade_date", "expiry_date", pl.col("_paired_atm_k").alias("atm_strike_cand")])
    )

    with_dist = with_dist.join(
        near_atm_paired, on=["trade_date", "expiry_date"], how="inner"
    ).sort(["trade_date", "expiry_date", "abs_fwd_dist", "strike_price"])

    per_expiry_atm = with_dist.group_by(["trade_date", "expiry_date", "expiry_type", "dte"]).agg(
        pl.col("atm_strike_cand").first().alias("atm_strike_cand"),
        pl.col("implied_vol")
        .filter(pl.col("strike_price") == pl.col("atm_strike_cand"))
        .mean()
        .alias("expiry_atm_iv"),
    )

    skew_rows: list[dict[str, object]] = []
    for (t_date, exp_date), grp in with_dist.group_by(
        ["trade_date", "expiry_date"], maintain_order=True
    ):
        ce_grp = grp.filter(pl.col("option_type") == "CE")
        pe_grp = grp.filter(pl.col("option_type") == "PE")
        iv_25c = _extract_target_delta_iv(
            ce_grp.get_column("delta").to_numpy(),
            ce_grp.get_column("implied_vol").to_numpy(),
            _DELTA_25_TARGET,
            is_call=True,
        )
        iv_25p = _extract_target_delta_iv(
            pe_grp.get_column("delta").to_numpy(),
            pe_grp.get_column("implied_vol").to_numpy(),
            _DELTA_25_TARGET,
            is_call=False,
        )
        skew = iv_25p - iv_25c if (np.isfinite(iv_25p) and np.isfinite(iv_25c)) else float("nan")
        skew_rows.append(
            {
                "trade_date": t_date,
                "expiry_date": exp_date,
                "iv_25d_call": None if np.isnan(iv_25c) else iv_25c,
                "iv_25d_put": None if np.isnan(iv_25p) else iv_25p,
                "skew_25d": None if np.isnan(skew) else skew,
            }
        )

    skew_df = pl.DataFrame(
        skew_rows,
        schema={
            "trade_date": pl.Date(),
            "expiry_date": pl.Date(),
            "iv_25d_call": pl.Float64(),
            "iv_25d_put": pl.Float64(),
            "skew_25d": pl.Float64(),
        },
    )

    per_expiry = (
        per_expiry_atm.join(skew_df, on=["trade_date", "expiry_date"], how="left")
        .filter(pl.col("expiry_atm_iv").is_not_null())
        .sort(["trade_date", "dte"])
    )

    cm_rows: list[dict[str, object]] = []
    for (t_date,), day_grp in per_expiry.group_by(["trade_date"], maintain_order=True):
        dtes = day_grp.get_column("dte").to_numpy()
        atm_ivs = day_grp.get_column("expiry_atm_iv").fill_null(np.nan).to_numpy()
        put_25_ivs = day_grp.get_column("iv_25d_put").fill_null(np.nan).to_numpy()
        call_25_ivs = day_grp.get_column("iv_25d_call").fill_null(np.nan).to_numpy()

        cm_atm, cm_method = interpolate_constant_maturity_total_variance(
            dtes, atm_ivs, target_dte=target_cm_days
        )
        cm_25p, _ = interpolate_constant_maturity_total_variance(
            dtes, put_25_ivs, target_dte=target_cm_days
        )
        cm_25c, _ = interpolate_constant_maturity_total_variance(
            dtes, call_25_ivs, target_dte=target_cm_days
        )
        cm_skew = cm_25p - cm_25c if (np.isfinite(cm_25p) and np.isfinite(cm_25c)) else float("nan")
        cm_rows.append(
            {
                "trade_date": t_date,
                "cm_30d_atm_iv": None if np.isnan(cm_atm) else cm_atm,
                "cm_30d_iv_25d_put": None if np.isnan(cm_25p) else cm_25p,
                "cm_30d_iv_25d_call": None if np.isnan(cm_25c) else cm_25c,
                "cm_30d_skew_25d": None if np.isnan(cm_skew) else cm_skew,
                "cm_30d_method": cm_method,
                "valid_expiries_count": int(day_grp.height),
            }
        )

    cm_df = pl.DataFrame(
        cm_rows,
        schema={
            "trade_date": pl.Date(),
            "cm_30d_atm_iv": pl.Float64(),
            "cm_30d_iv_25d_put": pl.Float64(),
            "cm_30d_iv_25d_call": pl.Float64(),
            "cm_30d_skew_25d": pl.Float64(),
            "cm_30d_method": pl.String(),
            "valid_expiries_count": pl.Int64(),
        },
    )
    return per_expiry, cm_df


def _select_daily_atm_iv_and_skew(
    per_expiry: pl.DataFrame,
    cm_df: pl.DataFrame,
    config: StrategyConfig,
) -> pl.DataFrame:
    """Select target/front/monthly ATM IVs and attach constant-maturity and 25d skew metrics."""
    dte_min = config.strategy.target_entry_dte_min
    dte_max = config.strategy.target_entry_dte_max
    dte_mid = 0.5 * (dte_min + dte_max)
    exit_dte = config.exit_rules.exit_dte

    target_expiry_df = (
        per_expiry.with_columns(
            pl.when((pl.col("dte") >= dte_min) & (pl.col("dte") <= dte_max))
            .then(0)
            .when(pl.col("dte") > exit_dte)
            .then(1)
            .otherwise(2)
            .alias("tenor_priority"),
            (pl.col("dte").cast(pl.Float64) - dte_mid).abs().alias("mid_dist"),
        )
        .sort(["trade_date", "tenor_priority", "mid_dist", "dte"])
        .group_by("trade_date")
        .agg(
            pl.col("expiry_date").first().alias("target_expiry"),
            pl.col("dte").first().alias("target_dte"),
            pl.col("atm_strike_cand").first().alias("atm_strike"),
            pl.col("expiry_atm_iv").first().alias("atm_iv"),
            pl.col("iv_25d_call").first().alias("target_iv_25d_call"),
            pl.col("iv_25d_put").first().alias("target_iv_25d_put"),
            pl.col("skew_25d").first().alias("target_skew_25d"),
        )
    )

    front_weekly_df = (
        per_expiry.sort(["trade_date", "dte"])
        .group_by("trade_date")
        .agg(pl.col("expiry_atm_iv").first().alias("front_weekly_atm_iv"))
    )

    near_monthly_df = (
        per_expiry.filter(pl.col("expiry_type") == "MONTHLY")
        .sort(["trade_date", "dte"])
        .group_by("trade_date")
        .agg(pl.col("expiry_atm_iv").first().alias("near_monthly_atm_iv"))
    )

    return (
        target_expiry_df.join(front_weekly_df, on="trade_date", how="left")
        .join(near_monthly_df, on="trade_date", how="left")
        .join(cm_df, on="trade_date", how="left")
        .with_columns(
            (pl.col("near_monthly_atm_iv") - pl.col("front_weekly_atm_iv")).alias("iv_term_slope")
        )
    )


def _compute_daily_futures_and_basis(
    chain_df: pl.DataFrame,
    config: StrategyConfig,
) -> pl.DataFrame:
    """Compute same-day near/next futures prices, spot basis, and rollover-safe OI buildup."""
    cal_days = float(config.pricing.calendar_days_per_year)
    futs = (
        chain_df.filter(pl.col("instrument_type") == "FUTIDX")
        .sort(["contract_symbol", "trade_date"])
        .with_columns(
            pl.col("close").shift(1).over("contract_symbol").alias("prev_contract_close"),
        )
        .with_columns(
            pl.when(
                pl.col("prev_contract_close").is_not_null()
                & (pl.col("prev_contract_close") > 0.0)
            )
            .then((pl.col("close") - pl.col("prev_contract_close")) / pl.col("prev_contract_close"))
            .otherwise(None)
            .alias("contract_price_chg_pct")
        )
        .with_columns(
            pl.when(pl.col("dte") > 0).then(0).otherwise(1).alias("active_priority")
        )
        .sort(["trade_date", "active_priority", "dte"])
    )

    daily_near_next = futs.group_by("trade_date").agg(
        pl.col("contract_symbol").first().alias("near_fut_contract"),
        pl.col("expiry_date").first().alias("near_fut_expiry"),
        pl.col("dte").first().alias("near_fut_dte"),
        pl.col("close").first().alias("near_fut_close"),
        pl.col("underlying_spot").first().alias("fut_ref_spot"),
        pl.col("contract_price_chg_pct").first().alias("near_fut_price_change_pct"),
        pl.col("oi_change_contracts").first().alias("near_fut_oi_change_contracts"),
        pl.col("open_interest_contracts").sum().alias("fut_oi_total"),
        pl.col("oi_change_contracts").sum().alias("fut_oi_change_total"),
        pl.col("close").slice(1, 1).first().alias("next_fut_close"),
    )

    denom_dte = (
        pl.when(pl.col("near_fut_dte") > 0)
        .then(pl.col("near_fut_dte").cast(pl.Float64))
        .otherwise(1.0)
    )
    return (
        daily_near_next.with_columns(
            (pl.col("near_fut_close") - pl.col("fut_ref_spot")).alias("near_fut_basis_pts"),
            (
                (pl.col("near_fut_close") - pl.col("fut_ref_spot")) / pl.col("fut_ref_spot")
            ).alias("near_fut_basis_pct"),
            (
                ((pl.col("near_fut_close") - pl.col("fut_ref_spot")) / pl.col("fut_ref_spot"))
                * (cal_days / denom_dte)
            ).alias("near_fut_annualized_basis"),
            (pl.col("next_fut_close") - pl.col("near_fut_close")).alias("fut_calendar_spread_pts"),
            pl.when(pl.col("near_fut_price_change_pct").is_null())
            .then(pl.lit("UNKNOWN"))
            .when(
                (pl.col("near_fut_price_change_pct") > 0.0)
                & (pl.col("near_fut_oi_change_contracts") > 0)
            )
            .then(pl.lit("LONG_BUILDUP"))
            .when(
                (pl.col("near_fut_price_change_pct") < 0.0)
                & (pl.col("near_fut_oi_change_contracts") > 0)
            )
            .then(pl.lit("SHORT_BUILDUP"))
            .when(
                (pl.col("near_fut_price_change_pct") > 0.0)
                & (pl.col("near_fut_oi_change_contracts") < 0)
            )
            .then(pl.lit("SHORT_COVERING"))
            .when(
                (pl.col("near_fut_price_change_pct") < 0.0)
                & (pl.col("near_fut_oi_change_contracts") < 0)
            )
            .then(pl.lit("LONG_UNWINDING"))
            .otherwise(pl.lit("FLAT"))
            .alias("fut_oi_buildup_regime"),
        )
        .drop("fut_ref_spot")
    )


def _compute_daily_pcr_and_option_oi(chain_df: pl.DataFrame) -> pl.DataFrame:
    """Compute same-day PCR (OI & volume) and CE/PE OI buildup metrics."""
    opts = chain_df.filter(pl.col("instrument_type") == "OPTIDX")

    chain_wide = opts.group_by("trade_date").agg(
        pl.col("open_interest_contracts")
        .filter(pl.col("option_type") == "CE")
        .sum()
        .alias("ce_oi_total"),
        pl.col("open_interest_contracts")
        .filter(pl.col("option_type") == "PE")
        .sum()
        .alias("pe_oi_total"),
        pl.col("volume_contracts")
        .filter(pl.col("option_type") == "CE")
        .sum()
        .alias("ce_volume_total"),
        pl.col("volume_contracts")
        .filter(pl.col("option_type") == "PE")
        .sum()
        .alias("pe_volume_total"),
        pl.col("oi_change_contracts")
        .filter(pl.col("option_type") == "CE")
        .sum()
        .alias("ce_oi_change_total"),
        pl.col("oi_change_contracts")
        .filter(pl.col("option_type") == "PE")
        .sum()
        .alias("pe_oi_change_total"),
    )

    near_expiry = (
        opts.with_columns(pl.when(pl.col("dte") > 0).then(0).otherwise(1).alias("active_priority"))
        .sort(["trade_date", "active_priority", "dte"])
        .group_by("trade_date")
        .agg(pl.col("expiry_date").first().alias("near_opt_expiry"))
    )

    near_pcr = (
        opts.join(near_expiry, on="trade_date", how="inner")
        .filter(pl.col("expiry_date") == pl.col("near_opt_expiry"))
        .group_by("trade_date")
        .agg(
            pl.col("open_interest_contracts")
            .filter(pl.col("option_type") == "CE")
            .sum()
            .alias("near_ce_oi"),
            pl.col("open_interest_contracts")
            .filter(pl.col("option_type") == "PE")
            .sum()
            .alias("near_pe_oi"),
        )
        .with_columns(
            pl.when(pl.col("near_ce_oi") > 0)
            .then(pl.col("near_pe_oi").cast(pl.Float64) / pl.col("near_ce_oi").cast(pl.Float64))
            .otherwise(None)
            .alias("near_expiry_pcr_oi")
        )
        .select(["trade_date", "near_expiry_pcr_oi"])
    )

    return (
        chain_wide.join(near_pcr, on="trade_date", how="left")
        .with_columns(
            pl.when(pl.col("ce_oi_total") > 0)
            .then(pl.col("pe_oi_total").cast(pl.Float64) / pl.col("ce_oi_total").cast(pl.Float64))
            .otherwise(None)
            .alias("pcr_oi"),
            pl.when(pl.col("ce_volume_total") > 0)
            .then(
                pl.col("pe_volume_total").cast(pl.Float64)
                / pl.col("ce_volume_total").cast(pl.Float64)
            )
            .otherwise(None)
            .alias("pcr_volume"),
            (pl.col("pe_oi_change_total") - pl.col("ce_oi_change_total")).alias(
                "net_oi_buildup_pe_minus_ce"
            ),
        )
        .select(
            [
                "trade_date",
                "pcr_oi",
                "pcr_volume",
                "near_expiry_pcr_oi",
                "ce_oi_total",
                "pe_oi_total",
                "ce_oi_change_total",
                "pe_oi_change_total",
                "net_oi_buildup_pe_minus_ce",
            ]
        )
    )


def build_daily_features_with_report(
    chain_or_enriched_df: pl.DataFrame,
    config: StrategyConfig,
    *,
    min_iv_rank_history_days: int = 20,
    price_source: Literal["close", "settle_price", "mid"] = "close",
    filter_config: LiquidityFilterConfig | None = None,
    target_cm_days: float = DEFAULT_CONSTANT_MATURITY_DAYS,
    max_expected_calendar_gap_days: int = DEFAULT_MAX_CALENDAR_GAP_DAYS,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build point-in-time daily features alongside a per-day data-quality report DataFrame.

    Returns:
        ``(daily_features_df, data_quality_report_df)``.
    """
    required_enriched = {
        "forward_price",
        "implied_vol",
        "delta",
        "gamma",
        "theta_annual",
        "vega",
        "spot_bs_diverges_flag",
    }
    if required_enriched.issubset(set(chain_or_enriched_df.columns)):
        enriched = chain_or_enriched_df
    else:
        enriched = enrich_chain_with_black76(
            chain_or_enriched_df, config, price_source=price_source
        )

    if enriched.height == 0:
        raise ValueError("Cannot build daily features from an empty DataFrame.")

    eff_filter = filter_config if filter_config is not None else LiquidityFilterConfig()
    liquid_opts, per_day_counts = filter_liquid_options(
        enriched, filter_config=eff_filter, price_source=price_source
    )
    per_expiry, cm_df = compute_expiry_surface_metrics(
        liquid_opts, target_cm_days=target_cm_days
    )
    atm_and_skew_df = _select_daily_atm_iv_and_skew(per_expiry, cm_df, config)

    daily_base = (
        enriched.select(["trade_date", "symbol", "underlying_spot"])
        .unique(subset=["trade_date", "symbol"])
        .sort("trade_date")
    )
    fut_basis_df = _compute_daily_futures_and_basis(enriched, config)
    pcr_oi_df = _compute_daily_pcr_and_option_oi(enriched)

    merged = (
        daily_base.join(fut_basis_df, on="trade_date", how="left")
        .join(atm_and_skew_df, on="trade_date", how="left")
        .join(pcr_oi_df, on="trade_date", how="left")
        .sort("trade_date")
    )

    trade_dates_list: list[date] = merged.get_column("trade_date").to_list()
    cal_gaps, session_gap_flag, rolling_21d_has_gap = check_trading_day_gaps_pure(
        trade_dates_list,
        max_expected_calendar_gap_days=max_expected_calendar_gap_days,
        rolling_window_days=21,
    )
    if np.any(session_gap_flag):
        gap_dates = [
            trade_dates_list[i].isoformat() for i in np.flatnonzero(session_gap_flag)
        ]
        logger.warning(
            "Detected %d trading-day gap(s) > %d calendar days on date(s): %s",
            len(gap_dates),
            max_expected_calendar_gap_days,
            gap_dates,
        )

    spots_np = merged.get_column("underlying_spot").to_numpy()
    atm_iv_np = merged.get_column("atm_iv").fill_null(np.nan).to_numpy()
    cm_iv_np = merged.get_column("cm_30d_atm_iv").fill_null(np.nan).to_numpy()

    tdpy = config.pricing.trading_days_per_year
    rv_5d = compute_trailing_rv_pure(spots_np, 5, trading_days_per_year=tdpy)
    rv_21d = compute_trailing_rv_pure(spots_np, 21, trading_days_per_year=tdpy)
    rv_63d = compute_trailing_rv_pure(spots_np, 63, trading_days_per_year=tdpy)

    lookback = config.strategy.iv_rank_lookback_days
    effective_min_hist = max(2, min(min_iv_rank_history_days, lookback))
    iv_rank, iv_rank_is_warm = compute_rolling_iv_rank_pure(
        atm_iv_np, lookback, min_history_days=effective_min_hist
    )
    iv_pct, _ = compute_rolling_iv_percentile_pure(
        atm_iv_np, lookback, min_history_days=effective_min_hist
    )
    cm_iv_rank, _ = compute_rolling_iv_rank_pure(
        cm_iv_np, lookback, min_history_days=effective_min_hist
    )
    cm_iv_pct, _ = compute_rolling_iv_percentile_pure(
        cm_iv_np, lookback, min_history_days=effective_min_hist
    )

    daily_features = (
        merged.with_columns(
            pl.Series("iv_rank", iv_rank).fill_nan(None),
            pl.Series("iv_percentile", iv_pct).fill_nan(None),
            pl.Series("cm_30d_iv_rank", cm_iv_rank).fill_nan(None),
            pl.Series("cm_30d_iv_percentile", cm_iv_pct).fill_nan(None),
            pl.Series("iv_rank_is_warm", iv_rank_is_warm),
            pl.Series("rv_5d", rv_5d).fill_nan(None),
            pl.Series("rv_21d", rv_21d).fill_nan(None),
            pl.Series("rv_63d", rv_63d).fill_nan(None),
            pl.Series("calendar_gap_days", cal_gaps),
            pl.Series("session_gap_flag", session_gap_flag),
            pl.Series("rolling_21d_has_gap", rolling_21d_has_gap),
        )
        .with_columns(
            (pl.col("atm_iv") - pl.col("rv_21d")).alias("iv_rv_spread"),
            (pl.col("cm_30d_atm_iv") - pl.col("rv_21d")).alias("cm_30d_iv_rv_spread"),
        )
    )

    quality_report = (
        daily_features.select(
            [
                "trade_date",
                "symbol",
                "cm_30d_method",
                "valid_expiries_count",
                "target_skew_25d",
                "cm_30d_skew_25d",
                "calendar_gap_days",
                "session_gap_flag",
                "rolling_21d_has_gap",
            ]
        )
        .join(per_day_counts, on="trade_date", how="left")
        .with_columns(
            pl.col("valid_expiries_count").fill_null(0),
            pl.col("cm_30d_method").fill_null("UNAVAILABLE"),
            pl.col("target_skew_25d").is_not_null().alias("has_25d_skew_target"),
            pl.col("cm_30d_skew_25d").is_not_null().alias("has_25d_skew_cm30"),
        )
        .with_columns(
            pl.when(
                (pl.col("retained_liquid_opt_rows") == 0)
                | (pl.col("iv_solver_failure_rate") > DEFAULT_MAX_IV_FAIL_RATE_WARN)
                | (pl.col("cm_30d_method") == "UNAVAILABLE")
                | pl.col("session_gap_flag")
            )
            .then(pl.lit("DEGRADED"))
            .otherwise(pl.lit("OK"))
            .alias("quality_status")
        )
        .select(
            [
                "trade_date",
                "symbol",
                "total_rows",
                "fut_rows",
                "opt_rows",
                "active_opt_rows",
                "iv_solver_failures",
                "iv_solver_failure_rate",
                "dropped_liquidity_rows",
                "retained_liquid_opt_rows",
                "valid_expiries_count",
                "cm_30d_method",
                "has_25d_skew_target",
                "has_25d_skew_cm30",
                "calendar_gap_days",
                "session_gap_flag",
                "rolling_21d_has_gap",
                "spot_bs_divergence_rows",
                "quality_status",
            ]
        )
        .sort("trade_date")
    )

    return daily_features, quality_report


def build_daily_market_features(
    chain_or_enriched_df: pl.DataFrame,
    config: StrategyConfig,
    *,
    min_iv_rank_history_days: int = 20,
    price_source: Literal["close", "settle_price", "mid"] = "close",
) -> pl.DataFrame:
    """Build the strictly point-in-time daily research feature table from EOD option/futures data.

    Accepts either a raw validated EOD chain (which will be enriched with Black-76)
    or an already enriched DataFrame produced by ``enrich_chain_with_black76``.
    """
    daily_features, _ = build_daily_features_with_report(
        chain_or_enriched_df,
        config,
        min_iv_rank_history_days=min_iv_rank_history_days,
        price_source=price_source,
    )
    return daily_features


def write_daily_features_parquet(
    daily_df: pl.DataFrame,
    output_dir: Path,
    *,
    overwrite: bool = True,
) -> Path:
    """Persist daily features to ZSTD-compressed Parquet hive-partitioned by ``year``."""
    if daily_df.height == 0:
        raise ValueError("Cannot write an empty daily features DataFrame to Parquet.")
    if "trade_date" not in daily_df.columns:
        raise ValueError("daily_df must contain a 'trade_date' column.")

    if overwrite and output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir() and child.name.startswith("year="):
                shutil.rmtree(child)

    output_dir.mkdir(parents=True, exist_ok=True)
    with_year = daily_df.with_columns(pl.col("trade_date").dt.year().cast(pl.Int32).alias("year"))
    with_year.write_parquet(
        output_dir,
        compression="zstd",
        partition_by="year",
    )
    logger.info(
        "Wrote %d daily feature rows partitioned by year to %s", with_year.height, output_dir
    )
    return output_dir


def query_daily_features_duckdb(
    parquet_dir: Path,
    sql: str,
    *,
    table_name: str = "daily_features",
) -> pl.DataFrame:
    """Query year-partitioned daily feature Parquet files using DuckDB SQL."""
    if not parquet_dir.exists():
        raise FileNotFoundError(f"Parquet directory does not exist: {parquet_dir}")

    glob_pattern = f"{parquet_dir.as_posix()}/**/*.parquet".replace("'", "''")
    conn = duckdb.connect(":memory:")
    try:
        conn.execute(
            f"CREATE OR REPLACE VIEW {table_name} AS "
            f"SELECT * FROM read_parquet('{glob_pattern}', hive_partitioning=true)"
        )
        arrow_result = conn.sql(sql).to_arrow_table()
        result_df = pl.from_arrow(arrow_result)
        if not isinstance(result_df, pl.DataFrame):
            raise TypeError("Expected Polars DataFrame from DuckDB Arrow output.")
        return result_df
    finally:
        conn.close()
