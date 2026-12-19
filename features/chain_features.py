"""Point-in-time NSE option chain enrichment and daily feature engineering.

All rolling computations (IV Rank, realized volatility, IV-RV spread, basis, PCR,
and OI buildup) are strictly causal: features at ``trade_date = t`` depend solely on
market data with ``trade_date <= t``.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from configs.schemas import StrategyConfig
from data.loaders import validate_eod_chain_frame
from features.pricing import (
    black76_greeks,
    compare_black76_vs_spot_bs,
    implied_volatility_from_config,
)

logger = logging.getLogger(__name__)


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


def _infer_forward_curve_frame(
    chain_df: pl.DataFrame,
    config: StrategyConfig,
    *,
    price_source: Literal["close", "mid"],
) -> pl.DataFrame:
    """Resolve same-day forward price ``F`` per ``(trade_date, expiry_date)`` without lookahead.

    Priority order per ``(trade_date, expiry_date)``:
      1. Observed monthly ``FUTIDX`` contract price (``FUTIDX``).
      2. Put-call parity implied forward from near-ATM CE/PE pairs (``PCP_IMPLIED``).
      3. Theoretical cost-of-carry forward ``spot * exp((r - q) * T)`` (``CARRY_THEORETICAL``).
    """
    r = config.pricing.risk_free_rate
    q = config.pricing.dividend_yield
    cal_days = float(config.pricing.calendar_days_per_year)

    fut_forwards = (
        chain_df.filter(pl.col("instrument_type") == "FUTIDX")
        .group_by(["trade_date", "expiry_date"])
        .agg(pl.col("close").first().alias("fut_forward"))
    )

    price_expr = (
        pl.when((pl.col("bid") > 0.0) & (pl.col("ask") >= pl.col("bid")))
        .then(0.5 * (pl.col("bid") + pl.col("ask")))
        .otherwise(pl.col("close"))
        if price_source == "mid"
        else pl.col("close")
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
            pl.col("ref_px").alias("ce_px"),
        ]
    )
    puts = opt_quotes.filter(pl.col("option_type") == "PE").select(
        [
            "trade_date",
            "expiry_date",
            "strike_price",
            pl.col("ref_px").alias("pe_px"),
        ]
    )

    pcp_pairs = (
        calls.join(puts, on=["trade_date", "expiry_date", "strike_price"], how="inner")
        .filter((pl.col("ce_px") > 0.0) & (pl.col("pe_px") > 0.0))
        .with_columns(
            (pl.col("strike_price") - pl.col("underlying_spot")).abs().alias("abs_moneyness"),
            (
                pl.col("strike_price")
                + ((pl.col("dte").cast(pl.Float64) / cal_days) * r).exp()
                * (pl.col("ce_px") - pl.col("pe_px"))
            ).alias("pcp_f"),
        )
        .filter(pl.col("pcp_f") > 0.0)
        .sort(["trade_date", "expiry_date", "abs_moneyness"])
        .group_by(["trade_date", "expiry_date"])
        .agg(pl.col("pcp_f").head(5).median().alias("pcp_forward"))
    )

    expiries = (
        chain_df.select(["trade_date", "expiry_date", "dte", "underlying_spot"])
        .unique(subset=["trade_date", "expiry_date"])
        .join(fut_forwards, on=["trade_date", "expiry_date"], how="left")
        .join(pcp_pairs, on=["trade_date", "expiry_date"], how="left")
        .with_columns(
            (
                pl.col("underlying_spot")
                * (((pl.col("dte").cast(pl.Float64) / cal_days) * (r - q)).exp())
            ).alias("carry_forward")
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
    price_source: Literal["close", "mid"] = "close",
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


def _select_daily_atm_iv(
    enriched_df: pl.DataFrame,
    config: StrategyConfig,
) -> pl.DataFrame:
    """Compute per-(trade_date, expiry_date) ATM IV and select daily target/front/monthly IVs."""
    opt_valid = enriched_df.filter(
        (pl.col("instrument_type") == "OPTIDX")
        & (pl.col("dte") > 0)
        & pl.col("implied_vol").is_not_null()
        & pl.col("forward_price").is_not_null()
    ).with_columns(
        (pl.col("strike_price") - pl.col("forward_price")).abs().alias("abs_fwd_dist")
    )

    per_expiry_atm = (
        opt_valid.sort(["trade_date", "expiry_date", "abs_fwd_dist", "strike_price"])
        .group_by(["trade_date", "expiry_date", "expiry_type", "dte"])
        .agg(
            pl.col("strike_price").first().alias("atm_strike_cand"),
            pl.col("implied_vol")
            .filter(pl.col("strike_price") == pl.col("strike_price").first())
            .mean()
            .alias("expiry_atm_iv"),
        )
        .filter(pl.col("expiry_atm_iv").is_not_null())
    )

    dte_min = config.strategy.target_entry_dte_min
    dte_max = config.strategy.target_entry_dte_max
    dte_mid = 0.5 * (dte_min + dte_max)
    exit_dte = config.exit_rules.exit_dte

    target_expiry_df = (
        per_expiry_atm.with_columns(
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
        )
    )

    front_weekly_df = (
        per_expiry_atm.sort(["trade_date", "dte"])
        .group_by("trade_date")
        .agg(pl.col("expiry_atm_iv").first().alias("front_weekly_atm_iv"))
    )

    near_monthly_df = (
        per_expiry_atm.filter(pl.col("expiry_type") == "MONTHLY")
        .sort(["trade_date", "dte"])
        .group_by("trade_date")
        .agg(pl.col("expiry_atm_iv").first().alias("near_monthly_atm_iv"))
    )

    return (
        target_expiry_df.join(front_weekly_df, on="trade_date", how="left")
        .join(near_monthly_df, on="trade_date", how="left")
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


def build_daily_market_features(
    chain_or_enriched_df: pl.DataFrame,
    config: StrategyConfig,
    *,
    min_iv_rank_history_days: int = 20,
    price_source: Literal["close", "mid"] = "close",
) -> pl.DataFrame:
    """Build the strictly point-in-time daily research feature table from EOD option/futures data.

    Accepts either a raw validated EOD chain (which will be enriched with Black-76)
    or an already enriched DataFrame produced by ``enrich_chain_with_black76``.
    """
    required_enriched = {"forward_price", "implied_vol", "delta", "gamma", "theta_annual", "vega"}
    if required_enriched.issubset(set(chain_or_enriched_df.columns)):
        enriched = chain_or_enriched_df
    else:
        enriched = enrich_chain_with_black76(
            chain_or_enriched_df, config, price_source=price_source
        )

    if enriched.height == 0:
        raise ValueError("Cannot build daily features from an empty DataFrame.")

    daily_base = (
        enriched.select(["trade_date", "symbol", "underlying_spot"])
        .unique(subset=["trade_date", "symbol"])
        .sort("trade_date")
    )
    atm_iv_df = _select_daily_atm_iv(enriched, config)
    fut_basis_df = _compute_daily_futures_and_basis(enriched, config)
    pcr_oi_df = _compute_daily_pcr_and_option_oi(enriched)

    merged = (
        daily_base.join(fut_basis_df, on="trade_date", how="left")
        .join(atm_iv_df, on="trade_date", how="left")
        .join(pcr_oi_df, on="trade_date", how="left")
        .sort("trade_date")
    )

    spots_np = merged.get_column("underlying_spot").to_numpy()
    atm_iv_np = merged.get_column("atm_iv").fill_null(np.nan).to_numpy()

    tdpy = config.pricing.trading_days_per_year
    rv_5d = compute_trailing_rv_pure(spots_np, 5, trading_days_per_year=tdpy)
    rv_21d = compute_trailing_rv_pure(spots_np, 21, trading_days_per_year=tdpy)
    rv_63d = compute_trailing_rv_pure(spots_np, 63, trading_days_per_year=tdpy)

    lookback = config.strategy.iv_rank_lookback_days
    effective_min_hist = min(min_iv_rank_history_days, lookback)
    iv_rank, iv_rank_is_warm = compute_rolling_iv_rank_pure(
        atm_iv_np, lookback, min_history_days=effective_min_hist
    )

    return merged.with_columns(
        pl.Series("iv_rank", iv_rank).fill_nan(None),
        pl.Series("iv_rank_is_warm", iv_rank_is_warm),
        pl.Series("rv_5d", rv_5d).fill_nan(None),
        pl.Series("rv_21d", rv_21d).fill_nan(None),
        pl.Series("rv_63d", rv_63d).fill_nan(None),
    ).with_columns(
        (pl.col("atm_iv") - pl.col("rv_21d")).alias("iv_rv_spread")
    )
