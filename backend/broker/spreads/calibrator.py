"""Pure empirical spread calibration logic using unified thresholds from spreads.yaml."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from backend.broker.spreads.config import SpreadsConfig, load_spreads_config
from backend.broker.spreads.models import SpreadCalibrationInsufficientError


def calibrate_spreads_pure(
    snapshots_df: pl.DataFrame,
    *,
    atm_band_pct: float | None = None,
    min_days: int | None = None,
    min_samples_per_bucket: int | None = None,
    strict_sufficiency: bool = False,
    spreads_config: SpreadsConfig | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Aggregate empirical bid-ask spread statistics across instrument, DTE, and VIX buckets."""
    if snapshots_df.height == 0:
        raise ValueError("Cannot calibrate spreads from an empty snapshot frame.")

    cfg = load_spreads_config() if spreads_config is None else spreads_config
    band_pct = cfg.buckets.atm_moneyness_band_pct if atm_band_pct is None else atm_band_pct
    req_days = cfg.calibration_thresholds.min_trading_days if min_days is None else min_days
    req_samples = (
        cfg.calibration_thresholds.min_samples_per_bucket
        if min_samples_per_bucket is None
        else min_samples_per_bucket
    )

    n_days = int(snapshots_df.get_column("trade_date").n_unique())
    enriched = snapshots_df.with_columns(
        pl.when(pl.col("instrument_type") == "FUTIDX")
        .then(pl.lit("FUTURES"))
        .when(pl.col("moneyness_pct").abs() <= band_pct)
        .then(pl.lit("ATM_OPTION"))
        .otherwise(pl.lit("WING_OPTION"))
        .alias("moneyness_bucket"),
        pl.when(pl.col("dte") <= 1)
        .then(pl.lit("EXPIRY_0_1D"))
        .when(pl.col("dte") <= 14)
        .then(pl.lit("WEEKLY_2_14D"))
        .otherwise(pl.lit("MONTHLY_15D_PLUS"))
        .alias("dte_bucket"),
        pl.when(pl.col("india_vix").is_null())
        .then(pl.lit("VIX_UNKNOWN"))
        .when(pl.col("india_vix") < 15.0)
        .then(pl.lit("VIX_CALM_<15"))
        .when(pl.col("india_vix") < 22.0)
        .then(pl.lit("VIX_ELEVATED_15_22"))
        .otherwise(pl.lit("VIX_STRESS_22_PLUS"))
        .alias("vix_bucket"),
    )

    summary = (
        enriched.group_by(["instrument_type", "moneyness_bucket", "dte_bucket", "vix_bucket"])
        .agg(
            pl.len().cast(pl.Int64).alias("samples"),
            pl.col("trade_date").n_unique().cast(pl.Int64).alias("distinct_days"),
            pl.col("spread_bps").median().alias("median_spread_bps"),
            pl.col("spread_bps").quantile(0.75).alias("p75_spread_bps"),
            pl.col("spread_bps").quantile(0.90).alias("p90_spread_bps"),
            pl.col("spread_abs").median().alias("median_spread_pts"),
            pl.col("spread_ticks").median().alias("median_spread_ticks"),
        )
        .sort(["instrument_type", "moneyness_bucket", "dte_bucket", "vix_bucket"])
    )

    def _bucket_stats(inst: str, moneyness: str | None = None) -> dict[str, Any]:
        sub = enriched.filter(pl.col("instrument_type") == inst)
        if moneyness is not None:
            sub = sub.filter(pl.col("moneyness_bucket") == moneyness)
        if sub.height == 0:
            return {"samples": 0, "median_bps": None, "p75_bps": None, "p90_bps": None}
        vals = sub.get_column("spread_bps").to_numpy()
        return {
            "samples": int(sub.height),
            "median_bps": float(np.median(vals)),
            "p75_bps": float(np.quantile(vals, 0.75)),
            "p90_bps": float(np.quantile(vals, 0.90)),
        }

    atm_opt = _bucket_stats("OPTIDX", "ATM_OPTION")
    fut = _bucket_stats("FUTIDX", None)
    sufficient = (
        n_days >= req_days
        and atm_opt["samples"] >= req_samples
        and fut["samples"] >= req_samples
    )
    if strict_sufficiency and not sufficient:
        raise SpreadCalibrationInsufficientError(
            f"Insufficient live spread data for production calibration: days={n_days} "
            f"(need >= {req_days}), atm_opt_samples={atm_opt['samples']} "
            f"(need >= {req_samples}), fut_samples={fut['samples']}."
        )

    calibration = {
        "distinct_days": n_days,
        "total_snapshots": int(snapshots_df.height),
        "sufficient_for_costs_yaml": bool(sufficient),
        "atm_option": atm_opt,
        "futures": fut,
        "min_days_required": int(req_days),
        "min_samples_per_bucket": int(req_samples),
    }
    return summary, calibration
