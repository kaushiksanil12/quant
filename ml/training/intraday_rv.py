"""Daily realized variance builder from NIFTY 1-minute historical bars.

Builds strictly regular-session 1-minute and 5-minute intraday realized variance and
separately isolates overnight return variance ``r_overnight = ln(O_t / C_{t-1})``:
  - ``rv_total_1m = rv_intraday_1m + rv_overnight``
  - ``rv_total_5m = rv_intraday_5m + rv_overnight``

Includes the opening bar return ``ln(close_0 / open_0)`` inside intraday RV so the
exact telescoping identity ``r_overnight + sum(r_intraday) == ln(C_t / C_{t-1})`` holds.
Zero imports from ``ml.data_processing`` or ``backend`` (respects ``tach.toml``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

OPEN_MIN_IST: int = 9 * 60 + 15  # 09:15 IST
PRE_CAS2_LAST_BAR_MIN_IST: int = 15 * 60 + 29  # 15:29 bar covers 15:29-15:30
CAS2_LAST_BAR_MIN_IST: int = 15 * 60 + 44  # 15:44 bar covers 15:44-15:45
CAS2_EFFECTIVE_DATE: date = date(2026, 12, 7)
TRADING_DAYS_PER_YEAR: float = 252.0


@dataclass(frozen=True, slots=True)
class DailyRvBuildResult:
    """Output of building daily 1m/5m intraday + overnight RV from 1-min candles."""

    daily_table: pl.DataFrame
    dropped_sessions: list[dict[str, Any]]
    raw_rows: int
    session_rows: int
    pre_open_rows_dropped: int
    post_close_rows_dropped: int


def _session_close_last_bar_expr() -> pl.Expr:
    return (
        pl.when(pl.col("trade_date") >= CAS2_EFFECTIVE_DATE)
        .then(pl.lit(CAS2_LAST_BAR_MIN_IST))
        .otherwise(pl.lit(PRE_CAS2_LAST_BAR_MIN_IST))
    )


def _compute_rv_from_bars(
    bars: pl.DataFrame,
    *,
    rv_col_name: str,
    count_col_name: str,
) -> pl.DataFrame:
    """Compute per-day intraday RV including opening-bar ``ln(close_0 / open_0)`` return."""
    return (
        bars.sort(["trade_date", "timestamp_ist"])
        .with_columns(
            pl.col("close").shift(1).over("trade_date").alias("_prev_close"),
        )
        .with_columns(
            pl.when(pl.col("_prev_close").is_null())
            .then((pl.col("close") / pl.col("open")).log())
            .otherwise((pl.col("close") / pl.col("_prev_close")).log())
            .alias("_log_ret"),
        )
        .with_columns(
            (pl.col("_log_ret") * pl.col("_log_ret")).alias("_sq_ret"),
        )
        .group_by("trade_date")
        .agg(
            pl.col("_sq_ret").sum().alias(rv_col_name),
            pl.len().cast(pl.Int32).alias(count_col_name),
        )
        .sort("trade_date")
    )


def build_daily_rv_from_1min(
    candles_1m: pl.DataFrame,
    *,
    min_1m_bars: int = 200,
    max_flat_ratio: float = 0.50,
    min_variance_floor: float = 1e-10,
) -> DailyRvBuildResult:
    """Build daily 1m/5m intraday, overnight, and total RV table from 1-min candles.

    Filters strictly to regular market hours, drops truncated days (< ``min_1m_bars``),
    and drops forward-filled special sessions (e.g. Muhurat/DR mock days with
    ``flat_bar_ratio > max_flat_ratio``).
    """
    required = {"timestamp_ist", "trade_date", "open", "close"}
    missing = sorted(required - set(candles_1m.columns))
    if missing:
        raise ValueError(f"1-min candles missing required columns: {missing}")

    raw_rows = int(candles_1m.height)
    with_mins = (
        candles_1m.filter(
            (pl.col("open") > 0.0)
            & (pl.col("close") > 0.0)
            & pl.col("open").is_finite()
            & pl.col("close").is_finite()
        )
        .with_columns(
            (
                pl.col("timestamp_ist").dt.hour().cast(pl.Int32) * 60
                + pl.col("timestamp_ist").dt.minute().cast(pl.Int32)
            ).alias("_min_of_day"),
            _session_close_last_bar_expr().alias("_last_bar_min"),
        )
    )
    pre_open_dropped = int(with_mins.filter(pl.col("_min_of_day") < OPEN_MIN_IST).height)
    post_close_dropped = int(
        with_mins.filter(pl.col("_min_of_day") > pl.col("_last_bar_min")).height
    )

    session = (
        with_mins.filter(
            (pl.col("_min_of_day") >= OPEN_MIN_IST)
            & (pl.col("_min_of_day") <= pl.col("_last_bar_min"))
        )
        .sort(["trade_date", "timestamp_ist"])
        .unique(subset=["timestamp_ist"], keep="last")
        .sort(["trade_date", "timestamp_ist"])
    )
    session_rows = int(session.height)

    # Identify and drop partial or predominantly flat special sessions (e.g. Muhurat / DR mock).
    has_hl = "high" in session.columns and "low" in session.columns
    flat_expr = (
        (
            (pl.col("open") == pl.col("high"))
            & (pl.col("high") == pl.col("low"))
            & (pl.col("low") == pl.col("close"))
        )
        if has_hl
        else (pl.col("open") == pl.col("close"))
    )
    day_stats = (
        session.group_by("trade_date")
        .agg(
            pl.len().cast(pl.Int32).alias("n_1m_bars"),
            flat_expr.sum().cast(pl.Int32).alias("n_flat_bars"),
        )
        .with_columns((pl.col("n_flat_bars") / pl.col("n_1m_bars")).alias("flat_ratio"))
    )
    dropped_df = day_stats.filter(
        (pl.col("n_1m_bars") < min_1m_bars) | (pl.col("flat_ratio") > max_flat_ratio)
    ).sort("trade_date")
    dropped_sessions = [
        {
            "trade_date": r["trade_date"].isoformat(),
            "n_1m_bars": int(r["n_1m_bars"]),
            "flat_ratio": round(float(r["flat_ratio"]), 4),
            "reason": "low_bar_count" if int(r["n_1m_bars"]) < min_1m_bars else "high_flat_ratio",
        }
        for r in dropped_df.to_dicts()
    ]
    valid_days = day_stats.filter(
        (pl.col("n_1m_bars") >= min_1m_bars) & (pl.col("flat_ratio") <= max_flat_ratio)
    ).select("trade_date")
    session = session.join(valid_days, on="trade_date", how="inner").sort(
        ["trade_date", "timestamp_ist"]
    )

    # 1-minute intraday RV
    rv_1m = _compute_rv_from_bars(
        session.select("trade_date", "timestamp_ist", "open", "close"),
        rv_col_name="rv_intraday_1m",
        count_col_name="n_1m_bars",
    )

    # 5-minute intraday RV aligned to 09:15 IST grid
    bars_5m = (
        session.with_columns(
            ((pl.col("_min_of_day") - OPEN_MIN_IST) // 5).alias("_bucket_5m")
        )
        .sort(["trade_date", "_bucket_5m", "timestamp_ist"])
        .group_by(["trade_date", "_bucket_5m"])
        .agg(
            pl.col("timestamp_ist").first().alias("timestamp_ist"),
            pl.col("open").first().alias("open"),
            pl.col("close").last().alias("close"),
        )
        .sort(["trade_date", "timestamp_ist"])
    )
    rv_5m = _compute_rv_from_bars(
        bars_5m.select("trade_date", "timestamp_ist", "open", "close"),
        rv_col_name="rv_intraday_5m",
        count_col_name="n_5m_bars",
    )

    # Daily open/close for overnight return r_overnight = ln(O_t / C_{t-1})
    ohlc_day = (
        session.group_by("trade_date")
        .agg(
            pl.col("open").first().alias("session_open"),
            pl.col("close").last().alias("session_close"),
        )
        .sort("trade_date")
        .with_columns(pl.col("session_close").shift(1).alias("prev_session_close"))
        .with_columns(
            pl.when(pl.col("prev_session_close").is_not_null())
            .then((pl.col("session_open") / pl.col("prev_session_close")).log())
            .otherwise(None)
            .alias("r_overnight")
        )
        .with_columns((pl.col("r_overnight") * pl.col("r_overnight")).alias("rv_overnight"))
    )

    daily = (
        ohlc_day.join(rv_1m, on="trade_date", how="inner")
        .join(rv_5m, on="trade_date", how="inner")
        .filter(pl.col("rv_overnight").is_not_null())
        .with_columns(
            (pl.col("rv_intraday_1m") + pl.col("rv_overnight")).alias("rv_total_1m"),
            (pl.col("rv_intraday_5m") + pl.col("rv_overnight")).alias("rv_total_5m"),
        )
        .with_columns(
            pl.max_horizontal(pl.col("rv_total_1m"), pl.lit(min_variance_floor)).alias(
                "rv_total_1m"
            ),
            pl.max_horizontal(pl.col("rv_total_5m"), pl.lit(min_variance_floor)).alias(
                "rv_total_5m"
            ),
        )
        .with_columns(
            (pl.col("rv_total_1m") * TRADING_DAYS_PER_YEAR).sqrt().alias("ann_vol_total_1m"),
            (pl.col("rv_total_5m") * TRADING_DAYS_PER_YEAR).sqrt().alias("ann_vol_total_5m"),
            (pl.col("rv_intraday_1m") * TRADING_DAYS_PER_YEAR).sqrt().alias("ann_vol_intraday_1m"),
            (pl.col("rv_intraday_5m") * TRADING_DAYS_PER_YEAR).sqrt().alias("ann_vol_intraday_5m"),
            (pl.col("rv_overnight") / pl.col("rv_total_1m")).alias("overnight_share_1m"),
            (pl.col("rv_overnight") / pl.col("rv_total_5m")).alias("overnight_share_5m"),
        )
        .sort("trade_date")
    )

    # Sanity check: all variance columns strictly finite and positive.
    for col in ("rv_total_1m", "rv_total_5m"):
        vals = daily.get_column(col).to_numpy()
        if not np.all(np.isfinite(vals) & (vals > 0.0)):
            raise ValueError(f"Non-finite or non-positive values in {col}")

    return DailyRvBuildResult(
        daily_table=daily,
        dropped_sessions=dropped_sessions,
        raw_rows=raw_rows,
        session_rows=session_rows,
        pre_open_rows_dropped=pre_open_dropped,
        post_close_rows_dropped=post_close_dropped,
    )


def load_daily_rv_parquet(
    candles_1m_path: Path,
    *,
    min_1m_bars: int = 200,
) -> DailyRvBuildResult:
    """Read NIFTY 1-min Parquet read-only and return daily RV build result."""
    if not candles_1m_path.exists():
        raise FileNotFoundError(f"NIFTY 1-min Parquet not found: {candles_1m_path}")
    df = pl.read_parquet(candles_1m_path)
    return build_daily_rv_from_1min(df, min_1m_bars=min_1m_bars)
