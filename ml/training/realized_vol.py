"""EOD realized volatility estimators from daily OHLC bars (no intraday data required).

Implements pure-array annualized estimators designed for Rust/C++20 porting:
  - Close-to-Close (captures overnight + intraday log-return variance)
  - Parkinson (1980) high-low range estimator
  - Garman-Klass (1980) OHLC range + open-close estimator

Note:
    Range-based estimators (Parkinson, Garman-Klass) assume continuous trading without
    overnight jumps and therefore understate variance when overnight gaps are large;
    Close-to-Close captures full close-to-close variance including overnight gaps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt
import polars as pl

_PARKINSON_DENOM: float = 4.0 * math.log(2.0)
_GK_CLOSE_OPEN_COEFF: float = 2.0 * math.log(2.0) - 1.0


class RvEstimatorKind(StrEnum):
    """Supported EOD daily OHLC realized volatility estimators."""

    CLOSE_TO_CLOSE = "close_to_close"
    PARKINSON = "parkinson"
    GARMAN_KLASS = "garman_klass"


@dataclass(frozen=True, slots=True)
class OhlcRvSeries:
    """Daily and rolling annualized RV series from EOD OHLC arrays."""

    close_to_close_daily: npt.NDArray[np.float64]
    parkinson_daily: npt.NDArray[np.float64]
    garman_klass_daily: npt.NDArray[np.float64]
    close_to_close_rolling: npt.NDArray[np.float64]
    parkinson_rolling: npt.NDArray[np.float64]
    garman_klass_rolling: npt.NDArray[np.float64]


def daily_close_to_close_rv(
    close_px: npt.ArrayLike,
    *,
    prev_close_px: npt.ArrayLike | None = None,
    trading_days_per_year: int = 252,
) -> npt.NDArray[np.float64]:
    """Compute daily annualized close-to-close RV ``|ln(C_t / C_{t-1})| * sqrt(252)``.

    If ``prev_close_px`` is supplied (for rollover-safe futures series), return at index
    ``t`` uses ``ln(close_px[t] / prev_close_px[t])`` so expiry rollovers never create
    artificial calendar-spread return spikes.
    """
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    closes = np.asarray(close_px, dtype=np.float64)
    if closes.ndim != 1:
        raise ValueError(f"close_px must be 1D, got shape {closes.shape}.")

    n = closes.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sqrt_ann = math.sqrt(float(trading_days_per_year))
    if prev_close_px is None:
        if n < 2:
            return out
        c_curr = closes[1:]
        c_prev = closes[:-1]
        valid = np.isfinite(c_curr) & np.isfinite(c_prev) & (c_curr > 0.0) & (c_prev > 0.0)
        safe_curr = np.where(valid, c_curr, 1.0)
        safe_prev = np.where(valid, c_prev, 1.0)
        out[1:] = np.where(valid, np.abs(np.log(safe_curr / safe_prev)) * sqrt_ann, np.nan)
        return out

    prevs = np.asarray(prev_close_px, dtype=np.float64)
    if prevs.shape != closes.shape:
        raise ValueError(f"prev_close_px shape {prevs.shape} must match close_px {closes.shape}.")
    valid = np.isfinite(closes) & np.isfinite(prevs) & (closes > 0.0) & (prevs > 0.0)
    safe_curr = np.where(valid, closes, 1.0)
    safe_prev = np.where(valid, prevs, 1.0)
    return np.asarray(
        np.where(valid, np.abs(np.log(safe_curr / safe_prev)) * sqrt_ann, np.nan),
        dtype=np.float64,
    )


def daily_parkinson_rv(
    high_px: npt.ArrayLike,
    low_px: npt.ArrayLike,
    *,
    trading_days_per_year: int = 252,
) -> npt.NDArray[np.float64]:
    """Compute daily annualized Parkinson (1980) high-low range volatility."""
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    highs = np.asarray(high_px, dtype=np.float64)
    lows = np.asarray(low_px, dtype=np.float64)
    if highs.ndim != 1 or lows.shape != highs.shape:
        raise ValueError("high_px and low_px must be 1D arrays of equal length.")

    valid = np.isfinite(highs) & np.isfinite(lows) & (lows > 0.0) & (highs >= lows)
    safe_h = np.where(valid, highs, 1.0)
    safe_l = np.where(valid, lows, 1.0)
    hl_log = np.log(safe_h / safe_l)
    daily_var = (hl_log * hl_log) / _PARKINSON_DENOM
    ann_vol = np.sqrt(np.maximum(daily_var * float(trading_days_per_year), 0.0))
    return np.asarray(np.where(valid, ann_vol, np.nan), dtype=np.float64)


def daily_garman_klass_rv(
    open_px: npt.ArrayLike,
    high_px: npt.ArrayLike,
    low_px: npt.ArrayLike,
    close_px: npt.ArrayLike,
    *,
    trading_days_per_year: int = 252,
) -> npt.NDArray[np.float64]:
    """Compute daily annualized Garman-Klass (1980) OHLC volatility."""
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    opens = np.asarray(open_px, dtype=np.float64)
    highs = np.asarray(high_px, dtype=np.float64)
    lows = np.asarray(low_px, dtype=np.float64)
    closes = np.asarray(close_px, dtype=np.float64)

    arrays_to_check = (
        ("open_px", opens),
        ("high_px", highs),
        ("low_px", lows),
        ("close_px", closes),
    )
    for name, arr in arrays_to_check:
        if arr.ndim != 1 or arr.shape != opens.shape:
            raise ValueError(f"{name} must be 1D with shape {opens.shape}, got {arr.shape}.")

    valid = (
        np.isfinite(opens)
        & np.isfinite(highs)
        & np.isfinite(lows)
        & np.isfinite(closes)
        & (opens > 0.0)
        & (lows > 0.0)
        & (highs >= np.maximum(opens, closes))
        & (lows <= np.minimum(opens, closes))
    )
    safe_o = np.where(valid, opens, 1.0)
    safe_h = np.where(valid, highs, 1.0)
    safe_l = np.where(valid, lows, 1.0)
    safe_c = np.where(valid, closes, 1.0)

    hl_log = np.log(safe_h / safe_l)
    co_log = np.log(safe_c / safe_o)
    daily_var = 0.5 * (hl_log * hl_log) - _GK_CLOSE_OPEN_COEFF * (co_log * co_log)
    ann_vol = np.sqrt(np.maximum(daily_var * float(trading_days_per_year), 0.0))
    return np.asarray(np.where(valid, ann_vol, np.nan), dtype=np.float64)


def rolling_rv_from_daily(
    daily_rv: npt.ArrayLike,
    window_days: int,
    *,
    aggregation: str = "rms",
) -> npt.NDArray[np.float64]:
    """Compute strictly causal trailing ``window_days`` RV from daily annualized RV values.

    Args:
        daily_rv: 1D array of daily annualized volatility estimates.
        window_days: Trailing window length in trading days.
        aggregation: ``"rms"`` (root-mean-square variance) or ``"mean"`` (mean volatility).
    """
    if window_days < 1:
        raise ValueError("window_days must be >= 1.")
    if aggregation not in {"rms", "mean"}:
        raise ValueError(f"Unsupported aggregation {aggregation!r}; expected 'rms' or 'mean'.")

    arr = np.asarray(daily_rv, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"daily_rv must be 1D, got shape {arr.shape}.")

    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window_days - 1, n):
        win = arr[i - window_days + 1 : i + 1]
        if not np.all(np.isfinite(win)):
            continue
        if aggregation == "rms":
            out[i] = float(np.sqrt(np.mean(win * win)))
        else:
            out[i] = float(np.mean(win))
    return out


def compute_ohlc_rv_series(
    open_px: npt.ArrayLike,
    high_px: npt.ArrayLike,
    low_px: npt.ArrayLike,
    close_px: npt.ArrayLike,
    *,
    prev_close_px: npt.ArrayLike | None = None,
    window_days: int = 21,
    trading_days_per_year: int = 252,
    aggregation: str = "rms",
) -> OhlcRvSeries:
    """Compute daily and trailing-window CC, Parkinson, and Garman-Klass RV series."""
    cc_d = daily_close_to_close_rv(
        close_px, prev_close_px=prev_close_px, trading_days_per_year=trading_days_per_year
    )
    pk_d = daily_parkinson_rv(high_px, low_px, trading_days_per_year=trading_days_per_year)
    gk_d = daily_garman_klass_rv(
        open_px, high_px, low_px, close_px, trading_days_per_year=trading_days_per_year
    )

    return OhlcRvSeries(
        close_to_close_daily=cc_d,
        parkinson_daily=pk_d,
        garman_klass_daily=gk_d,
        close_to_close_rolling=rolling_rv_from_daily(cc_d, window_days, aggregation=aggregation),
        parkinson_rolling=rolling_rv_from_daily(pk_d, window_days, aggregation=aggregation),
        garman_klass_rolling=rolling_rv_from_daily(gk_d, window_days, aggregation=aggregation),
    )


def select_daily_rv_estimator(
    open_px: npt.ArrayLike,
    high_px: npt.ArrayLike,
    low_px: npt.ArrayLike,
    close_px: npt.ArrayLike,
    *,
    estimator: RvEstimatorKind = RvEstimatorKind.GARMAN_KLASS,
    prev_close_px: npt.ArrayLike | None = None,
    trading_days_per_year: int = 252,
) -> npt.NDArray[np.float64]:
    """Dispatch helper returning the daily annualized RV series for the chosen estimator."""
    if estimator == RvEstimatorKind.CLOSE_TO_CLOSE:
        return daily_close_to_close_rv(
            close_px, prev_close_px=prev_close_px, trading_days_per_year=trading_days_per_year
        )
    if estimator == RvEstimatorKind.PARKINSON:
        return daily_parkinson_rv(high_px, low_px, trading_days_per_year=trading_days_per_year)
    if estimator == RvEstimatorKind.GARMAN_KLASS:
        return daily_garman_klass_rv(
            open_px, high_px, low_px, close_px, trading_days_per_year=trading_days_per_year
        )
    raise ValueError(f"Unsupported RV estimator: {estimator!r}")


def extract_near_futures_ohlc(chain_df: pl.DataFrame) -> pl.DataFrame:
    """Extract rollover-safe daily near-month ``FUTIDX`` OHLC bars from an EOD chain.

    Computes ``prev_close_same_contract`` strictly within each ``contract_symbol`` before
    selecting the front active monthly contract per ``trade_date``, ensuring expiry
    rollovers do not inject artificial calendar-spread jumps into Close-to-Close RV.
    """
    futs = (
        chain_df.filter(pl.col("instrument_type") == "FUTIDX")
        .sort(["contract_symbol", "trade_date"])
        .with_columns(
            pl.col("close").shift(1).over("contract_symbol").alias("prev_close_same_contract")
        )
        .with_columns(pl.when(pl.col("dte") > 0).then(0).otherwise(1).alias("_active_priority"))
        .sort(["trade_date", "_active_priority", "dte"])
        .group_by("trade_date")
        .agg(
            pl.col("contract_symbol").first().alias("contract_symbol"),
            pl.col("expiry_date").first().alias("expiry_date"),
            pl.col("dte").first().alias("dte"),
            pl.col("open").first().alias("open"),
            pl.col("high").first().alias("high"),
            pl.col("low").first().alias("low"),
            pl.col("close").first().alias("close"),
            pl.col("prev_close_same_contract").first().alias("prev_close_same_contract"),
            pl.col("underlying_spot").first().alias("underlying_spot"),
        )
        .sort("trade_date")
    )
    if futs.height == 0:
        raise ValueError("No FUTIDX rows found in chain_df to build OHLC RV series.")
    return futs
