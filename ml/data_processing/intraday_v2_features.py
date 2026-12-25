"""Shared strictly causal ``intraday_v2`` 8-feature builder (offline & live parity).

Every feature at decision time ``t`` uses ONLY rows with ``received_at_ist <= t``
inside the same ``trade_date``. Missing values stay ``None`` with an explicit reason
string; never forward-filled from future data.

Baseline features (``FEATURE_VERSION = "intraday_v2"``):
  1. opening_momentum_30m
  2. spot_return_15m
  3. spot_return_30m
  4. vwap_distance_atr (from futures)
  5. order_flow_imbalance (exact CE or PE contract)
  6. book_pressure (exact CE or PE contract)
  7. session_time_bucket
  8. trading_days_to_expiry (from dated market calendar)
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.data_processing.market_calendar import (
    DEFAULT_HOLIDAYS_CSV,
    _is_trading_day,
    load_holidays,
)

FEATURE_VERSION = "intraday_v2"
BASELINE_FEATURE_NAMES: tuple[str, ...] = (
    "opening_momentum_30m",
    "spot_return_15m",
    "spot_return_30m",
    "vwap_distance_atr",
    "order_flow_imbalance",
    "book_pressure",
    "session_time_bucket",
    "trading_days_to_expiry",
)
CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "iv_change_5m",
    "india_vix_level",
    "basis_pts",
    "oi_change_5m",
    "spread_bps",
)
OPEN_MIN_IST = 9 * 60 + 15  # 09:15 IST
MAX_OPEN_START_DELAY_MIN = 5  # Require first spot tick by 09:20 IST for opening_momentum_30m


def trading_days_between(
    start_date: date,
    end_date: date,
    *,
    holidays_csv: Path = DEFAULT_HOLIDAYS_CSV,
    holidays: dict[date, str] | None = None,
) -> int:
    """Count NSE trading days strictly after ``start_date`` up to and including ``end_date``."""
    if end_date <= start_date:
        return 0
    hol = load_holidays(holidays_csv) if holidays is None else holidays
    count = 0
    cur = start_date + timedelta(days=1)
    while cur <= end_date:
        if _is_trading_day(cur, hol):
            count += 1
        cur += timedelta(days=1)
    return count


def compute_session_time_bucket(decision_time_ist: datetime) -> int:
    """Map IST timestamp to 30-min session bucket (``0`` = 09:15-09:44, ..., ``12`` = 15:15+)."""
    mins = decision_time_ist.hour * 60 + decision_time_ist.minute
    rel = max(0, mins - OPEN_MIN_IST)
    return int(rel // 30)


def _compute_ofi_values_for_contract(
    opt_slice: pl.DataFrame,
    *,
    levels: int = 3,
) -> float | None:
    """Compute causal multi-level OFI sum over consecutive ticks for a single contract."""
    if opt_slice.height < 2:
        return None
    total = 0.0
    for lvl in range(1, levels + 1):
        bp_col, bq_col = f"bid_p{lvl}", f"bid_q{lvl}"
        ap_col, aq_col = f"ask_p{lvl}", f"ask_q{lvl}"
        if not all(c in opt_slice.columns for c in (bp_col, bq_col, ap_col, aq_col)):
            if lvl == 1:
                return None
            break
        bp = opt_slice[bp_col].to_numpy().astype(np.float64)
        bq = opt_slice[bq_col].to_numpy().astype(np.float64)
        ap = opt_slice[ap_col].to_numpy().astype(np.float64)
        aq = opt_slice[aq_col].to_numpy().astype(np.float64)
        pbp, pbq, pap, paq = bp[:-1], bq[:-1], ap[:-1], aq[:-1]
        cbp, cbq, cap, caq = bp[1:], bq[1:], ap[1:], aq[1:]
        valid = (
            np.isfinite(pbp)
            & np.isfinite(pbq)
            & np.isfinite(pap)
            & np.isfinite(paq)
            & np.isfinite(cbp)
            & np.isfinite(cbq)
            & np.isfinite(cap)
            & np.isfinite(caq)
        )
        bid_flow = np.where(cbp > pbp, cbq, np.where(cbp == pbp, cbq - pbq, -pbq))
        ask_flow = np.where(cap < pap, caq, np.where(cap == pap, caq - paq, -paq))
        contrib = np.where(valid, bid_flow - ask_flow, 0.0)
        total += float(np.sum(contrib))
    return total if isfinite(total) else None


def _compute_futures_vwap_distance_atr(
    fut_ts: np.ndarray,
    fut_ltp: np.ndarray,
    fut_vol: np.ndarray,
    decision_ns: int,
    *,
    bar_minutes: int = 5,
    min_bars_for_atr: int = 3,
) -> tuple[float | None, str | None]:
    """Compute causal futures ``(price - VWAP) / ATR`` strictly from ticks ``<= decision_ns``."""
    idx_end = int(np.searchsorted(fut_ts, decision_ns, side="right"))
    if idx_end == 0:
        return None, "missing_futures_ticks"
    ts_s = fut_ts[:idx_end]
    px = fut_ltp[:idx_end]
    vol = fut_vol[:idx_end]
    valid = np.isfinite(px) & (px > 0.0)
    if not np.any(valid):
        return None, "no_valid_futures_price"
    ts_s = ts_s[valid]
    px = px[valid]
    vol = np.where(np.isfinite(vol[valid]) & (vol[valid] >= 0.0), vol[valid], 0.0)

    # Incremental volume weights (clip negative counter resets to 0).
    if px.size >= 2:
        dv = np.empty_like(vol)
        dv[0] = 0.0
        dv[1:] = np.maximum(np.diff(vol), 0.0)
    else:
        dv = np.zeros_like(vol)

    sum_dv = float(np.sum(dv))
    vwap = float(np.sum(px * dv) / sum_dv) if sum_dv > 0.0 else float(np.mean(px))
    curr_px = float(px[-1])

    # Build completed bar ranges strictly up to decision_ns (bar_minutes bins from start of day).
    bar_ns = bar_minutes * 60 * 1_000_000_000
    day_bucket = ts_s // bar_ns
    uniq_bars = np.unique(day_bucket)
    if uniq_bars.size < min_bars_for_atr:
        return None, "insufficient_futures_bars_for_atr"
    # True range per bar (high - low, or |high - prev_close|, |low - prev_close|).
    highs = np.empty(uniq_bars.size, dtype=np.float64)
    lows = np.empty(uniq_bars.size, dtype=np.float64)
    closes = np.empty(uniq_bars.size, dtype=np.float64)
    for b_i, b_id in enumerate(uniq_bars):
        mask = day_bucket == b_id
        b_px = px[mask]
        highs[b_i] = float(np.max(b_px))
        lows[b_i] = float(np.min(b_px))
        closes[b_i] = float(b_px[-1])

    trs = np.empty(uniq_bars.size, dtype=np.float64)
    trs[0] = highs[0] - lows[0]
    if uniq_bars.size > 1:
        prev_c = closes[:-1]
        trs[1:] = np.maximum.reduce(
            [highs[1:] - lows[1:], np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)]
        )
    atr = float(np.mean(trs[-min(14, trs.size) :]))
    if not isfinite(atr) or atr <= 1e-6:
        return None, "zero_futures_atr"
    return (curr_px - vwap) / atr, None


def _lookup_price_at_or_before(
    ts_ns: np.ndarray,
    vals: np.ndarray,
    target_ns: int,
) -> float | None:
    pos = int(np.searchsorted(ts_ns, target_ns, side="right")) - 1
    if pos < 0:
        return None
    v = float(vals[pos])
    return v if isfinite(v) and v > 0.0 else None


def compute_intraday_v2_features_at(
    *,
    decision_time_ist: datetime,
    trade_date: date,
    expiry_date: date,
    spot_ts_ns: np.ndarray,
    spot_ltp: np.ndarray,
    fut_ts_ns: np.ndarray,
    fut_ltp: np.ndarray,
    fut_vol: np.ndarray,
    opt_window_df: pl.DataFrame,
    opt_latest_row: dict[str, Any] | None,
    holidays: dict[date, str],
    vix_ts_ns: np.ndarray | None = None,
    vix_ltp: np.ndarray | None = None,
    ofi_window_minutes: int = 5,
    ofi_levels: int = 3,
    min_open_delay_minutes: int = 30,
    max_open_start_delay_minutes: int = MAX_OPEN_START_DELAY_MIN,
) -> dict[str, Any]:
    """Compute 8 baseline + 5 candidate ``intraday_v2`` features strictly <= ``decision_time_ist``.

    Shared pure builder for offline training dataset generation and live inference parity.
    Caller may pass full-session sorted arrays for speed; every lookup uses ``side="right"``
    against ``decision_time_ist`` so zero future rows can ever affect the output.
    """
    dec_ns = int(np.datetime64(decision_time_ist, "ns").astype("int64"))
    open_dt = datetime.combine(trade_date, datetime.min.time()) + timedelta(hours=9, minutes=15)
    open_ns = int(np.datetime64(open_dt, "ns").astype("int64"))
    max_open_ns = open_ns + max_open_start_delay_minutes * 60 * 1_000_000_000
    elapsed_min = (dec_ns - open_ns) / 60_000_000_000.0

    # Strictly causal slice for spot
    spot_curr = _lookup_price_at_or_before(spot_ts_ns, spot_ltp, dec_ns)
    spot_open_pos = int(np.searchsorted(spot_ts_ns, open_ns, side="left"))
    spot_end_pos = int(np.searchsorted(spot_ts_ns, dec_ns, side="right"))
    spot_open: float | None = None
    late_session_start = False
    if spot_open_pos < spot_end_pos:
        if int(spot_ts_ns[spot_open_pos]) > max_open_ns:
            late_session_start = True
        else:
            val = float(spot_ltp[spot_open_pos])
            if isfinite(val) and val > 0.0:
                spot_open = val

    # 1. opening_momentum_30m
    opening_mom: float | None = None
    opening_mom_reason: str | None = None
    if elapsed_min < min_open_delay_minutes:
        opening_mom_reason = "before_30m_open"
    elif late_session_start:
        opening_mom_reason = "late_session_start"
    elif spot_curr is None or spot_open is None:
        opening_mom_reason = "missing_spot_open_or_current"
    else:
        opening_mom = (spot_curr - spot_open) / spot_open

    # 2. spot_return_15m
    s_15m_ns = dec_ns - 15 * 60 * 1_000_000_000
    spot_15 = _lookup_price_at_or_before(spot_ts_ns, spot_ltp, s_15m_ns)
    spot_ret_15m: float | None = None
    spot_ret_15m_reason: str | None = None
    if spot_curr is None or spot_15 is None:
        spot_ret_15m_reason = "missing_spot_15m_lookback"
    else:
        spot_ret_15m = (spot_curr - spot_15) / spot_15

    # 3. spot_return_30m
    s_30m_ns = dec_ns - 30 * 60 * 1_000_000_000
    spot_30 = _lookup_price_at_or_before(spot_ts_ns, spot_ltp, s_30m_ns)
    spot_ret_30m: float | None = None
    spot_ret_30m_reason: str | None = None
    if spot_curr is None or spot_30 is None:
        spot_ret_30m_reason = "missing_spot_30m_lookback"
    else:
        spot_ret_30m = (spot_curr - spot_30) / spot_30

    # 4. vwap_distance_atr (from futures)
    vwap_dist_atr, vwap_reason = _compute_futures_vwap_distance_atr(
        fut_ts_ns, fut_ltp, fut_vol, dec_ns
    )

    # 5. order_flow_imbalance (exact CE or PE contract, strictly <= decision_time_ist)
    win_start = decision_time_ist - timedelta(minutes=ofi_window_minutes)
    causal_opt_win = opt_window_df.filter(
        (pl.col("received_at_ist") >= win_start)
        & (pl.col("received_at_ist") <= decision_time_ist)
    ).sort("received_at_ist")
    ofi_val = _compute_ofi_values_for_contract(causal_opt_win, levels=ofi_levels)
    ofi_reason = None if ofi_val is not None else "insufficient_option_depth_ticks"

    # 6. book_pressure (exact CE or PE contract at <= decision_time_ist)
    bp_val: float | None = None
    bp_reason: str | None = None
    if opt_latest_row is None:
        bp_reason = "missing_option_tick"
    else:
        raw_bp = opt_latest_row.get("book_pressure")
        if isinstance(raw_bp, (int, float)) and isfinite(float(raw_bp)):
            bp_val = float(raw_bp)
        else:
            bp_reason = "missing_book_pressure"

    # 7. session_time_bucket
    bucket = compute_session_time_bucket(decision_time_ist)

    # 8. trading_days_to_expiry (dated market calendar)
    tdte = trading_days_between(trade_date, expiry_date, holidays=holidays)

    # ---- 5 Candidate features (computed & logged; NOT used by baseline model) ----
    opt_5m_ago_df = opt_window_df.filter(
        pl.col("received_at_ist") <= decision_time_ist - timedelta(minutes=5)
    ).sort("received_at_ist")
    opt_5m_ago_row = (
        opt_5m_ago_df.tail(1).to_dicts()[0] if opt_5m_ago_df.height > 0 else None
    )

    # C1. iv_change_5m (exact CE/PE contract)
    iv_change_5m: float | None = None
    iv_change_5m_reason: str | None = None
    curr_iv = opt_latest_row.get("iv") if opt_latest_row is not None else None
    prev_iv = opt_5m_ago_row.get("iv") if opt_5m_ago_row is not None else None
    if (
        isinstance(curr_iv, (int, float))
        and isinstance(prev_iv, (int, float))
        and isfinite(float(curr_iv))
        and isfinite(float(prev_iv))
        and float(curr_iv) > 0.0
        and float(prev_iv) > 0.0
    ):
        iv_change_5m = float(curr_iv) - float(prev_iv)
    else:
        iv_change_5m_reason = "missing_option_iv_or_5m_lookback"

    # C2. india_vix_level (latest valid VIX <= decision_time_ist)
    india_vix_level: float | None = None
    india_vix_level_reason: str | None = None
    if vix_ts_ns is not None and vix_ltp is not None and vix_ts_ns.size > 0:
        india_vix_level = _lookup_price_at_or_before(vix_ts_ns, vix_ltp, dec_ns)
    if india_vix_level is None and opt_latest_row is not None:
        raw_vix = opt_latest_row.get("india_vix_at_tick")
        if isinstance(raw_vix, (int, float)) and isfinite(float(raw_vix)) and float(raw_vix) > 0.0:
            india_vix_level = float(raw_vix)
    if india_vix_level is None:
        india_vix_level_reason = "missing_india_vix"

    # C3. basis_pts (latest futures LTP - spot LTP <= decision_time_ist)
    basis_pts: float | None = None
    basis_pts_reason: str | None = None
    fut_curr = _lookup_price_at_or_before(fut_ts_ns, fut_ltp, dec_ns)
    if fut_curr is not None and spot_curr is not None:
        basis_pts = fut_curr - spot_curr
    elif opt_latest_row is not None:
        raw_basis = opt_latest_row.get("basis_pts")
        if isinstance(raw_basis, (int, float)) and isfinite(float(raw_basis)):
            basis_pts = float(raw_basis)
    if basis_pts is None:
        basis_pts_reason = "missing_futures_or_spot"

    # C4. oi_change_5m (exact CE/PE contract OI delta over last 5m)
    oi_change_5m: float | None = None
    oi_change_5m_reason: str | None = None
    curr_oi = opt_latest_row.get("open_interest") if opt_latest_row is not None else None
    prev_oi = opt_5m_ago_row.get("open_interest") if opt_5m_ago_row is not None else None
    if (
        isinstance(curr_oi, (int, float))
        and isinstance(prev_oi, (int, float))
        and isfinite(float(curr_oi))
        and isfinite(float(prev_oi))
    ):
        oi_change_5m = float(curr_oi) - float(prev_oi)
    else:
        oi_change_5m_reason = "missing_option_oi_or_5m_lookback"

    # C5. spread_bps (exact CE/PE contract L1 spread in bps)
    spread_bps: float | None = None
    spread_bps_reason: str | None = None
    if opt_latest_row is not None:
        bid = opt_latest_row.get("bid")
        ask = opt_latest_row.get("ask")
        if (
            isinstance(bid, (int, float))
            and isinstance(ask, (int, float))
            and isfinite(float(bid))
            and isfinite(float(ask))
            and float(bid) > 0.0
            and float(ask) >= float(bid)
        ):
            mid = 0.5 * (float(bid) + float(ask))
            spread_bps = ((float(ask) - float(bid)) / mid) * 10_000.0
    if spread_bps is None:
        spread_bps_reason = "missing_valid_bid_ask"

    return {
        "feature_version": FEATURE_VERSION,
        "opening_momentum_30m": opening_mom,
        "opening_momentum_30m_reason": opening_mom_reason,
        "spot_return_15m": spot_ret_15m,
        "spot_return_15m_reason": spot_ret_15m_reason,
        "spot_return_30m": spot_ret_30m,
        "spot_return_30m_reason": spot_ret_30m_reason,
        "vwap_distance_atr": vwap_dist_atr,
        "vwap_distance_atr_reason": vwap_reason,
        "order_flow_imbalance": ofi_val,
        "order_flow_imbalance_reason": ofi_reason,
        "book_pressure": bp_val,
        "book_pressure_reason": bp_reason,
        "session_time_bucket": bucket,
        "trading_days_to_expiry": tdte,
        "iv_change_5m": iv_change_5m,
        "iv_change_5m_reason": iv_change_5m_reason,
        "india_vix_level": india_vix_level,
        "india_vix_level_reason": india_vix_level_reason,
        "basis_pts": basis_pts,
        "basis_pts_reason": basis_pts_reason,
        "oi_change_5m": oi_change_5m,
        "oi_change_5m_reason": oi_change_5m_reason,
        "spread_bps": spread_bps,
        "spread_bps_reason": spread_bps_reason,
    }
