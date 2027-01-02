"""Strictly causal ``intraday_v3`` dimensionless ratio feature builder (candidate track).

Keeps ``ml/data_processing/intraday_v2_features.py`` frozen as the control benchmark.
Every feature at decision time ``t`` uses ONLY rows with ``received_at_ist <= t``
inside the same ``trade_date``. Missing or zero-denominator values return ``None``
with an explicit reason string; never forward-filled from future data.

Design principles (post-review verified):
  - Cont, Cucuringu & Zhang (2023, arXiv:2112.13213v4) avg-depth OFI scaling:
      Q_avg = (1/M) * sum_{m=1..M} [1/(2*dN) * sum_n (bid_q + ask_q)]
      ofi_avg_depth_norm = OFI_5m / Q_avg   (unbounded multiples of avg book depth;
                                             does NOT shrink with snapshot frequency)
  - Gross-flow purity ratio:
      ofi_purity = OFI_5m / sum_{m,n} (|bid_flow| + |ask_flow|)   (strictly in [-1, 1])
  - Exact Black-76 time-decay fraction (calendar time 365 * 86400 s, never 30/375):
      decay_30m_exact_frac = (V(F,K,T,IV) - V(F,K,max(0, T-dt_30m),IV)) / V(F,K,T,IV)
  - Futures basis scaling without 1/T_fut expiry blow-up:
      basis_atr = (F - S) / ATR_{14,5m}   (plus basis_bps = (F - S) / S * 10_000)
  - Note: Black-76 implied Gamma/Theta obeys (0.5*Gamma*F^2*IV^2) / |Theta_ann - rV| == 1,
    so naive implied Gamma/Theta is deliberately excluded.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from math import isfinite, log, sqrt
from typing import Any, Literal

import numpy as np
import polars as pl

from ml.data_processing.intraday_v2_features import (
    MAX_OPEN_START_DELAY_MIN,
    compute_intraday_v2_features_at,
)
from ml.data_processing.pricing import black76_price

FEATURE_VERSION = "intraday_v3"
CALENDAR_YEAR_SECONDS = 365.0 * 86_400.0
DEFAULT_RISK_FREE_RATE = 0.065
DEFAULT_DECAY_HORIZON_MIN = 30.0
DEFAULT_STOP_WIDTH_FRAC = 0.12
DEFAULT_MIN_DENOM_EPS = 1e-9

CORE_V3_RATIO_NAMES: tuple[str, ...] = (
    "opening_momentum_30m",
    "spot_return_15m",
    "spot_return_30m",
    "vwap_distance_atr",
    "ofi_avg_depth_norm",
    "ofi_purity",
    "book_pressure",
    "session_time_bucket",
    "trading_days_to_expiry",
)

CANDIDATE_V3_RATIO_NAMES: tuple[str, ...] = (
    "oi_rel_chg_5m",
    "oi_vol_conviction",
    "vol_oi_turnover_5m",
    "basis_atr",
    "basis_bps",
    "basis_change_5m_bps",
    "rel_iv_chg_5m",
    "iv_over_vix",
    "spread_bps",
    "spread_vol_frac",
    "decay_30m_exact_frac",
    "decay_30m_cal_lin_frac",
    "omega_leverage",
    "std_moneyness_z",
    "order_count_imbalance",
    "avg_order_size_log_ratio",
    "total_book_pressure",
    "atm_iv_skew_pe_minus_ce",
    "ce_minus_pe_turnover_imb",
)

SPARSE_V3_CONFLUENCE_FEATURES: tuple[str, ...] = (
    "spot_return_15m",
    "ofi_purity",
    "oi_vol_conviction",
    "vol_oi_turnover_5m",
    "decay_30m_exact_frac",
    "atm_iv_skew_pe_minus_ce",
)

ZeroMlRuleName = Literal["rule_a", "rule_b", "rule_c"]


def score_zero_ml_confluence(
    row: dict[str, Any],
    *,
    rule: str = "rule_c",
    min_aligned_mom_15m: float = 0.0005,
    min_ofi_purity: float = 0.02,
    min_book_pressure: float = 0.05,
    max_decay_30m_frac: float = 0.05,
    min_vol_oi_turnover_5m: float = 0.10,
    min_oi_vol_conviction: float = 0.0,
) -> float:
    """Return strictly causal zero-ML confluence score (> 0 selects entry; <= 0 skips)."""
    rule_key = rule.strip().lower()
    if rule_key not in ("rule_a", "rule_b", "rule_c"):
        raise ValueError(f"Unsupported zero-ML confluence rule {rule!r}")

    opt_type = str(row.get("option_type") or "").upper()
    if opt_type not in ("CE", "PE"):
        return -1.0
    sgn = 1.0 if opt_type == "CE" else -1.0

    r15 = _finite_float(row.get("spot_return_15m"))
    ofi_p = _finite_float(row.get("ofi_purity"))
    bp = _finite_float(row.get("book_pressure"))
    dec = _finite_float(row.get("decay_30m_exact_frac"))
    if r15 is None or ofi_p is None or bp is None or dec is None:
        return -1.0

    aligned_mom = sgn * r15
    if (
        dec > max_decay_30m_frac
        or aligned_mom < min_aligned_mom_15m
        or ofi_p <= min_ofi_purity
        or bp <= min_book_pressure
    ):
        return -1.0

    score = aligned_mom * 10_000.0 + ofi_p * 100.0
    if rule_key == "rule_a":
        return float(score)

    conv = _finite_float(row.get("oi_vol_conviction"))
    turn = _finite_float(row.get("vol_oi_turnover_5m"))
    conv_fail = (
        conv <= 0.0 if min_oi_vol_conviction <= 0.0 else conv < min_oi_vol_conviction
    ) if conv is not None else True
    if turn is None or conv_fail or turn < min_vol_oi_turnover_5m:
        return -1.0
    if rule_key == "rule_b":
        return float(score)

    to_imb = _finite_float(row.get("ce_minus_pe_turnover_imb"))
    if to_imb is None or (sgn * to_imb) <= 0.0:
        return -1.0
    return float(score)


def _pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if isfinite(f) and f > 0.0 else None


def _nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if isfinite(f) and f >= 0.0 else None


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if isfinite(f) else None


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


def compute_futures_atr_causal(
    fut_ts_ns: np.ndarray,
    fut_ltp: np.ndarray,
    decision_ns: int,
    *,
    bar_minutes: int = 5,
    min_bars_for_atr: int = 3,
    atr_window_bars: int = 14,
) -> tuple[float | None, str | None]:
    """Compute causal futures ``ATR`` strictly from ticks with ``ts <= decision_ns``."""
    idx_end = int(np.searchsorted(fut_ts_ns, decision_ns, side="right"))
    if idx_end == 0:
        return None, "missing_futures_ticks"
    ts_s = fut_ts_ns[:idx_end]
    px = fut_ltp[:idx_end]
    valid = np.isfinite(px) & (px > 0.0)
    if not np.any(valid):
        return None, "no_valid_futures_price"
    ts_s = ts_s[valid]
    px = px[valid]

    bar_ns = bar_minutes * 60 * 1_000_000_000
    day_bucket = ts_s // bar_ns
    uniq_bars = np.unique(day_bucket)
    if uniq_bars.size < min_bars_for_atr:
        return None, "insufficient_futures_bars_for_atr"

    highs = np.empty(uniq_bars.size, dtype=np.float64)
    lows = np.empty(uniq_bars.size, dtype=np.float64)
    closes = np.empty(uniq_bars.size, dtype=np.float64)
    for b_i, b_id in enumerate(uniq_bars):
        b_px = px[day_bucket == b_id]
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
    atr = float(np.mean(trs[-min(atr_window_bars, trs.size) :]))
    if not isfinite(atr) or atr <= 1e-6:
        return None, "zero_futures_atr"
    return atr, None


def compute_normalized_ofi_for_contract(
    opt_slice: pl.DataFrame,
    *,
    levels: int = 3,
) -> tuple[float | None, float | None, float | None, str | None]:
    """Compute ``(raw_ofi, ofi_avg_depth_norm, ofi_purity, reason)`` for one contract.

    Follows Cont, Cucuringu & Zhang (2023, arXiv:2112.13213v4) for average depth:
        Q_{avg} = (1 / M_valid) * sum_m (mean_{valid snapshots} (0.5 * (bid_q_m + ask_q_m)))
        ofi_avg_depth_norm = raw_ofi / Q_{avg}

    ``ofi_avg_depth_norm`` is expressed in *multiples of average book depth* (unbounded,
    invariant to snapshot frequency ``dN``). ``ofi_purity`` divides ``raw_ofi`` by
    cumulative ``|bid_flow| + |ask_flow|`` and is strictly bounded in ``[-1.0, 1.0]``.
    """
    if opt_slice.height < 2:
        return None, None, None, "insufficient_option_depth_ticks"

    total_ofi = 0.0
    total_abs_flow = 0.0
    level_mean_depths: list[float] = []

    for lvl in range(1, levels + 1):
        bp_col, bq_col = f"bid_p{lvl}", f"bid_q{lvl}"
        ap_col, aq_col = f"ask_p{lvl}", f"ask_q{lvl}"
        if not all(c in opt_slice.columns for c in (bp_col, bq_col, ap_col, aq_col)):
            if lvl == 1:
                return None, None, None, "missing_l1_depth_columns"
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
        if not np.any(valid):
            continue

        bid_flow = np.where(cbp > pbp, cbq, np.where(cbp == pbp, cbq - pbq, -pbq))
        ask_flow = np.where(cap < pap, caq, np.where(cap == pap, caq - paq, -paq))
        total_ofi += float(np.sum(np.where(valid, bid_flow - ask_flow, 0.0)))
        total_abs_flow += float(np.sum(np.where(valid, np.abs(bid_flow) + np.abs(ask_flow), 0.0)))

        # Per-event two-sided average resting depth at this level (Cont et al. 2023).
        lvl_depths = 0.5 * (cbq[valid] + caq[valid])
        mean_lvl_d = float(np.mean(lvl_depths))
        if isfinite(mean_lvl_d) and mean_lvl_d >= 0.0:
            level_mean_depths.append(mean_lvl_d)

    if not isfinite(total_ofi) or not level_mean_depths:
        return None, None, None, "no_valid_depth_transitions"

    q_avg = float(np.mean(level_mean_depths))
    ofi_avg_depth_norm = (
        float(total_ofi / q_avg) if isfinite(q_avg) and q_avg > DEFAULT_MIN_DENOM_EPS else None
    )
    ofi_purity = (
        float(total_ofi / total_abs_flow)
        if isfinite(total_abs_flow) and total_abs_flow > DEFAULT_MIN_DENOM_EPS
        else None
    )
    reason = None if ofi_avg_depth_norm is not None or ofi_purity is not None else "zero_book_depth"
    return total_ofi, ofi_avg_depth_norm, ofi_purity, reason


def compute_exact_black76_decay_frac(
    *,
    forward_price: float | None,
    strike_price: float | None,
    time_to_expiry_years: float | None,
    iv: float | None,
    option_type: str | None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    horizon_minutes: float = DEFAULT_DECAY_HORIZON_MIN,
    min_price_floor: float = 0.05,
) -> tuple[float | None, str | None]:
    """Exact Black-76 time-decay fraction ``(V(T) - V(max(0, T - dt))) / V(T)``.

    Uses calendar time (``365 * 86400 s``) to match ``ml/collector/collect.py``.
    Avoids linear ``theta * dt`` curvature error near 0DTE expiry.
    """
    if (
        forward_price is None
        or strike_price is None
        or time_to_expiry_years is None
        or iv is None
        or option_type is None
    ):
        return None, "missing_black76_inputs"
    if not (
        isfinite(forward_price)
        and forward_price > 0.0
        and isfinite(strike_price)
        and strike_price > 0.0
        and isfinite(time_to_expiry_years)
        and time_to_expiry_years > 0.0
        and isfinite(iv)
        and iv > 0.0
    ):
        return None, "invalid_black76_inputs"

    ot = option_type.strip().upper()
    if ot not in ("CE", "PE"):
        return None, "invalid_option_type"
    is_call = ot == "CE"

    dt_years = max(0.0, horizon_minutes * 60.0) / CALENDAR_YEAR_SECONDS
    t_next = max(0.0, time_to_expiry_years - dt_years)

    v_now = float(
        black76_price(
            forward_price, strike_price, time_to_expiry_years, risk_free_rate, iv, is_call
        )
    )
    if not isfinite(v_now) or v_now <= min_price_floor:
        return None, "option_value_below_floor"
    v_next = float(black76_price(forward_price, strike_price, t_next, risk_free_rate, iv, is_call))
    if not isfinite(v_next):
        return None, "reprice_failed"
    return float((v_now - v_next) / v_now), None


def _signed_imbalance(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or a < 0.0 or b < 0.0:
        return None
    denom = a + b
    if denom <= 0.0:
        return None
    return float((a - b) / denom)


def compute_exit_v3_ratios(
    *,
    time_held_sec: float,
    max_hold_sec: float,
    entry_iv: float | None,
    curr_iv: float | None,
    delta: float | None,
    forward_price: float | None,
    mid_price: float | None,
    strike_price: float | None = None,
    time_to_expiry_years: float | None = None,
    option_type: str | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> dict[str, Any]:
    """Compute scale-invariant contract-state ratios for exit modeling (strictly causal)."""
    time_held_frac = (
        float(min(max(time_held_sec / max_hold_sec, 0.0), 1.0))
        if max_hold_sec > 0.0 and isfinite(time_held_sec)
        else None
    )
    rel_iv_chg_since_entry = (
        float((curr_iv - entry_iv) / entry_iv)
        if entry_iv is not None and curr_iv is not None and entry_iv > 0.0 and curr_iv > 0.0
        else None
    )
    omega = (
        float(abs(delta) * forward_price / mid_price)
        if delta is not None
        and forward_price is not None
        and mid_price is not None
        and forward_price > 0.0
        and mid_price > 0.0
        else None
    )
    rem_min = max(0.0, max_hold_sec - time_held_sec) / 60.0 if max_hold_sec > 0.0 else 0.0
    decay_rem_frac, decay_rem_reason = compute_exact_black76_decay_frac(
        forward_price=forward_price,
        strike_price=strike_price,
        time_to_expiry_years=time_to_expiry_years,
        iv=curr_iv,
        option_type=option_type,
        risk_free_rate=risk_free_rate,
        horizon_minutes=rem_min,
    )
    return {
        "time_held_frac": time_held_frac,
        "rel_iv_chg_since_entry": rel_iv_chg_since_entry,
        "omega_leverage": omega,
        "decay_remaining_exact_frac": decay_rem_frac,
        "decay_remaining_exact_frac_reason": decay_rem_reason,
    }


def compute_intraday_v3_features_at(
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
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    decay_horizon_minutes: float = DEFAULT_DECAY_HORIZON_MIN,
    stop_width_frac: float = DEFAULT_STOP_WIDTH_FRAC,
    opp_latest_row: dict[str, Any] | None = None,
    opp_prev_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute strictly causal ``intraday_v3`` dimensionless features at ``<= decision_time_ist``.

    Preserves all ``intraday_v2`` baseline & candidate outputs via delegation (zero drift),
    then appends normalized OFI, relative OI/volume ratios, ``basis_atr`` (no ``1/T_fut``
    singularity), exact Black-76 time-decay fraction, option elasticity, standardized
    moneyness, volatility-spread fraction, and unused Kotak depth asymmetry ratios.
    """
    base = compute_intraday_v2_features_at(
        decision_time_ist=decision_time_ist,
        trade_date=trade_date,
        expiry_date=expiry_date,
        spot_ts_ns=spot_ts_ns,
        spot_ltp=spot_ltp,
        fut_ts_ns=fut_ts_ns,
        fut_ltp=fut_ltp,
        fut_vol=fut_vol,
        opt_window_df=opt_window_df,
        opt_latest_row=opt_latest_row,
        holidays=holidays,
        vix_ts_ns=vix_ts_ns,
        vix_ltp=vix_ltp,
        ofi_window_minutes=ofi_window_minutes,
        ofi_levels=ofi_levels,
        min_open_delay_minutes=min_open_delay_minutes,
        max_open_start_delay_minutes=max_open_start_delay_minutes,
    )

    dec_ns = int(np.datetime64(decision_time_ist, "ns").astype("int64"))
    win_start = decision_time_ist - timedelta(minutes=ofi_window_minutes)
    causal_opt_win = opt_window_df.filter(
        (pl.col("received_at_ist") >= win_start)
        & (pl.col("received_at_ist") <= decision_time_ist)
    ).sort("received_at_ist")

    # 1. Normalized OFI (Cont et al. avg-depth + strictly bounded gross-flow purity)
    _raw_ofi, ofi_avg_depth_norm, ofi_purity, ofi_norm_reason = compute_normalized_ofi_for_contract(
        causal_opt_win, levels=ofi_levels
    )

    # 2. Causal 5m lookback row for OI, volume, and IV ratios
    lookback_5m_df = opt_window_df.filter(
        pl.col("received_at_ist") <= decision_time_ist - timedelta(minutes=ofi_window_minutes)
    ).sort("received_at_ist")
    opt_prev_row = lookback_5m_df.tail(1).to_dicts()[0] if lookback_5m_df.height > 0 else None

    curr_oi = _nonneg_float(opt_latest_row.get("open_interest")) if opt_latest_row else None
    prev_oi = _nonneg_float(opt_prev_row.get("open_interest")) if opt_prev_row else None
    curr_vol = _nonneg_float(opt_latest_row.get("volume")) if opt_latest_row else None
    prev_vol = _nonneg_float(opt_prev_row.get("volume")) if opt_prev_row else None
    d_vol_5m: float | None = None
    if curr_vol is not None and prev_vol is not None:
        # Clip cumulative counter resets to 0 rather than emitting negative volume.
        d_vol_5m = max(0.0, curr_vol - prev_vol)

    oi_rel_chg_5m: float | None = None
    oi_rel_chg_5m_reason: str | None = None
    if curr_oi is not None and prev_oi is not None and prev_oi > 0.0:
        oi_rel_chg_5m = float((curr_oi - prev_oi) / prev_oi)
    else:
        oi_rel_chg_5m_reason = "missing_or_zero_prev_oi"

    oi_vol_conviction: float | None = None
    oi_vol_conviction_reason: str | None = None
    if curr_oi is not None and prev_oi is not None and d_vol_5m is not None and d_vol_5m > 0.0:
        oi_vol_conviction = float((curr_oi - prev_oi) / d_vol_5m)
    else:
        oi_vol_conviction_reason = "missing_oi_or_zero_dvol"

    vol_oi_turnover_5m: float | None = None
    vol_oi_turnover_5m_reason: str | None = None
    if d_vol_5m is not None and curr_oi is not None and curr_oi > 0.0:
        vol_oi_turnover_5m = float(d_vol_5m / curr_oi)
    else:
        vol_oi_turnover_5m_reason = "missing_dvol_or_zero_oi"

    # 3. Futures basis scaled by ATR and spot (NO 1/T_fut division — safe on expiry day!)
    spot_curr = _lookup_price_at_or_before(spot_ts_ns, spot_ltp, dec_ns)
    basis_pts = _finite_float(base.get("basis_pts"))
    fut_atr, atr_reason = compute_futures_atr_causal(fut_ts_ns, fut_ltp, dec_ns)
    basis_atr: float | None = None
    basis_atr_reason: str | None = None
    if basis_pts is not None and fut_atr is not None and fut_atr > 0.0:
        basis_atr = float(basis_pts / fut_atr)
    else:
        basis_atr_reason = base.get("basis_pts_reason") or atr_reason or "missing_basis_or_atr"

    basis_bps: float | None = None
    basis_bps_reason: str | None = None
    if basis_pts is not None and spot_curr is not None and spot_curr > 0.0:
        basis_bps = float((basis_pts / spot_curr) * 10_000.0)
    else:
        basis_bps_reason = "missing_basis_or_spot"

    # Intraday 5m change in futures basis (roll-safe momentum, no rollover jump).
    prev_5m_ns = dec_ns - ofi_window_minutes * 60 * 1_000_000_000
    spot_prev_5m = _lookup_price_at_or_before(spot_ts_ns, spot_ltp, prev_5m_ns)
    fut_prev_5m = _lookup_price_at_or_before(fut_ts_ns, fut_ltp, prev_5m_ns)
    basis_change_5m_bps: float | None = None
    basis_change_5m_bps_reason: str | None = None
    if (
        basis_pts is not None
        and spot_curr is not None
        and spot_curr > 0.0
        and spot_prev_5m is not None
        and fut_prev_5m is not None
    ):
        prev_basis_pts = fut_prev_5m - spot_prev_5m
        basis_change_5m_bps = float(((basis_pts - prev_basis_pts) / spot_curr) * 10_000.0)
    else:
        basis_change_5m_bps_reason = "missing_basis_5m_lookback"

    # 4. Volatility ratios (relative IV shock & IV / India VIX)
    curr_iv = _pos_float(opt_latest_row.get("iv")) if opt_latest_row else None
    prev_iv = _pos_float(opt_prev_row.get("iv")) if opt_prev_row else None
    rel_iv_chg_5m: float | None = None
    rel_iv_chg_5m_reason: str | None = None
    if curr_iv is not None and prev_iv is not None:
        rel_iv_chg_5m = float((curr_iv - prev_iv) / prev_iv)
    else:
        rel_iv_chg_5m_reason = "missing_iv_or_5m_lookback"

    vix_lvl = _pos_float(base.get("india_vix_level"))
    iv_over_vix: float | None = None
    iv_over_vix_reason: str | None = None
    if curr_iv is not None and vix_lvl is not None:
        # collect.py stores IV in decimals (e.g. 0.13); India VIX is quoted in % pts (e.g. 13.0).
        iv_over_vix = float((100.0 * curr_iv) / vix_lvl)
    else:
        iv_over_vix_reason = "missing_iv_or_vix"

    # 5. Dimensionless option quote / Greek ratios (no implied Gamma/Theta PDE identity!)
    bid = _pos_float(opt_latest_row.get("bid")) if opt_latest_row else None
    ask = _pos_float(opt_latest_row.get("ask")) if opt_latest_row else None
    if bid is not None and ask is not None and ask >= bid:
        mid: float | None = 0.5 * (bid + ask)
        spread_pts: float | None = ask - bid
    else:
        mid = None
        spread_pts = None

    vega = _pos_float(opt_latest_row.get("vega")) if opt_latest_row else None
    spread_vol_frac: float | None = None
    spread_vol_frac_reason: str | None = None
    if spread_pts is not None and vega is not None and curr_iv is not None:
        # collect.py Vega is dV/d(sigma) per 1.00 vol, so spread/(vega*iv) is dimensionless.
        spread_vol_frac = float(spread_pts / (vega * curr_iv))
    else:
        spread_vol_frac_reason = "missing_spread_vega_or_iv"

    fwd = _pos_float(opt_latest_row.get("forward_price")) if opt_latest_row else None
    if fwd is None:
        fwd = _lookup_price_at_or_before(fut_ts_ns, fut_ltp, dec_ns) or spot_curr
    strike = _pos_float(opt_latest_row.get("strike_price")) if opt_latest_row else None
    t_years = _pos_float(opt_latest_row.get("time_to_expiry_years")) if opt_latest_row else None
    opt_type_raw = opt_latest_row.get("option_type") if opt_latest_row else None
    opt_type = str(opt_type_raw) if isinstance(opt_type_raw, str) else None
    delta = _finite_float(opt_latest_row.get("delta")) if opt_latest_row else None
    theta_day = _finite_float(opt_latest_row.get("theta_per_day")) if opt_latest_row else None

    decay_30m_exact_frac, decay_30m_reason = compute_exact_black76_decay_frac(
        forward_price=fwd,
        strike_price=strike,
        time_to_expiry_years=t_years,
        iv=curr_iv,
        option_type=opt_type,
        risk_free_rate=risk_free_rate,
        horizon_minutes=decay_horizon_minutes,
    )
    decay_30m_cal_lin_frac: float | None = None
    if theta_day is not None and mid is not None and mid > 0.0:
        # Calendar-time factor (1440 min/day) matching collect.py's theta_ann / 365.0.
        decay_30m_cal_lin_frac = float(abs(theta_day) * (decay_horizon_minutes / 1440.0) / mid)

    omega_leverage: float | None = None
    omega_reason: str | None = None
    if delta is not None and fwd is not None and mid is not None and mid > 0.0:
        omega_leverage = float(abs(delta) * fwd / mid)
    else:
        omega_reason = "missing_delta_forward_or_mid"

    std_moneyness_z: float | None = None
    std_moneyness_reason: str | None = None
    if fwd is not None and strike is not None and curr_iv is not None and t_years is not None:
        denom_z = curr_iv * sqrt(t_years)
        if denom_z > DEFAULT_MIN_DENOM_EPS:
            std_moneyness_z = float(log(fwd / strike) / denom_z)
        else:
            std_moneyness_reason = "zero_vol_sqrt_t"
    else:
        std_moneyness_reason = "missing_fwd_strike_iv_or_t"

    expiry_decay_gt_stop: bool | None = (
        bool(decay_30m_exact_frac > stop_width_frac) if decay_30m_exact_frac is not None else None
    )

    # 6. Unused Kotak depth microstructure ratios (zero EC2 changes needed)
    bid_orders = _nonneg_float(opt_latest_row.get("bid_orders")) if opt_latest_row else None
    ask_orders = _nonneg_float(opt_latest_row.get("ask_orders")) if opt_latest_row else None
    bid_qty_l1 = _nonneg_float(opt_latest_row.get("bid_qty")) if opt_latest_row else None
    ask_qty_l1 = _nonneg_float(opt_latest_row.get("ask_qty")) if opt_latest_row else None
    tot_buy_qty = _nonneg_float(opt_latest_row.get("total_buy_qty")) if opt_latest_row else None
    tot_sell_qty = _nonneg_float(opt_latest_row.get("total_sell_qty")) if opt_latest_row else None

    order_count_imbalance = _signed_imbalance(bid_orders, ask_orders)
    order_count_imbalance_reason = (
        None if order_count_imbalance is not None else "missing_or_zero_order_counts"
    )

    avg_order_size_log_ratio: float | None = None
    avg_order_size_log_ratio_reason: str | None = None
    if (
        bid_qty_l1 is not None
        and ask_qty_l1 is not None
        and bid_orders is not None
        and ask_orders is not None
        and bid_qty_l1 > 0.0
        and ask_qty_l1 > 0.0
        and bid_orders > 0.0
        and ask_orders > 0.0
    ):
        avg_bid_sz = bid_qty_l1 / bid_orders
        avg_ask_sz = ask_qty_l1 / ask_orders
        avg_order_size_log_ratio = float(log(avg_bid_sz / avg_ask_sz))
    else:
        avg_order_size_log_ratio_reason = "missing_or_zero_l1_qty_or_orders"

    total_book_pressure = _signed_imbalance(tot_buy_qty, tot_sell_qty)
    total_book_pressure_reason = (
        None if total_book_pressure is not None else "missing_or_zero_total_book_qty"
    )

    # 7. Cross-side CE vs PE chain ratios (optional opposite contract at same strike)
    atm_iv_skew_pe_minus_ce: float | None = None
    atm_iv_skew_reason: str | None = None
    ce_minus_pe_turnover_imb: float | None = None
    ce_minus_pe_turnover_imb_reason: str | None = None

    opp_iv = _pos_float(opp_latest_row.get("iv")) if opp_latest_row else None
    if curr_iv is not None and opp_iv is not None and opt_type in ("CE", "PE"):
        if opt_type == "CE":
            atm_iv_skew_pe_minus_ce = float(opp_iv - curr_iv)
        else:
            atm_iv_skew_pe_minus_ce = float(curr_iv - opp_iv)
    else:
        atm_iv_skew_reason = "missing_cross_side_iv"

    opp_oi = _nonneg_float(opp_latest_row.get("open_interest")) if opp_latest_row else None
    opp_cvol = _nonneg_float(opp_latest_row.get("volume")) if opp_latest_row else None
    opp_pvol = _nonneg_float(opp_prev_row.get("volume")) if opp_prev_row else None
    opp_turnover: float | None = None
    if opp_oi is not None and opp_oi > 0.0 and opp_cvol is not None and opp_pvol is not None:
        opp_turnover = float(max(0.0, opp_cvol - opp_pvol) / opp_oi)

    if vol_oi_turnover_5m is not None and opp_turnover is not None and opt_type in ("CE", "PE"):
        ce_to, pe_to = (
            (vol_oi_turnover_5m, opp_turnover)
            if opt_type == "CE"
            else (opp_turnover, vol_oi_turnover_5m)
        )
        ce_minus_pe_turnover_imb = _signed_imbalance(ce_to, pe_to)
        if ce_minus_pe_turnover_imb is None:
            ce_minus_pe_turnover_imb_reason = "zero_combined_turnover"
    else:
        ce_minus_pe_turnover_imb_reason = "missing_cross_side_turnover"

    return {
        **base,
        "feature_version": FEATURE_VERSION,
        "ofi_avg_depth_norm": ofi_avg_depth_norm,
        "ofi_purity": ofi_purity,
        "ofi_norm_reason": ofi_norm_reason,
        "oi_rel_chg_5m": oi_rel_chg_5m,
        "oi_rel_chg_5m_reason": oi_rel_chg_5m_reason,
        "oi_vol_conviction": oi_vol_conviction,
        "oi_vol_conviction_reason": oi_vol_conviction_reason,
        "vol_oi_turnover_5m": vol_oi_turnover_5m,
        "vol_oi_turnover_5m_reason": vol_oi_turnover_5m_reason,
        "basis_atr": basis_atr,
        "basis_atr_reason": basis_atr_reason,
        "basis_bps": basis_bps,
        "basis_bps_reason": basis_bps_reason,
        "basis_change_5m_bps": basis_change_5m_bps,
        "basis_change_5m_bps_reason": basis_change_5m_bps_reason,
        "rel_iv_chg_5m": rel_iv_chg_5m,
        "rel_iv_chg_5m_reason": rel_iv_chg_5m_reason,
        "iv_over_vix": iv_over_vix,
        "iv_over_vix_reason": iv_over_vix_reason,
        "spread_vol_frac": spread_vol_frac,
        "spread_vol_frac_reason": spread_vol_frac_reason,
        "decay_30m_exact_frac": decay_30m_exact_frac,
        "decay_30m_exact_frac_reason": decay_30m_reason,
        "decay_30m_cal_lin_frac": decay_30m_cal_lin_frac,
        "expiry_decay_gt_stop": expiry_decay_gt_stop,
        "omega_leverage": omega_leverage,
        "omega_leverage_reason": omega_reason,
        "std_moneyness_z": std_moneyness_z,
        "std_moneyness_z_reason": std_moneyness_reason,
        "order_count_imbalance": order_count_imbalance,
        "order_count_imbalance_reason": order_count_imbalance_reason,
        "avg_order_size_log_ratio": avg_order_size_log_ratio,
        "avg_order_size_log_ratio_reason": avg_order_size_log_ratio_reason,
        "total_book_pressure": total_book_pressure,
        "total_book_pressure_reason": total_book_pressure_reason,
        "atm_iv_skew_pe_minus_ce": atm_iv_skew_pe_minus_ce,
        "atm_iv_skew_pe_minus_ce_reason": atm_iv_skew_reason,
        "ce_minus_pe_turnover_imb": ce_minus_pe_turnover_imb,
        "ce_minus_pe_turnover_imb_reason": ce_minus_pe_turnover_imb_reason,
    }
