"""Unit, scale-invariance, and causality tests for ``intraday_v3_features``."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from math import isclose, log

import numpy as np
import polars as pl

from ml.data_processing.intraday_v2_features import compute_intraday_v2_features_at
from ml.data_processing.intraday_v3_features import (
    CALENDAR_YEAR_SECONDS,
    FEATURE_VERSION,
    compute_exact_black76_decay_frac,
    compute_exit_v3_ratios,
    compute_intraday_v3_features_at,
    compute_normalized_ofi_for_contract,
    score_zero_ml_confluence,
)


def _make_opt_df(
    start: datetime,
    *,
    qty_scale: float = 1.0,
    n_ticks: int = 10,
    step_sec: int = 30,
    include_future_spike: bool = False,
    chop: bool = False,
) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for i in range(n_ticks):
        t = start + timedelta(seconds=i * step_sec)
        if chop:
            bp1 = 100.0 + (0.1 if i % 2 == 0 else -0.1)
            ap1 = bp1 + 0.5
            bq1 = 1000.0 * qty_scale
            aq1 = 1000.0 * qty_scale
        else:
            bp1 = 100.0 + 0.05 * i
            ap1 = bp1 + 0.5
            bq1 = (1000.0 + 100.0 * i) * qty_scale
            aq1 = (900.0 - 20.0 * i) * qty_scale
        rows.append(
            {
                "received_at_ist": t,
                "bid_p1": bp1,
                "bid_q1": bq1,
                "ask_p1": ap1,
                "ask_q1": aq1,
                "bid_p2": bp1 - 0.1,
                "bid_q2": 800.0 * qty_scale,
                "ask_p2": ap1 + 0.1,
                "ask_q2": 800.0 * qty_scale,
                "bid_p3": bp1 - 0.2,
                "bid_q3": 600.0 * qty_scale,
                "ask_p3": ap1 + 0.2,
                "ask_q3": 600.0 * qty_scale,
                "bid": bp1,
                "ask": ap1,
                "bid_qty": bq1,
                "ask_qty": aq1,
                "bid_orders": 10.0,
                "ask_orders": 20.0,
                "total_buy_qty": 5000.0 * qty_scale,
                "total_sell_qty": 3000.0 * qty_scale,
                "volume": (10_000.0 + 500.0 * i) * qty_scale,
                "open_interest": (100_000.0 + 250.0 * i) * qty_scale,
                "iv": 0.14 + 0.001 * i,
                "delta": 0.50,
                "vega": 1200.0,
                "theta_per_day": -15.0,
                "forward_price": 25_050.0,
                "strike_price": 25_000.0,
                "option_type": "CE",
                "time_to_expiry_years": 3.0 / 365.0,
                "india_vix_at_tick": 13.0,
            }
        )
    if include_future_spike:
        t_fut = start + timedelta(seconds=n_ticks * step_sec + 1)
        rows.append(
            {
                **rows[-1],
                "received_at_ist": t_fut,
                "bid_p1": 999.0,
                "bid_q1": 1e9,
                "ask_p1": 1000.0,
                "ask_q1": 1.0,
                "volume": 1e12,
                "open_interest": 1e12,
                "iv": 2.5,
            }
        )
    return pl.DataFrame(rows)


def test_ofi_avg_depth_scale_invariant_and_purity_bounded() -> None:
    t0 = datetime(2026, 12, 24, 10, 0, 0)
    df_1x = _make_opt_df(t0, qty_scale=1.0, n_ticks=12)
    df_10x = _make_opt_df(t0, qty_scale=10.0, n_ticks=12)

    raw_1, norm_1, pur_1, err_1 = compute_normalized_ofi_for_contract(df_1x, levels=3)
    raw_10, norm_10, pur_10, err_10 = compute_normalized_ofi_for_contract(df_10x, levels=3)
    assert err_1 is None and err_10 is None
    assert raw_1 is not None and raw_10 is not None
    assert norm_1 is not None and norm_10 is not None
    assert pur_1 is not None and pur_10 is not None

    # Raw OFI scales 10x, normalized ratios are EXACTLY invariant!
    assert isclose(raw_10, raw_1 * 10.0, rel_tol=1e-9)
    assert isclose(norm_10, norm_1, rel_tol=1e-9)
    assert isclose(pur_10, pur_1, rel_tol=1e-9)
    assert -1.0 <= pur_1 <= 1.0

    # Cont et al. avg-depth OFI is in multiples of book depth (does NOT shrink with dN):
    # one-sided sweep across 12 ticks exceeds 1.0x average resting depth.
    assert abs(norm_1) > 1.0

    # Two-way chop produces near-zero purity compared to directional sweep.
    df_chop = _make_opt_df(t0, qty_scale=1.0, n_ticks=12, chop=True)
    _, _, pur_chop, _ = compute_normalized_ofi_for_contract(df_chop, levels=3)
    assert pur_chop is not None
    assert abs(pur_chop) < abs(pur_1)
    assert -1.0 <= pur_chop <= 1.0


def test_exact_black76_decay_uses_calendar_time_and_beats_linear_near_expiry() -> None:
    # 3 DTE: exact 30m repricing matches calendar linear (30/1440), NOT 30/375.
    f_px, k_px, iv = 25_000.0, 25_000.0, 0.14
    d_3d, err = compute_exact_black76_decay_frac(
        forward_price=f_px,
        strike_price=k_px,
        time_to_expiry_years=3.0 / 365.0,
        iv=iv,
        option_type="CE",
        horizon_minutes=30.0,
    )
    assert err is None and d_3d is not None
    # Approx ATM theta_per_day / price ~ 1 / (2 * 3) = 0.167/day -> ~0.35% per 30m calendar.
    assert 0.001 < d_3d < 0.01

    # 0DTE (90 minutes left): convex decay exceeds linear 30/1440 tangent.
    t_90m = (90.0 * 60.0) / CALENDAR_YEAR_SECONDS
    d_90m, err_90 = compute_exact_black76_decay_frac(
        forward_price=f_px,
        strike_price=k_px,
        time_to_expiry_years=t_90m,
        iv=iv,
        option_type="CE",
        horizon_minutes=30.0,
    )
    assert err_90 is None and d_90m is not None
    assert 0.15 < d_90m < 0.30


def test_v3_features_strict_causality_and_v2_parity() -> None:
    trade_dt = date(2026, 12, 24)
    exp_dt = date(2026, 12, 29)
    open_dt = datetime(2026, 12, 24, 9, 15, 0)
    dec_dt = datetime(2026, 12, 24, 10, 0, 0)

    # Build 90 minutes of spot/futures ticks (enough for 5m ATR).
    ts_list = [open_dt + timedelta(seconds=30 * i) for i in range(180)]
    ts_ns = np.array([int(np.datetime64(t, "ns").astype("int64")) for t in ts_list], dtype="int64")
    spot = 25_000.0 + np.sin(np.arange(180) * 0.2) * 20.0 + np.arange(180) * 0.2
    fut = spot + 50.0
    fut_vol = np.arange(180, dtype=np.float64) * 100.0

    opt_clean = _make_opt_df(dec_dt - timedelta(minutes=6), n_ticks=13, step_sec=30)
    opt_dirty = _make_opt_df(
        dec_dt - timedelta(minutes=6), n_ticks=13, step_sec=30, include_future_spike=True
    )
    latest_row = opt_clean.filter(pl.col("received_at_ist") <= dec_dt).tail(1).to_dicts()[0]

    v2 = compute_intraday_v2_features_at(
        decision_time_ist=dec_dt,
        trade_date=trade_dt,
        expiry_date=exp_dt,
        spot_ts_ns=ts_ns,
        spot_ltp=spot,
        fut_ts_ns=ts_ns,
        fut_ltp=fut,
        fut_vol=fut_vol,
        opt_window_df=opt_clean,
        opt_latest_row=latest_row,
        holidays={},
    )
    v3_clean = compute_intraday_v3_features_at(
        decision_time_ist=dec_dt,
        trade_date=trade_dt,
        expiry_date=exp_dt,
        spot_ts_ns=ts_ns,
        spot_ltp=spot,
        fut_ts_ns=ts_ns,
        fut_ltp=fut,
        fut_vol=fut_vol,
        opt_window_df=opt_clean,
        opt_latest_row=latest_row,
        holidays={},
    )
    v3_dirty = compute_intraday_v3_features_at(
        decision_time_ist=dec_dt,
        trade_date=trade_dt,
        expiry_date=exp_dt,
        spot_ts_ns=ts_ns,
        spot_ltp=spot,
        fut_ts_ns=ts_ns,
        fut_ltp=fut,
        fut_vol=fut_vol,
        opt_window_df=opt_dirty,
        opt_latest_row=latest_row,
        holidays={},
    )

    assert v3_clean["feature_version"] == FEATURE_VERSION
    # Exact parity on inherited v2 fields.
    for key in (
        "opening_momentum_30m",
        "spot_return_15m",
        "spot_return_30m",
        "vwap_distance_atr",
        "order_flow_imbalance",
        "book_pressure",
        "session_time_bucket",
        "trading_days_to_expiry",
    ):
        assert v3_clean[key] == v2[key]

    # Strict anti-look-ahead: future spike changes ZERO outputs.
    for key, val in v3_clean.items():
        assert v3_dirty[key] == val, f"Future leak detected in {key}"

    # Verify key dimensionless ratios populated and mathematically consistent.
    assert v3_clean["basis_atr"] is not None and v3_clean["basis_atr"] > 0.0
    assert v3_clean["basis_bps"] is not None and isclose(
        v3_clean["basis_bps"], (50.0 / float(spot[90])) * 10_000.0, rel_tol=1e-6
    )
    assert v3_clean["oi_rel_chg_5m"] is not None and v3_clean["oi_rel_chg_5m"] > 0.0
    assert v3_clean["oi_vol_conviction"] is not None and isclose(
        v3_clean["oi_vol_conviction"], 0.5, rel_tol=1e-9
    )
    assert isclose(v3_clean["order_count_imbalance"], (10.0 - 20.0) / 30.0, rel_tol=1e-9)
    assert isclose(
        v3_clean["avg_order_size_log_ratio"],
        log((latest_row["bid_qty"] / 10.0) / (latest_row["ask_qty"] / 20.0)),
        rel_tol=1e-9,
    )
    assert isclose(v3_clean["total_book_pressure"], 2000.0 / 8000.0, rel_tol=1e-9)
    assert v3_clean["decay_30m_exact_frac"] is not None
    assert v3_clean["expiry_decay_gt_stop"] is False


def test_missing_inputs_fail_closed_and_exit_v3_ratios() -> None:
    empty = pl.DataFrame(
        {
            "received_at_ist": pl.Series([], dtype=pl.Datetime),
            "bid_p1": pl.Series([], dtype=pl.Float64),
            "bid_q1": pl.Series([], dtype=pl.Float64),
            "ask_p1": pl.Series([], dtype=pl.Float64),
            "ask_q1": pl.Series([], dtype=pl.Float64),
        }
    )
    res = compute_intraday_v3_features_at(
        decision_time_ist=datetime(2026, 12, 24, 10, 0, 0),
        trade_date=date(2026, 12, 24),
        expiry_date=date(2026, 12, 29),
        spot_ts_ns=np.array([], dtype="int64"),
        spot_ltp=np.array([], dtype=np.float64),
        fut_ts_ns=np.array([], dtype="int64"),
        fut_ltp=np.array([], dtype=np.float64),
        fut_vol=np.array([], dtype=np.float64),
        opt_window_df=empty,
        opt_latest_row=None,
        holidays={},
    )
    assert res["ofi_avg_depth_norm"] is None
    assert res["ofi_purity"] is None
    assert res["ofi_norm_reason"] == "insufficient_option_depth_ticks"
    assert res["oi_rel_chg_5m"] is None and res["oi_rel_chg_5m_reason"] is not None
    assert res["basis_atr"] is None and res["basis_atr_reason"] is not None
    assert res["decay_30m_exact_frac"] is None

    exit_r = compute_exit_v3_ratios(
        time_held_sec=900.0,
        max_hold_sec=1800.0,
        entry_iv=0.12,
        curr_iv=0.15,
        delta=0.5,
        forward_price=25_000.0,
        mid_price=125.0,
        strike_price=25_000.0,
        time_to_expiry_years=2.0 / 365.0,
        option_type="CE",
    )
    assert isclose(exit_r["time_held_frac"], 0.5, rel_tol=1e-9)
    assert isclose(exit_r["rel_iv_chg_since_entry"], 0.25, rel_tol=1e-9)
    assert isclose(exit_r["omega_leverage"], 100.0, rel_tol=1e-9)
    assert exit_r["decay_remaining_exact_frac"] is not None
    assert exit_r["decay_remaining_exact_frac"] > 0.0


def test_cross_side_skew_turnover_and_basis_change_5m() -> None:
    trade_dt = date(2026, 12, 24)
    exp_dt = date(2026, 12, 29)
    open_dt = datetime(2026, 12, 24, 9, 15, 0)
    dec_dt = datetime(2026, 12, 24, 10, 0, 0)

    ts_list = [open_dt + timedelta(seconds=30 * i) for i in range(180)]
    ts_ns = np.array([int(np.datetime64(t, "ns").astype("int64")) for t in ts_list], dtype="int64")
    spot = np.full(180, 25_000.0, dtype=np.float64)
    # Basis rises by +25 pts over the last 5 minutes (+10 bps intraday change).
    basis_ramp = np.linspace(30.0, 55.0, 180)
    fut = spot + basis_ramp
    fut_vol = np.arange(180, dtype=np.float64) * 100.0

    opt_df = _make_opt_df(dec_dt - timedelta(minutes=6), n_ticks=13, step_sec=30)
    latest = opt_df.filter(pl.col("received_at_ist") <= dec_dt).tail(1).to_dicts()[0]
    opp_prev = {"open_interest": 100_000.0, "volume": 10_000.0, "iv": 0.16}
    opp_latest = {"open_interest": 100_000.0, "volume": 11_000.0, "iv": 0.18}

    res = compute_intraday_v3_features_at(
        decision_time_ist=dec_dt,
        trade_date=trade_dt,
        expiry_date=exp_dt,
        spot_ts_ns=ts_ns,
        spot_ltp=spot,
        fut_ts_ns=ts_ns,
        fut_ltp=fut,
        fut_vol=fut_vol,
        opt_window_df=opt_df,
        opt_latest_row=latest,
        holidays={},
        opp_latest_row=opp_latest,
        opp_prev_row=opp_prev,
    )
    assert res["basis_change_5m_bps"] is not None and res["basis_change_5m_bps"] > 0.0
    # Current CE IV is latest['iv'] (~0.152), peer PE IV is 0.18 -> positive skew.
    assert isclose(res["atm_iv_skew_pe_minus_ce"], 0.18 - float(latest["iv"]), rel_tol=1e-9)
    assert res["ce_minus_pe_turnover_imb"] is not None
    assert -1.0 <= res["ce_minus_pe_turnover_imb"] <= 1.0


def test_score_zero_ml_confluence_rules_a_b_c() -> None:
    row_pe = {
        "option_type": "PE",
        "spot_return_15m": -0.0020,  # +20 bps aligned PE momentum
        "ofi_purity": 0.08,
        "book_pressure": 0.12,
        "decay_30m_exact_frac": 0.02,
        "oi_vol_conviction": 0.0,  # fails rule_b
        "vol_oi_turnover_5m": 0.15,
        "ce_minus_pe_turnover_imb": -0.20,  # PE > CE -> aligned for PE
    }
    assert score_zero_ml_confluence(row_pe, rule="rule_a") > 0.0
    assert score_zero_ml_confluence(row_pe, rule="rule_b") == -1.0
    assert score_zero_ml_confluence(row_pe, rule="rule_c") == -1.0

    # Raising conviction activates rule_b and rule_c
    row_pe["oi_vol_conviction"] = 0.05
    assert score_zero_ml_confluence(row_pe, rule="rule_b") > 0.0
    assert score_zero_ml_confluence(row_pe, rule="rule_c") > 0.0

    # Opposite CE/PE turnover blocks rule_c while preserving rule_b
    row_pe["ce_minus_pe_turnover_imb"] = 0.15
    assert score_zero_ml_confluence(row_pe, rule="rule_b") > 0.0
    assert score_zero_ml_confluence(row_pe, rule="rule_c") == -1.0

    # min_oi_vol_conviction filters churn (0.005 < 0.01) while preserving default (>0.0)
    row_churn = dict(row_pe, oi_vol_conviction=0.005, ce_minus_pe_turnover_imb=-0.20)
    assert score_zero_ml_confluence(row_churn, rule="rule_c") > 0.0
    assert score_zero_ml_confluence(row_churn, rule="rule_c", min_oi_vol_conviction=0.01) == -1.0
    assert (
        score_zero_ml_confluence(
            dict(row_churn, oi_vol_conviction=0.01),
            rule="rule_c",
            min_oi_vol_conviction=0.01,
        )
        > 0.0
    )


