"""Unit tests for ml.data_processing.exit_dataset (Build Prompt v3 Part B Step 3)."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ml.data_processing.exit_dataset import ExitStateConfig, build_exit_states_for_trade
from ml.data_processing.intraday_v2_dataset import (
    load_intraday_cost_schedules,
    resolve_intraday_cost_schedule,
)
from ml.data_processing.market_calendar import load_holidays


def _make_opt_trace(
    td: date, *, spike_after: datetime | None = None
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = datetime.combine(td, datetime.min.time()) + timedelta(hours=9, minutes=55)
    opt_rows: list[dict[str, Any]] = []
    spot_ts: list[int] = []
    spot_px: list[float] = []
    fut_ts: list[int] = []
    fut_px: list[float] = []
    fut_vol: list[float] = []

    for s in range(0, 600, 10):  # 10 min every 10s
        ts = base + timedelta(seconds=s)
        is_fut = spike_after is not None and ts > spike_after
        bid = 100.0 + (s / 60.0) + (40.0 if is_fut else 0.0)
        ask = bid + 0.5
        opt_rows.append(
            {
                "received_at_ist": ts,
                "bid": bid,
                "ask": ask,
                "book_pressure": 0.1,
                "iv": 0.12 + 0.001 * (s / 60.0),
                "delta": 0.5,
                "theta_per_day": -8.0,
                "open_interest": 50000,
                "india_vix_at_tick": 13.0,
                "basis_pts": 40.0,
                **{f"bid_p{i}": bid - 0.05 * (i - 1) for i in range(1, 4)},
                **{f"bid_q{i}": 100 for i in range(1, 4)},
                **{f"ask_p{i}": ask + 0.05 * (i - 1) for i in range(1, 4)},
                **{f"ask_q{i}": 100 for i in range(1, 4)},
            }
        )
        ns = int(np.datetime64(ts, "ns").astype("int64"))
        spot_ts.append(ns)
        spot_px.append(25000.0 + (s / 60.0) + (200.0 if is_fut else 0.0))
        fut_ts.append(ns)
        fut_px.append(25040.0 + (s / 60.0) + (200.0 if is_fut else 0.0))
        fut_vol.append(1000.0 + s)

    return (
        pl.DataFrame(opt_rows),
        np.array(spot_ts, dtype="int64"),
        np.array(spot_px, dtype=np.float64),
        np.array(fut_ts, dtype="int64"),
        np.array(fut_px, dtype=np.float64),
        np.array(fut_vol, dtype=np.float64),
    )


def test_exit_states_target_math_and_strict_no_lookahead() -> None:
    td = date(2026, 12, 24)
    expiry = date(2026, 12, 29)
    entry_dt = datetime(2026, 12, 24, 10, 0, 0)
    exit_dt = datetime(2026, 12, 24, 10, 4, 0)
    check_dt = datetime(2026, 12, 24, 10, 1, 0)
    sched = resolve_intraday_cost_schedule(load_intraday_cost_schedules(), td)
    holidays = load_holidays()

    def _run(spike_after: datetime | None) -> list[dict[str, Any]]:
        opt_df, s_ts, s_px, f_ts, f_px, f_vol = _make_opt_trace(td, spike_after=spike_after)
        return build_exit_states_for_trade(
            trade_date=td,
            trading_symbol="NIFTY26DEC25000CE",
            option_type="CE",
            expiry_date=expiry,
            lot_size=65,
            entry_time_ist=entry_dt,
            fixed_exit_time_ist=exit_dt,
            entry_ask=101.0,
            fixed_exit_bid=131.5,
            fixed_exit_reason="TARGET",
            oof_p_stop=0.2,
            oof_p_timeout=0.5,
            oof_p_target=0.3,
            opt_df=opt_df,
            spot_ts_ns=s_ts,
            spot_ltp=s_px,
            fut_ts_ns=f_ts,
            fut_ltp=f_px,
            fut_vol=f_vol,
            holidays=holidays,
            cost_schedule=sched,
            exit_cfg=ExitStateConfig(sample_interval_sec=30, exit_latency_ms=250),
        )

    base_rows = _run(None)
    pert_rows = _run(check_dt)
    assert len(base_rows) >= 5

    # Match row at check_dt: every causal feature MUST be identical despite post-check_dt spike!
    rb = next(r for r in base_rows if r["state_time_ist"] == check_dt)
    rp = next(r for r in pert_rows if r["state_time_ist"] == check_dt)
    for col in (
        "unrealized_pnl_pct",
        "unrealized_pnl_base_inr",
        "time_held_sec",
        "time_remaining_sec",
        "dist_to_target_pct",
        "dist_to_stop_pct",
        "spread_bps",
        "delta",
        "theta_per_day",
        "iv_change_since_entry",
        "oof_p_stop",
        "oof_p_timeout",
        "oof_p_target",
        "book_pressure",
        "order_flow_imbalance",
    ):
        assert rb[col] == rp[col], f"Look-ahead leak in exit feature {col}!"

    # Check exact advantage_hold_inr identity for BOTH Rs 0 base and Rs 20 stress brokerage.
    assert math.isclose(
        rb["advantage_hold_base_inr"],
        rb["fixed_net_pnl_base_inr"] - rb["sell_now_net_pnl_base_inr"],
        rel_tol=1e-12,
    )
    assert math.isclose(
        rb["advantage_hold_stress_inr"],
        rb["fixed_net_pnl_stress_inr"] - rb["sell_now_net_pnl_stress_inr"],
        rel_tol=1e-12,
    )
    # Because brokerage Rs 47.20 cancels in (hold - sell_now), advantage should match closely.
    assert math.isclose(
        rb["advantage_hold_base_inr"], rb["advantage_hold_stress_inr"], abs_tol=1e-9
    )
