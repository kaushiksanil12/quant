"""Build Prompt v3 Part B Step 3: Exit-state & label dataset generator (CE & PE).

For every simulated entry (with strictly OUT-OF-FOLD entry probabilities), emits
exit-decision states strictly during the open holding window ``(entry_time, fixed_exit_time)``.

Target (both Rs 0 base and Rs 20 stress brokerage):
    ``advantage_hold_inr = net_pnl(hold under +30% / -12% / 30m / 15:10)
                           - net_pnl(sell at next eligible bid after exit_latency_ms)``

Negative ``advantage_hold_inr`` means exiting NOW beats holding under the fixed rules.
Inputs at state time ``t_k`` use ONLY data received by ``t_k`` (strictly causal).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from typing import Any

import numpy as np
import polars as pl

from ml.data_processing.intraday_v2_dataset import (
    DatasetBuilderConfig,
    IntradayOptionCostSchedule,
    compute_round_trip_option_costs,
)
from ml.data_processing.intraday_v2_features import (
    BASELINE_FEATURE_NAMES,
    compute_intraday_v2_features_at,
)


@dataclass(frozen=True, slots=True)
class ExitStateConfig:
    """Sampling and latency config for Part B Step 3 exit-state generation."""

    sample_interval_sec: int = 30
    target_pct: float = 0.30
    stop_pct: float = 0.12
    max_hold_minutes: int = 30
    exit_latency_ms: int = 250


def build_exit_states_for_trade(
    *,
    trade_date: date,
    trading_symbol: str,
    option_type: str,
    expiry_date: date,
    lot_size: int,
    entry_time_ist: datetime,
    fixed_exit_time_ist: datetime,
    entry_ask: float,
    fixed_exit_bid: float,
    fixed_exit_reason: str,
    oof_p_stop: float,
    oof_p_timeout: float,
    oof_p_target: float,
    opt_df: pl.DataFrame,
    spot_ts_ns: np.ndarray,
    spot_ltp: np.ndarray,
    fut_ts_ns: np.ndarray,
    fut_ltp: np.ndarray,
    fut_vol: np.ndarray,
    holidays: dict[date, str],
    cost_schedule: IntradayOptionCostSchedule,
    exit_cfg: ExitStateConfig | None = None,
    feat_cfg: DatasetBuilderConfig | None = None,
) -> list[dict[str, Any]]:
    """Build strictly causal exit-state rows & hold-vs-sell labels for one trade."""
    e_cfg = exit_cfg if exit_cfg is not None else ExitStateConfig()
    f_cfg = feat_cfg if feat_cfg is not None else DatasetBuilderConfig()

    opt_sorted = opt_df.sort("received_at_ist")
    opt_ts_ns = opt_sorted["received_at_ist"].cast(pl.Datetime("ns")).to_numpy().astype("int64")
    opt_bid = opt_sorted["bid"].to_numpy().astype(np.float64)
    opt_ask = opt_sorted["ask"].to_numpy().astype(np.float64)

    entry_ns = int(np.datetime64(entry_time_ist, "ns").astype("int64"))
    fixed_exit_ns = int(np.datetime64(fixed_exit_time_ist, "ns").astype("int64"))
    if fixed_exit_ns <= entry_ns or entry_ask <= 0.0:
        return []

    # Entry IV (strictly at or before entry_time_ist)
    entry_pos = int(np.searchsorted(opt_ts_ns, entry_ns, side="right")) - 1
    entry_iv: float | None = None
    if entry_pos >= 0 and "iv" in opt_sorted.columns:
        raw_e_iv = opt_sorted["iv"][entry_pos]
        if isinstance(raw_e_iv, (int, float)) and isfinite(float(raw_e_iv)) and float(raw_e_iv) > 0:
            entry_iv = float(raw_e_iv)

    # Fixed-rule realized net P&L (both Rs 0 base and Rs 20 stress brokerage)
    fixed_gross = (fixed_exit_bid - entry_ask) * float(lot_size)
    fixed_costs = compute_round_trip_option_costs(
        entry_ask=entry_ask,
        exit_bid=fixed_exit_bid,
        lot_size=lot_size,
        schedule=cost_schedule,
    )
    fixed_net_base = fixed_gross - fixed_costs["costs_base_inr"]
    fixed_net_stress = fixed_gross - fixed_costs["costs_stress_inr"]

    target_px = entry_ask * (1.0 + e_cfg.target_pct)
    stop_px = entry_ask * (1.0 - e_cfg.stop_pct)
    max_hold_sec = float(e_cfg.max_hold_minutes * 60)

    out_rows: list[dict[str, Any]] = []
    step = timedelta(seconds=max(1, e_cfg.sample_interval_sec))
    cur_dt = entry_time_ist + step
    while cur_dt < fixed_exit_time_ist:
        cur_ns = int(np.datetime64(cur_dt, "ns").astype("int64"))
        last_pos = int(np.searchsorted(opt_ts_ns, cur_ns, side="right")) - 1
        if last_pos < 0:
            cur_dt += step
            continue
        cur_row = opt_sorted.slice(last_pos, 1).to_dicts()[0]
        cur_bid = float(opt_bid[last_pos])
        cur_ask = float(opt_ask[last_pos])
        if not (isfinite(cur_bid) and cur_bid > 0.0 and isfinite(cur_ask) and cur_ask >= cur_bid):
            cur_dt += step
            continue

        # Label: next eligible bid at or after cur_time + exit_latency_ms (<= fixed_exit_time).
        sell_target_ns = cur_ns + e_cfg.exit_latency_ms * 1_000_000
        sell_pos = int(np.searchsorted(opt_ts_ns, sell_target_ns, side="left"))
        if sell_pos >= opt_ts_ns.size or int(opt_ts_ns[sell_pos]) > fixed_exit_ns:
            cur_dt += step
            continue
        sell_bid = float(opt_bid[sell_pos])
        if not isfinite(sell_bid) or sell_bid <= 0.0:
            cur_dt += step
            continue

        sell_gross = (sell_bid - entry_ask) * float(lot_size)
        sell_costs = compute_round_trip_option_costs(
            entry_ask=entry_ask,
            exit_bid=sell_bid,
            lot_size=lot_size,
            schedule=cost_schedule,
        )
        sell_net_base = sell_gross - sell_costs["costs_base_inr"]
        sell_net_stress = sell_gross - sell_costs["costs_stress_inr"]

        # Strictly causal market features at cur_dt
        feats = compute_intraday_v2_features_at(
            decision_time_ist=cur_dt,
            trade_date=trade_date,
            expiry_date=expiry_date,
            spot_ts_ns=spot_ts_ns,
            spot_ltp=spot_ltp,
            fut_ts_ns=fut_ts_ns,
            fut_ltp=fut_ltp,
            fut_vol=fut_vol,
            opt_window_df=opt_sorted.slice(0, last_pos + 1),
            opt_latest_row=cur_row,
            holidays=holidays,
            ofi_window_minutes=f_cfg.ofi_window_minutes,
            ofi_levels=f_cfg.ofi_levels,
            min_open_delay_minutes=f_cfg.min_open_delay_minutes,
        )

        # Contract state strictly at <= cur_dt
        time_held_sec = (cur_dt - entry_time_ist).total_seconds()
        time_remaining_sec = max(0.0, max_hold_sec - time_held_sec)
        unrealized_pct = (cur_bid - entry_ask) / entry_ask
        unrealized_gross = (cur_bid - entry_ask) * float(lot_size)
        now_costs = compute_round_trip_option_costs(
            entry_ask=entry_ask,
            exit_bid=cur_bid,
            lot_size=lot_size,
            schedule=cost_schedule,
        )
        unrealized_net_base = unrealized_gross - now_costs["costs_base_inr"]
        mid = 0.5 * (cur_bid + cur_ask)
        spread_bps = ((cur_ask - cur_bid) / mid) * 10_000.0 if mid > 0.0 else None

        cur_iv_raw = cur_row.get("iv")
        cur_iv = (
            float(cur_iv_raw)
            if isinstance(cur_iv_raw, (int, float))
            and isfinite(float(cur_iv_raw))
            and float(cur_iv_raw) > 0.0
            else None
        )
        iv_change_since_entry = (
            cur_iv - entry_iv if cur_iv is not None and entry_iv is not None else None
        )
        delta_raw = cur_row.get("delta")
        theta_raw = cur_row.get("theta_per_day")

        out_rows.append(
            {
                "trade_date": trade_date,
                "trading_symbol": trading_symbol,
                "option_type": option_type,
                "entry_time_ist": entry_time_ist,
                "state_time_ist": cur_dt,
                "fixed_exit_reason": fixed_exit_reason,
                "unrealized_pnl_pct": unrealized_pct,
                "unrealized_pnl_base_inr": unrealized_net_base,
                "time_held_sec": time_held_sec,
                "time_remaining_sec": time_remaining_sec,
                "dist_to_target_pct": (target_px - cur_bid) / entry_ask,
                "dist_to_stop_pct": (cur_bid - stop_px) / entry_ask,
                "spread_bps": spread_bps,
                "delta": float(delta_raw) if isinstance(delta_raw, (int, float)) else None,
                "theta_per_day": (
                    float(theta_raw) if isinstance(theta_raw, (int, float)) else None
                ),
                "iv_change_since_entry": iv_change_since_entry,
                "oof_p_stop": float(oof_p_stop),
                "oof_p_timeout": float(oof_p_timeout),
                "oof_p_target": float(oof_p_target),
                **{name: feats[name] for name in BASELINE_FEATURE_NAMES},
                "sell_now_bid": sell_bid,
                "fixed_net_pnl_base_inr": fixed_net_base,
                "sell_now_net_pnl_base_inr": sell_net_base,
                "advantage_hold_base_inr": fixed_net_base - sell_net_base,
                "fixed_net_pnl_stress_inr": fixed_net_stress,
                "sell_now_net_pnl_stress_inr": sell_net_stress,
                "advantage_hold_stress_inr": fixed_net_stress - sell_net_stress,
            }
        )
        cur_dt += step

    return out_rows
