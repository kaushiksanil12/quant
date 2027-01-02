"""Stage 2 intraday_v2 dataset builder (ticks_v2 -> causal features + triple-barrier labels).

Fixed exit rules (Build Prompt v3):
  - Entry: first valid ask at or after ``decision_time + entry_latency_ms``
  - Target: ``+30%`` gross return on executable bid vs entry ask
  - Stop: ``-12%`` gross return on executable bid vs entry ask
  - Max hold: ``30 minutes`` (and hard session exit cutoff ``15:10 IST`` by default)
  - Exit: first valid bid at or after ``trigger_time + exit_latency_ms``
  - Costs: loaded from ``configs/domain/costs_intraday_v2.yaml`` (verified 0.03553% NSE
    option txn + IPFT, 0.15% post-Budget-2026 STT). Reports BOTH ``Rs 0`` base and
    ``Rs 20/order`` stress brokerage on every row.
  - Overlap weights: normalized average uniqueness across overlapping hold intervals
    within each ``(trade_date, trading_symbol)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import yaml

from core.contracts.paths import CONFIGS_DOMAIN_DIR
from ml.data_processing.intraday_v2_features import (
    BASELINE_FEATURE_NAMES,
    CANDIDATE_FEATURE_NAMES,
    FEATURE_VERSION,
    compute_intraday_v2_features_at,
)
from ml.data_processing.kotak_v2 import quarantine_causal_spot_spikes, validate_kotak_v2_schema
from ml.data_processing.market_calendar import (
    DEFAULT_HOLIDAYS_CSV,
    load_holidays,
    parse_hhmm,
    resolve_market_session_status,
)

DEFAULT_INTRADAY_COSTS_YAML = CONFIGS_DOMAIN_DIR / "costs_intraday_v2.yaml"

LABEL_STOP = 0
LABEL_TIMEOUT = 1
LABEL_TARGET = 2


@dataclass(frozen=True, slots=True)
class IntradayOptionCostSchedule:
    """Verified option cost schedule with both base (Rs 0) and stress (Rs 20) brokerage."""

    version: str
    effective_from: date
    effective_to: date | None
    is_placeholder: bool
    gst_rate: float
    stt_sell_premium_rate: float
    exchange_txn_premium_rate: float
    sebi_turnover_rate: float
    stamp_duty_buy_premium_rate: float
    brokerage_base_inr: float
    brokerage_stress_inr: float


@dataclass(frozen=True, slots=True)
class DatasetBuilderConfig:
    """Configuration for Stage 2 ``intraday_v2`` dataset construction."""

    decision_interval_sec: int = 60
    target_pct: float = 0.30
    stop_pct: float = 0.12
    max_hold_minutes: int = 30
    session_exit_cutoff_ist: str = "15:10"
    entry_latency_ms: int = 250
    exit_latency_ms: int = 250
    strike_band_pts: float = 0.0
    ofi_window_minutes: int = 5
    ofi_levels: int = 3
    min_open_delay_minutes: int = 30
    max_entry_wait_sec: float = 30.0
    require_quality_pass: bool = False
    missing_exit_policy: Literal["fallback_worst_case", "drop"] = "fallback_worst_case"
    costs_yaml_path: Path = DEFAULT_INTRADAY_COSTS_YAML
    holidays_csv_path: Path = DEFAULT_HOLIDAYS_CSV


def load_intraday_cost_schedules(
    yaml_path: Path = DEFAULT_INTRADAY_COSTS_YAML,
) -> list[IntradayOptionCostSchedule]:
    """Load verified intraday option cost schedules from YAML."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Intraday cost schedule YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("versions"), list):
        raise ValueError(f"Invalid cost schedule structure in {yaml_path}")
    schedules: list[IntradayOptionCostSchedule] = []
    for entry in raw["versions"]:
        opts = entry["options"]
        brok = opts["brokerage_scenarios"]
        eff_from = entry["effective_from"]
        eff_to = entry.get("effective_to")
        schedules.append(
            IntradayOptionCostSchedule(
                version=str(entry["version"]),
                effective_from=(
                    eff_from if isinstance(eff_from, date) else date.fromisoformat(str(eff_from))
                ),
                effective_to=(
                    None
                    if eff_to is None
                    else (eff_to if isinstance(eff_to, date) else date.fromisoformat(str(eff_to)))
                ),
                is_placeholder=bool(entry.get("is_placeholder", False)),
                gst_rate=float(entry["gst_rate"]),
                stt_sell_premium_rate=float(opts["stt_sell_premium_rate"]),
                exchange_txn_premium_rate=float(opts["exchange_txn_premium_rate"]),
                sebi_turnover_rate=float(opts["sebi_turnover_rate"]),
                stamp_duty_buy_premium_rate=float(opts["stamp_duty_buy_premium_rate"]),
                brokerage_base_inr=float(brok["base_flat_per_order_inr"]),
                brokerage_stress_inr=float(brok["stress_flat_per_order_inr"]),
            )
        )
    return schedules


def resolve_intraday_cost_schedule(
    schedules: list[IntradayOptionCostSchedule],
    trade_date: date,
) -> IntradayOptionCostSchedule:
    matches = [
        s
        for s in schedules
        if trade_date >= s.effective_from
        and (s.effective_to is None or trade_date <= s.effective_to)
    ]
    if len(matches) != 1:
        names = [m.version for m in matches]
        raise ValueError(f"Expected exactly 1 cost schedule for {trade_date}, found {names}")
    return matches[0]


def compute_round_trip_option_costs(
    *,
    entry_ask: float,
    exit_bid: float,
    lot_size: int,
    schedule: IntradayOptionCostSchedule,
) -> dict[str, float]:
    """Compute exact itemized round-trip option charges for both Rs 0 base and Rs 20 stress."""
    buy_val = entry_ask * float(lot_size)
    sell_val = exit_bid * float(lot_size)
    total_val = buy_val + sell_val

    exch_txn = total_val * schedule.exchange_txn_premium_rate
    sebi = total_val * schedule.sebi_turnover_rate
    stamp_buy = buy_val * schedule.stamp_duty_buy_premium_rate
    stt_sell = sell_val * schedule.stt_sell_premium_rate

    brok_base = 2.0 * schedule.brokerage_base_inr
    brok_stress = 2.0 * schedule.brokerage_stress_inr
    gst_base = schedule.gst_rate * (brok_base + exch_txn + sebi)
    gst_stress = schedule.gst_rate * (brok_stress + exch_txn + sebi)

    costs_base = brok_base + exch_txn + sebi + stamp_buy + stt_sell + gst_base
    costs_stress = brok_stress + exch_txn + sebi + stamp_buy + stt_sell + gst_stress
    return {
        "buy_turnover_inr": buy_val,
        "sell_turnover_inr": sell_val,
        "exchange_txn_inr": exch_txn,
        "sebi_inr": sebi,
        "stamp_duty_inr": stamp_buy,
        "stt_inr": stt_sell,
        "brokerage_base_inr": brok_base,
        "brokerage_stress_inr": brok_stress,
        "gst_base_inr": gst_base,
        "gst_stress_inr": gst_stress,
        "costs_base_inr": costs_base,
        "costs_stress_inr": costs_stress,
    }


def _to_ns_array(series: pl.Series) -> np.ndarray:
    return series.cast(pl.Datetime("ns")).to_numpy().astype("int64")


def compute_overlap_weights(
    entry_ns: np.ndarray,
    exit_ns: np.ndarray,
    group_keys: list[tuple[date, str]],
) -> tuple[np.ndarray, float]:
    """Compute normalized average-uniqueness weights for overlapping hold intervals."""
    n = entry_ns.size
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0
    uniqueness = np.ones(n, dtype=np.float64)
    by_group: dict[tuple[date, str], list[int]] = {}
    for idx, key in enumerate(group_keys):
        by_group.setdefault(key, []).append(idx)

    for idxs in by_group.values():
        g_entry = entry_ns[idxs]
        g_exit = exit_ns[idxs]
        # Count active overlapping intervals on every unique endpoint boundary (Lopez de Prado).
        grid = np.unique(np.concatenate([g_entry, g_exit]))
        if grid.size < 2:
            continue
        mids = 0.5 * (grid[:-1].astype(np.float64) + grid[1:].astype(np.float64))
        active = (g_entry[:, None] <= mids[None, :]) & (mids[None, :] < g_exit[:, None])
        concurrency = np.maximum(active.sum(axis=0), 1)
        for local_i, global_i in enumerate(idxs):
            span = active[local_i]
            if np.any(span):
                uniqueness[global_i] = float(np.mean(1.0 / concurrency[span]))
            else:
                uniqueness[global_i] = 1.0

    mean_u = float(np.mean(uniqueness))
    weights = uniqueness / mean_u if mean_u > 0.0 else np.ones(n, dtype=np.float64)
    w_sum = float(np.sum(weights))
    n_eff = float((w_sum * w_sum) / np.sum(weights * weights)) if n > 0 else 0.0
    return weights, n_eff


def _simulate_fixed_exit_label(
    *,
    opt_ts_ns: np.ndarray,
    opt_bid: np.ndarray,
    opt_ask: np.ndarray,
    decision_ns: int,
    cutoff_ns: int,
    cfg: DatasetBuilderConfig,
    is_expiry_day: bool = False,
    option_type: str = "CE",
    strike_price: float = 0.0,
    spot_at_cutoff: float | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Simulate ask entry, fixed +30%/-12%/30m barrier scan on bid, latency-shifted bid exit.

    Implements Duarte et al. (2023/2026) anti-look-ahead protection: under default
    ``missing_exit_policy="fallback_worst_case"``, valid entries are never silently dropped
    because a *future* exit quote is missing or zero; instead, an explicit fallback is used
    and tagged via ``exit_quote_source``.
    """
    entry_target_ns = decision_ns + cfg.entry_latency_ms * 1_000_000
    max_entry_ns = entry_target_ns + int(cfg.max_entry_wait_sec * 1_000_000_000)

    e_pos = int(np.searchsorted(opt_ts_ns, entry_target_ns, side="left"))
    if e_pos >= opt_ts_ns.size or opt_ts_ns[e_pos] > max_entry_ns:
        return None, "missing_entry_quote"
    entry_ns = int(opt_ts_ns[e_pos])
    if entry_ns >= cutoff_ns:
        return None, "entry_at_or_after_cutoff"
    entry_ask = float(opt_ask[e_pos])
    if not isfinite(entry_ask) or entry_ask <= 0.0:
        return None, "invalid_entry_ask"

    timeout_ns = min(cutoff_ns, entry_ns + cfg.max_hold_minutes * 60 * 1_000_000_000)
    end_pos = int(np.searchsorted(opt_ts_ns, timeout_ns, side="right"))

    def _fallback_exit(fallback_ns: int, exit_reason: str, label: int) -> dict[str, Any]:
        if is_expiry_day and spot_at_cutoff is not None and isfinite(spot_at_cutoff):
            intrinsic = (
                max(0.0, spot_at_cutoff - strike_price)
                if option_type.upper() == "CE"
                else max(0.0, strike_price - spot_at_cutoff)
            )
            return {
                "entry_ns": entry_ns,
                "exit_ns": fallback_ns,
                "trigger_ns": fallback_ns,
                "entry_ask": entry_ask,
                "exit_bid": intrinsic,
                "exit_reason": exit_reason,
                "exit_quote_source": "EXPIRY_INTRINSIC_FALLBACK",
                "label": label,
                "hold_sec": round((fallback_ns - entry_ns) / 1_000_000_000.0, 3),
            }
        # Strictly worst-case liquidation when no valid positive exit bid exists.
        return {
            "entry_ns": entry_ns,
            "exit_ns": fallback_ns,
            "trigger_ns": fallback_ns,
            "entry_ask": entry_ask,
            "exit_bid": 0.0,
            "exit_reason": exit_reason,
            "exit_quote_source": "WORST_CASE_ZERO",
            "label": LABEL_STOP,
            "hold_sec": round((fallback_ns - entry_ns) / 1_000_000_000.0, 3),
        }

    if end_pos <= e_pos + 1:
        if cfg.missing_exit_policy == "drop":
            return None, "missing_exit_quote_no_future_ticks"
        return _fallback_exit(timeout_ns, "TIMEOUT_MISSING_QUOTE", LABEL_TIMEOUT), None

    scan_ts = opt_ts_ns[e_pos + 1 : end_pos]
    scan_bid = opt_bid[e_pos + 1 : end_pos]
    rets = (scan_bid - entry_ask) / entry_ask

    hit_idx = np.flatnonzero((rets >= cfg.target_pct) | (rets <= -cfg.stop_pct))
    if hit_idx.size > 0:
        first_hit = int(hit_idx[0])
        trigger_ns = int(scan_ts[first_hit])
        if float(rets[first_hit]) >= cfg.target_pct:
            exit_reason = "TARGET"
            label = LABEL_TARGET
        else:
            exit_reason = "STOP"
            label = LABEL_STOP
    else:
        trigger_ns = int(scan_ts[-1])
        exit_reason = "TIMEOUT"
        label = LABEL_TIMEOUT

    exit_target_ns = min(cutoff_ns, trigger_ns + cfg.exit_latency_ms * 1_000_000)
    x_pos = int(np.searchsorted(opt_ts_ns, exit_target_ns, side="left"))
    exit_quote_source = "LIVE_BID"
    if x_pos >= opt_ts_ns.size or opt_ts_ns[x_pos] > cutoff_ns:
        # No quote arrived after trigger + latency before session cutoff; use last valid <= cutoff.
        x_pos = end_pos - 1
        exit_quote_source = "LAST_VALID_BID_BEFORE_CUTOFF"
    exit_ns = int(opt_ts_ns[x_pos])
    exit_bid = float(opt_bid[x_pos])
    if not isfinite(exit_bid) or exit_bid <= 0.0:
        if cfg.missing_exit_policy == "drop":
            return None, "missing_exit_quote_zero_bid"
        return _fallback_exit(exit_ns, f"{exit_reason}_ZERO_BID", label), None

    return {
        "entry_ns": entry_ns,
        "exit_ns": exit_ns,
        "trigger_ns": trigger_ns,
        "entry_ask": entry_ask,
        "exit_bid": exit_bid,
        "exit_reason": exit_reason,
        "exit_quote_source": exit_quote_source,
        "label": label,
        "hold_sec": round((exit_ns - entry_ns) / 1_000_000_000.0, 3),
    }, None


def build_dataset_for_day(
    ticks_path: Path,
    *,
    cfg: DatasetBuilderConfig,
    schedules: list[IntradayOptionCostSchedule],
    holidays: dict[date, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build causal ``intraday_v2`` CE/PE decision rows for a single cleaned ``ticks_v2`` file."""
    if cfg.require_quality_pass:
        qa_path = ticks_path.parent / "quality_report.json"
        if not qa_path.exists():
            return [], {"ticks_path": str(ticks_path), "rows": 0, "skipped_reason": "missing_qa"}
        qa = json.loads(qa_path.read_text(encoding="utf-8"))
        if str(qa.get("status")) != "PASS":
            return [], {
                "ticks_path": str(ticks_path),
                "rows": 0,
                "skipped_reason": f"qa_{qa.get('status')}",
            }

    validate_kotak_v2_schema(ticks_path)
    cols_needed = [
        "received_at_ist",
        "trade_date",
        "instrument_kind",
        "trading_symbol",
        "expiry_date",
        "strike_price",
        "option_type",
        "lot_size",
        "is_stale",
        "ltp",
        "bid",
        "ask",
        "book_pressure",
        "volume",
        "open_interest",
        "iv",
        "delta",
        "gamma",
        "vega",
        "theta_per_day",
        "time_to_expiry_years",
        "intrinsic_value",
        "greeks_status",
        "spot_at_tick",
        "forward_price",
        "moneyness_pts",
        "spread_pts",
        "full_spread_bps",
        "india_vix_at_tick",
        "basis_pts",
        "bid_p1",
        "bid_q1",
        "ask_p1",
        "ask_q1",
        "bid_p2",
        "bid_q2",
        "ask_p2",
        "ask_q2",
        "bid_p3",
        "bid_q3",
        "ask_p3",
        "ask_q3",
    ]
    lf = pl.scan_parquet(str(ticks_path))
    avail = set(lf.collect_schema().names())
    select_cols = [c for c in cols_needed if c in avail]
    df = lf.select(select_cols).collect(engine="streaming").sort("received_at_ist")
    if df.is_empty():
        return [], {"trade_date": None, "rows": 0, "skipped_reason": "empty_ticks"}

    td = df["trade_date"][0]
    assert isinstance(td, date)
    sess = resolve_market_session_status(
        datetime.combine(td, time(10, 0)),
        holidays_csv=cfg.holidays_csv_path,
    )
    if sess.is_holiday or sess.is_weekend:
        return [], {"trade_date": td.isoformat(), "rows": 0, "skipped_reason": sess.label}

    open_t = parse_hhmm(sess.open_ist) or time(9, 15)
    close_t = parse_hhmm(sess.close_ist) or time(15, 45)
    exit_cut_t = min(parse_hhmm(cfg.session_exit_cutoff_ist) or time(15, 10), close_t)
    sess_open_dt = datetime.combine(td, open_t)
    sess_close_dt = datetime.combine(td, close_t)
    sess_exit_cutoff_dt = datetime.combine(td, exit_cut_t)
    cutoff_ns = int(np.datetime64(sess_exit_cutoff_dt, "ns").astype("int64"))

    df = df.filter(
        (pl.col("received_at_ist") >= sess_open_dt)
        & (pl.col("received_at_ist") <= sess_close_dt)
    )
    schedule = resolve_intraday_cost_schedule(schedules, td)

    cm_spot_close_dt = datetime.combine(td, time(15, 30, 0))
    spot_df = df.filter(
        (pl.col("instrument_kind") == "SPOT")
        & (pl.col("ltp") > 0.0)
        & (~pl.col("is_stale"))
        & (pl.col("received_at_ist") < cm_spot_close_dt)
    ).sort("received_at_ist")
    if not spot_df.is_empty():
        spot_df, _ = quarantine_causal_spot_spikes(spot_df)
    fut_df = df.filter(
        (pl.col("instrument_kind") == "FUTURE") & (pl.col("ltp") > 0.0) & (~pl.col("is_stale"))
    ).sort("received_at_ist")
    vix_df = df.filter(
        (pl.col("instrument_kind") == "VIX") & (pl.col("ltp") > 0.0) & (~pl.col("is_stale"))
    ).sort("received_at_ist")
    if spot_df.is_empty():
        return [], {"trade_date": td.isoformat(), "rows": 0, "skipped_reason": "no_spot_ticks"}

    spot_ts_ns = _to_ns_array(spot_df["received_at_ist"])
    spot_ltp = spot_df["ltp"].to_numpy().astype(np.float64)
    vix_ts_ns = (
        _to_ns_array(vix_df["received_at_ist"])
        if not vix_df.is_empty()
        else np.empty(0, dtype="int64")
    )
    vix_ltp = (
        vix_df["ltp"].to_numpy().astype(np.float64)
        if not vix_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )
    fut_ts_ns = (
        _to_ns_array(fut_df["received_at_ist"])
        if not fut_df.is_empty()
        else np.empty(0, dtype="int64")
    )
    fut_ltp = (
        fut_df["ltp"].to_numpy().astype(np.float64)
        if not fut_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )
    fut_vol = (
        fut_df["volume"].fill_null(0).to_numpy().astype(np.float64)
        if not fut_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )

    # Use nearest expiry present in the option ticks.
    opts_all = df.filter(
        (pl.col("instrument_kind") == "OPTION")
        & (~pl.col("is_stale"))
        & (pl.col("bid") > 0.0)
        & (pl.col("ask") >= pl.col("bid"))
        & pl.col("expiry_date").is_not_null()
        & pl.col("strike_price").is_not_null()
        & pl.col("option_type").is_in(["CE", "PE"])
    ).sort("received_at_ist")
    if opts_all.is_empty():
        return [], {"trade_date": td.isoformat(), "rows": 0, "skipped_reason": "no_valid_options"}

    nearest_exp = opts_all["expiry_date"].min()
    assert isinstance(nearest_exp, date)
    opts_exp = opts_all.filter(pl.col("expiry_date") == nearest_exp)

    # Cache per-symbol sorted arrays and Polars frame for fast, strictly causal lookups.
    sym_cache: dict[str, dict[str, Any]] = {}
    for (sym,), grp in opts_exp.group_by(["trading_symbol"], maintain_order=False):
        s_name = str(sym)
        g_sorted = grp.sort("received_at_ist")
        sym_cache[s_name] = {
            "df": g_sorted,
            "ts_ns": _to_ns_array(g_sorted["received_at_ist"]),
            "bid": g_sorted["bid"].to_numpy().astype(np.float64),
            "ask": g_sorted["ask"].to_numpy().astype(np.float64),
            "strike": float(g_sorted["strike_price"][0]),
            "option_type": str(g_sorted["option_type"][0]),
            "lot_size": int(g_sorted["lot_size"][0]),
        }

    # Build decision grid strictly inside [first_spot_time, exit_cutoff - 1 min].
    first_spot_dt = spot_df["received_at_ist"][0]
    assert isinstance(first_spot_dt, datetime)
    step = timedelta(seconds=max(1, cfg.decision_interval_sec))
    grid_start = sess_open_dt
    while grid_start < first_spot_dt:
        grid_start += step

    rows: list[dict[str, Any]] = []
    skipped_no_quote = 0
    skipped_no_label = 0
    dropped_missing_exit = 0
    cur_dt = grid_start
    cutoff_spot_pos = int(np.searchsorted(spot_ts_ns, cutoff_ns, side="right")) - 1
    spot_at_cutoff = float(spot_ltp[cutoff_spot_pos]) if cutoff_spot_pos >= 0 else None
    is_expiry_day = td == nearest_exp
    while cur_dt < sess_exit_cutoff_dt:
        dec_ns = int(np.datetime64(cur_dt, "ns").astype("int64"))
        s_pos = int(np.searchsorted(spot_ts_ns, dec_ns, side="right")) - 1
        if s_pos < 0:
            cur_dt += step
            continue
        curr_spot = float(spot_ltp[s_pos])
        atm_strike = round(curr_spot / 50.0) * 50.0

        selected_syms = [
            sym
            for sym, info in sym_cache.items()
            if abs(info["strike"] - atm_strike) <= cfg.strike_band_pts + 1e-6
        ]
        selected_syms.sort(key=lambda s: (sym_cache[s]["strike"], sym_cache[s]["option_type"]))

        for sym in selected_syms:
            info = sym_cache[sym]
            opt_ts = info["ts_ns"]
            last_pos = int(np.searchsorted(opt_ts, dec_ns, side="right")) - 1
            if last_pos < 0:
                skipped_no_quote += 1
                continue
            opt_latest = info["df"].slice(last_pos, 1).to_dicts()[0]
            opt_win = info["df"].slice(0, last_pos + 1)

            label_res, skip_reason = _simulate_fixed_exit_label(
                opt_ts_ns=opt_ts,
                opt_bid=info["bid"],
                opt_ask=info["ask"],
                decision_ns=dec_ns,
                cutoff_ns=cutoff_ns,
                cfg=cfg,
                is_expiry_day=is_expiry_day,
                option_type=info["option_type"],
                strike_price=info["strike"],
                spot_at_cutoff=spot_at_cutoff,
            )
            if label_res is None:
                skipped_no_label += 1
                if skip_reason and skip_reason.startswith("missing_exit_quote"):
                    dropped_missing_exit += 1
                continue

            feats = compute_intraday_v2_features_at(
                decision_time_ist=cur_dt,
                trade_date=td,
                expiry_date=nearest_exp,
                spot_ts_ns=spot_ts_ns,
                spot_ltp=spot_ltp,
                fut_ts_ns=fut_ts_ns,
                fut_ltp=fut_ltp,
                fut_vol=fut_vol,
                opt_window_df=opt_win,
                opt_latest_row=opt_latest,
                holidays=holidays,
                vix_ts_ns=vix_ts_ns,
                vix_ltp=vix_ltp,
                ofi_window_minutes=cfg.ofi_window_minutes,
                ofi_levels=cfg.ofi_levels,
                min_open_delay_minutes=cfg.min_open_delay_minutes,
            )
            lot = info["lot_size"]
            entry_ask = float(label_res["entry_ask"])
            exit_bid = float(label_res["exit_bid"])
            gross_pnl = (exit_bid - entry_ask) * float(lot)
            costs = compute_round_trip_option_costs(
                entry_ask=entry_ask,
                exit_bid=exit_bid,
                lot_size=lot,
                schedule=schedule,
            )
            buy_val = costs["buy_turnover_inr"]
            net_base = gross_pnl - costs["costs_base_inr"]
            net_stress = gross_pnl - costs["costs_stress_inr"]

            entry_dt = datetime.fromtimestamp(label_res["entry_ns"] / 1e9, tz=UTC).replace(
                tzinfo=None
            )
            exit_dt = datetime.fromtimestamp(label_res["exit_ns"] / 1e9, tz=UTC).replace(
                tzinfo=None
            )

            rows.append(
                {
                    "trade_date": td,
                    "decision_time_ist": cur_dt,
                    "trading_symbol": sym,
                    "expiry_date": nearest_exp,
                    "strike_price": info["strike"],
                    "option_type": info["option_type"],
                    "lot_size": lot,
                    **feats,
                    # Logged diagnostics ONLY (NOT used in baseline 8-feature model):
                    # add to models only after post-cost OOS ablation/DSR improvement.
                    "decision_bid": opt_latest.get("bid"),
                    "decision_ask": opt_latest.get("ask"),
                    "decision_spread_pts": opt_latest.get("spread_pts"),
                    "decision_spread_bps": opt_latest.get("full_spread_bps"),
                    "spot_at_tick": opt_latest.get("spot_at_tick"),
                    "forward_price": opt_latest.get("forward_price"),
                    "moneyness_pts": opt_latest.get("moneyness_pts"),
                    "iv": opt_latest.get("iv"),
                    "delta": opt_latest.get("delta"),
                    "gamma": opt_latest.get("gamma"),
                    "vega": opt_latest.get("vega"),
                    "theta_per_day": opt_latest.get("theta_per_day"),
                    "time_to_expiry_years": opt_latest.get("time_to_expiry_years"),
                    "intrinsic_value": opt_latest.get("intrinsic_value"),
                    "greeks_status": opt_latest.get("greeks_status"),
                    "entry_time_ist": entry_dt,
                    "exit_time_ist": exit_dt,
                    "entry_ns": label_res["entry_ns"],
                    "exit_ns": label_res["exit_ns"],
                    "entry_latency_ms": cfg.entry_latency_ms,
                    "exit_latency_ms": cfg.exit_latency_ms,
                    "entry_ask": entry_ask,
                    "exit_bid": exit_bid,
                    "hold_sec": label_res["hold_sec"],
                    "exit_reason": label_res["exit_reason"],
                    "exit_quote_source": label_res["exit_quote_source"],
                    "label": label_res["label"],
                    "gross_pnl_inr": gross_pnl,
                    "cost_schedule_version": schedule.version,
                    "is_placeholder_schedule": schedule.is_placeholder,
                    **costs,
                    "costs_inr": costs["costs_base_inr"],
                    "net_pnl_inr": net_base,
                    "net_pnl_base_inr": net_base,
                    "net_return_base_pct": net_base / buy_val if buy_val > 0.0 else 0.0,
                    "net_pnl_stress_inr": net_stress,
                    "net_return_stress_pct": net_stress / buy_val if buy_val > 0.0 else 0.0,
                }
            )
        cur_dt += step

    day_info = {
        "trade_date": td.isoformat(),
        "nearest_expiry": nearest_exp.isoformat(),
        "rows": len(rows),
        "skipped_no_quote": skipped_no_quote,
        "skipped_no_label": skipped_no_label,
        "dropped_missing_exit_rows": dropped_missing_exit,
        "cost_schedule_version": schedule.version,
    }
    return rows, day_info


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_intraday_v2_dataset(
    *,
    ticks_paths: list[Path],
    output_dir: Path,
    cfg: DatasetBuilderConfig | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build combined ``intraday_v2`` dataset Parquet + manifest across tick files."""
    eff_cfg = cfg if cfg is not None else DatasetBuilderConfig()
    schedules = load_intraday_cost_schedules(eff_cfg.costs_yaml_path)
    holidays = load_holidays(eff_cfg.holidays_csv_path)

    all_rows: list[dict[str, Any]] = []
    per_day: list[dict[str, Any]] = []
    input_meta: list[dict[str, Any]] = []
    for p in sorted(ticks_paths):
        day_rows, info = build_dataset_for_day(
            p, cfg=eff_cfg, schedules=schedules, holidays=holidays
        )
        all_rows.extend(day_rows)
        per_day.append(info)
        input_meta.append(
            {"path": str(p), "size_bytes": p.stat().st_size, "sha256": _sha256_file(p)}
        )

    if not all_rows:
        raise ValueError("No valid decision rows generated from provided ticks_v2 files.")

    entry_ns = np.array([int(r["entry_ns"]) for r in all_rows], dtype="int64")
    exit_ns = np.array([int(r["exit_ns"]) for r in all_rows], dtype="int64")
    keys = [(r["trade_date"], str(r["trading_symbol"])) for r in all_rows]
    weights, n_eff = compute_overlap_weights(entry_ns, exit_ns, keys)
    for idx, r in enumerate(all_rows):
        r["sample_weight"] = float(weights[idx])

    schema_overrides: dict[str, pl.DataType] = {
        "opening_momentum_30m": pl.Float64(),
        "opening_momentum_30m_reason": pl.String(),
        "spot_return_15m": pl.Float64(),
        "spot_return_15m_reason": pl.String(),
        "spot_return_30m": pl.Float64(),
        "spot_return_30m_reason": pl.String(),
        "vwap_distance_atr": pl.Float64(),
        "vwap_distance_atr_reason": pl.String(),
        "order_flow_imbalance": pl.Float64(),
        "order_flow_imbalance_reason": pl.String(),
        "book_pressure": pl.Float64(),
        "book_pressure_reason": pl.String(),
        "iv_change_5m": pl.Float64(),
        "iv_change_5m_reason": pl.String(),
        "india_vix_level": pl.Float64(),
        "india_vix_level_reason": pl.String(),
        "basis_pts": pl.Float64(),
        "basis_pts_reason": pl.String(),
        "oi_change_5m": pl.Float64(),
        "oi_change_5m_reason": pl.String(),
        "spread_bps": pl.Float64(),
        "spread_bps_reason": pl.String(),
        "decision_bid": pl.Float64(),
        "decision_ask": pl.Float64(),
        "decision_spread_pts": pl.Float64(),
        "decision_spread_bps": pl.Float64(),
        "spot_at_tick": pl.Float64(),
        "forward_price": pl.Float64(),
        "moneyness_pts": pl.Float64(),
        "iv": pl.Float64(),
        "delta": pl.Float64(),
        "gamma": pl.Float64(),
        "vega": pl.Float64(),
        "theta_per_day": pl.Float64(),
        "time_to_expiry_years": pl.Float64(),
        "intrinsic_value": pl.Float64(),
        "exit_quote_source": pl.String(),
        "greeks_status": pl.String(),
    }
    df = pl.DataFrame(
        all_rows, infer_schema_length=None, schema_overrides=schema_overrides
    ).sort(["trade_date", "decision_time_ist", "option_type", "trading_symbol"])
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "dataset.parquet"
    tmp_pq = dataset_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(dataset_path)

    logged_greeks_iv_cols = [
        "iv",
        "delta",
        "gamma",
        "vega",
        "theta_per_day",
        "time_to_expiry_years",
        "intrinsic_value",
        "greeks_status",
        "decision_bid",
        "decision_ask",
        "decision_spread_pts",
        "decision_spread_bps",
        "spot_at_tick",
        "forward_price",
        "moneyness_pts",
    ]
    null_rates = {
        feat: round(float(df[feat].null_count()) / float(df.height), 4)
        for feat in (*BASELINE_FEATURE_NAMES, *CANDIDATE_FEATURE_NAMES)
    }
    greeks_iv_null_rates = {
        col: round(float(df[col].null_count()) / float(df.height), 4)
        for col in logged_greeks_iv_cols
        if col in df.columns
    }
    by_opt_type: dict[str, dict[str, Any]] = {}
    for ot in ("CE", "PE"):
        sub = df.filter(pl.col("option_type") == ot)
        if sub.is_empty():
            continue
        counts = {
            r["exit_reason"]: int(r["len"])
            for r in sub.group_by("exit_reason").len().to_dicts()
        }
        by_opt_type[ot] = {
            "rows": int(sub.height),
            "class_counts": counts,
            "mean_gross_pnl_inr": round(float(np.mean(sub["gross_pnl_inr"].to_numpy())), 2),
            "mean_net_pnl_base_inr": round(float(np.mean(sub["net_pnl_base_inr"].to_numpy())), 2),
            "mean_net_pnl_stress_inr": round(
                float(np.mean(sub["net_pnl_stress_inr"].to_numpy())), 2
            ),
            "mean_costs_base_inr": round(float(np.mean(sub["costs_base_inr"].to_numpy())), 2),
            "mean_costs_stress_inr": round(float(np.mean(sub["costs_stress_inr"].to_numpy())), 2),
        }

    exit_quote_source_counts = {
        str(r["exit_quote_source"]): int(r["len"])
        for r in df.group_by("exit_quote_source").len().sort("exit_quote_source").to_dicts()
    }
    fallback_exit_rows = sum(
        cnt for src, cnt in exit_quote_source_counts.items() if src != "LIVE_BID"
    )
    dropped_missing_exit_total = sum(int(d.get("dropped_missing_exit_rows", 0)) for d in per_day)

    manifest = {
        "feature_version": FEATURE_VERSION,
        "missing_exit_policy": eff_cfg.missing_exit_policy,
        "exit_quote_source_counts": exit_quote_source_counts,
        "fallback_exit_rows": int(fallback_exit_rows),
        "dropped_missing_exit_rows": int(dropped_missing_exit_total),
        "features": list(BASELINE_FEATURE_NAMES),
        "candidate_features": list(CANDIDATE_FEATURE_NAMES),
        "logged_greeks_iv_columns": logged_greeks_iv_cols,
        "logged_greeks_iv_null_rates": greeks_iv_null_rates,
        "greeks_iv_policy": (
            "Logged as diagnostic columns only; NOT used by baseline model. "
            "Add only if post-cost OOS ablation/DSR improves."
        ),
        "rows": int(df.height),
        "unique_dates": int(df["trade_date"].n_unique()),
        "effective_sample_size": round(n_eff, 2),
        "cost_schedule_versions": sorted(df["cost_schedule_version"].unique().to_list()),
        "brokerage_scenarios": {"base_inr_per_order": 0.0, "stress_inr_per_order": 20.0},
        "label_rules": {
            "target_pct": eff_cfg.target_pct,
            "stop_pct": eff_cfg.stop_pct,
            "max_hold_minutes": eff_cfg.max_hold_minutes,
            "session_exit_cutoff_ist": eff_cfg.session_exit_cutoff_ist,
            "entry_latency_ms": eff_cfg.entry_latency_ms,
            "exit_latency_ms": eff_cfg.exit_latency_ms,
            "decision_interval_sec": eff_cfg.decision_interval_sec,
            "strike_band_pts": eff_cfg.strike_band_pts,
        },
        "null_rates": null_rates,
        "by_option_type": by_opt_type,
        "per_day": per_day,
        "input_files": input_meta,
        "dataset_path": str(dataset_path),
    }
    manifest_path = output_dir / "dataset_manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)
    return dataset_path, manifest


def main(argv: list[str] | None = None) -> int:
    data_root = Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    parser = argparse.ArgumentParser(
        description="Stage 2: Build intraday_v2 dataset from ticks_v2."
    )
    parser.add_argument(
        "--ticks-dir",
        type=Path,
        default=data_root / "bronze" / "kotak_ticks" / "schema=v2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root / "silver" / "datasets" / "intraday_v2",
    )
    parser.add_argument("--decision-interval-sec", type=int, default=60)
    parser.add_argument("--target-pct", type=float, default=0.30)
    parser.add_argument("--stop-pct", type=float, default=0.12)
    parser.add_argument("--max-hold-minutes", type=int, default=30)
    parser.add_argument("--entry-latency-ms", type=int, default=250)
    parser.add_argument("--exit-latency-ms", type=int, default=250)
    parser.add_argument("--strike-band-pts", type=float, default=0.0)
    parser.add_argument(
        "--require-quality-pass",
        action="store_true",
        help="Skip days whose sibling quality_report.json status is not PASS.",
    )
    args = parser.parse_args(argv)

    paths = sorted(args.ticks_dir.rglob("ticks_v2.parquet"))
    if not paths:
        print(f"No ticks_v2.parquet files found under {args.ticks_dir}")
        return 1

    cfg = DatasetBuilderConfig(
        decision_interval_sec=args.decision_interval_sec,
        target_pct=args.target_pct,
        stop_pct=args.stop_pct,
        max_hold_minutes=args.max_hold_minutes,
        entry_latency_ms=args.entry_latency_ms,
        exit_latency_ms=args.exit_latency_ms,
        strike_band_pts=args.strike_band_pts,
        require_quality_pass=args.require_quality_pass,
    )
    ds_path, manifest = build_intraday_v2_dataset(
        ticks_paths=paths, output_dir=args.output_dir, cfg=cfg
    )
    print(f"=== DATASET BUILT: {ds_path} ===")
    print(
        f"rows={manifest['rows']} | days={manifest['unique_dates']} | "
        f"N_eff={manifest['effective_sample_size']} | "
        f"costs={manifest['cost_schedule_versions']}"
    )
    print("null_rates:", manifest["null_rates"])
    print("by_option_type:", json.dumps(manifest["by_option_type"], indent=2))
    return 0
