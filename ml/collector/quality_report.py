"""Standalone daily data quality report generator for ec2_collector v2 captures.

Memory-safe streaming implementation: uses Polars lazy column-pruned aggregations so it
runs comfortably on a 1 GB RAM EC2 micro instance even on full-day 68-column Parquet files.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Sequence
from datetime import date, datetime, time
from pathlib import Path
from statistics import median
from typing import Any

import polars as pl

CM_CONTINUOUS_CLOSE_IST = time(15, 30, 0)
SPOT_SPIKE_MEDIAN_JUMP_PCT = 0.010
SPOT_SPIKE_FAST_JUMP_PCT = 0.005
SPOT_SPIKE_WINDOW_SEC = 30.0
SPOT_SPIKE_FAST_SEC = 2.0
SPOT_SPIKE_CONFIRM_TICKS = 3


def _parse_hhmm(raw: str) -> time:
    hh, mm = raw.strip().split(":", 1)
    return time(int(hh), int(mm))


def _infer_session_date(day_dir: Path, raw_first_ts: Any) -> date | None:
    name = day_dir.name
    if name.startswith("date="):
        try:
            return date.fromisoformat(name.split("=", 1)[1])
        except ValueError:
            pass
    if isinstance(raw_first_ts, datetime):
        return raw_first_ts.date()
    return None


def _clip_gaps_to_window(
    gaps: Sequence[dict[str, Any]],
    *,
    session_start: datetime | None,
    session_end: datetime | None,
) -> tuple[list[dict[str, Any]], float]:
    clipped: list[dict[str, Any]] = []
    total_sec = 0.0
    for g in gaps:
        raw_s = g.get("gap_start_ist")
        raw_e = g.get("gap_end_ist")
        if session_start is None or session_end is None or not raw_s or not raw_e:
            dur_s = max(0.0, float(g.get("duration_ms", 0.0)) / 1000.0)
            if dur_s > 0.0:
                total_sec += dur_s
                clipped.append(
                    {
                        "gap_start_ist": str(raw_s or ""),
                        "gap_end_ist": str(raw_e or ""),
                        "clipped_duration_seconds": round(dur_s, 3),
                        "reason": str(g.get("reason") or "unknown"),
                    }
                )
            continue
        try:
            gs = datetime.fromisoformat(str(raw_s).replace("Z", "+00:00")).replace(tzinfo=None)
            ge = datetime.fromisoformat(str(raw_e).replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            continue
        cs = max(gs, session_start)
        ce = min(ge, session_end)
        if ce > cs:
            dur_s = (ce - cs).total_seconds()
            total_sec += dur_s
            clipped.append(
                {
                    "gap_start_ist": cs.isoformat(),
                    "gap_end_ist": ce.isoformat(),
                    "clipped_duration_seconds": round(dur_s, 3),
                    "reason": str(g.get("reason") or "unknown"),
                }
            )
    return clipped, round(total_sec, 3)


def _load_gaps(gaps_path: Path) -> list[dict[str, Any]]:
    if not gaps_path.exists():
        return []
    gaps: list[dict[str, Any]] = []
    for line in gaps_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
            if isinstance(item, dict):
                gaps.append(item)
        except json.JSONDecodeError:
            continue
    return gaps


def _detect_spot_price_spikes(lf: pl.LazyFrame, cols: set[str]) -> tuple[int, int]:
    """Count unconfirmed SPOT price spikes strictly inside CM continuous hours (<15:30:00).

    Returns ``(unconfirmed_spike_count, post_1530_spot_rows)``. Uses only stdlib + Polars
    column pruning so the collector package stays zero-internal-imports for EC2.
    """
    needed = ["received_at_ist", "instrument_kind", "ltp"]
    if not set(needed).issubset(cols):
        return 0, 0
    spot_lf = lf.filter(
        (pl.col("instrument_kind") == "SPOT") & (pl.col("ltp") > 0.0)
    )
    if "is_stale" in cols:
        spot_lf = spot_lf.filter(~pl.col("is_stale"))

    post_1530 = int(
        spot_lf.filter(pl.col("received_at_ist").dt.time() >= CM_CONTINUOUS_CLOSE_IST)
        .select(pl.len().alias("n"))
        .collect(engine="streaming")["n"][0]
        or 0
    )
    cm_df = (
        spot_lf.filter(pl.col("received_at_ist").dt.time() < CM_CONTINUOUS_CLOSE_IST)
        .select(["received_at_ist", "ltp"])
        .sort("received_at_ist")
        .collect(engine="streaming")
    )
    if cm_df.height < 2:
        return 0, post_1530

    ts_ns = cm_df["received_at_ist"].cast(pl.Datetime("ns")).to_numpy().astype("int64")
    prices = cm_df["ltp"].to_numpy().astype(float)
    days = cm_df["received_at_ist"].dt.date().to_list()
    win: deque[tuple[float, float]] = deque()
    last_t: float | None = None
    last_p: float | None = None
    pending: list[tuple[float, float]] = []
    cur_day = None
    spikes = 0

    for idx in range(cm_df.height):
        d = days[idx]
        if d != cur_day:
            spikes += len(pending)
            pending.clear()
            win.clear()
            last_t = None
            last_p = None
            cur_day = d

        t_s = float(ts_ns[idx]) / 1_000_000_000.0
        p = float(prices[idx])
        while win and (t_s - win[0][0]) > SPOT_SPIKE_WINDOW_SEC:
            win.popleft()
        if last_t is None or last_p is None or last_p <= 0.0:
            win.append((t_s, p))
            last_t, last_p = t_s, p
            continue

        med_base = float(median(wp for _, wp in win)) if win else last_p
        jump_med = med_base > 0.0 and abs(p - med_base) / med_base > SPOT_SPIKE_MEDIAN_JUMP_PCT
        dt_prev = max(0.0, t_s - last_t)
        jump_fast = (
            dt_prev < SPOT_SPIKE_FAST_SEC
            and abs(p - last_p) / last_p > SPOT_SPIKE_FAST_JUMP_PCT
        )

        if not (jump_med or jump_fast):
            spikes += len(pending)
            pending.clear()
            win.append((t_s, p))
            last_t, last_p = t_s, p
            continue

        if not pending or (
            pending[-1][1] > 0.0
            and abs(p - pending[-1][1]) / pending[-1][1] <= SPOT_SPIKE_FAST_JUMP_PCT
        ):
            pending.append((t_s, p))
        else:
            spikes += len(pending)
            pending = [(t_s, p)]

        if len(pending) >= SPOT_SPIKE_CONFIRM_TICKS:
            win.clear()
            for pt, pp in pending:
                while win and (pt - win[0][0]) > SPOT_SPIKE_WINDOW_SEC:
                    win.popleft()
                win.append((pt, pp))
                last_t, last_p = pt, pp
            pending.clear()

    spikes += len(pending)
    return spikes, post_1530


def _spread_stats_lazy(lf: pl.LazyFrame, cols: set[str]) -> dict[str, Any]:
    if not {"bid", "ask", "spread_pts"}.issubset(cols):
        return {"count": 0}
    has_bps = "full_spread_bps" in cols
    valid = lf.filter((pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid")))
    aggs = [
        pl.len().alias("count"),
        pl.col("spread_pts").median().alias("pts_p50"),
        pl.col("spread_pts").quantile(0.75).alias("pts_p75"),
        pl.col("spread_pts").quantile(0.95).alias("pts_p95"),
    ]
    if has_bps:
        aggs.extend(
            [
                pl.col("full_spread_bps").median().alias("bps_p50"),
                pl.col("full_spread_bps").quantile(0.95).alias("bps_p95"),
            ]
        )
    row = valid.select(aggs).collect(engine="streaming").to_dicts()[0]
    count = int(row["count"] or 0)
    if count == 0:
        return {"count": 0}
    return {
        "count": count,
        "pts_p50": round(float(row["pts_p50"] or 0.0), 4),
        "pts_p75": round(float(row["pts_p75"] or 0.0), 4),
        "pts_p95": round(float(row["pts_p95"] or 0.0), 4),
        "bps_p50": round(float(row["bps_p50"]), 2)
        if has_bps and row.get("bps_p50") is not None
        else None,
        "bps_p95": round(float(row["bps_p95"]), 2)
        if has_bps and row.get("bps_p95") is not None
        else None,
    }


def generate_quality_report(
    day_dir: Path,
    *,
    expected_symbols: Sequence[str] = (),
    max_stale_rate: float = 0.05,
    max_crossed_quotes: int = 0,
    min_iv_solve_rate: float = 0.90,
    max_total_gap_seconds: float = 120.0,
    session_open_ist: str = "09:15",
    session_close_ist: str = "15:45",
) -> dict[str, Any]:
    """Build and write quality_report.json inside ``day_dir`` with minimal RAM usage.

    Judges gaps, stale rate, crossed/zero quotes, IV solve rate, and spreads strictly
    within ``[session_open_ist, session_close_ist]`` IST, clipping gaps at both ends.
    Never modifies raw tick or gap files.
    """
    ticks_file = day_dir / "ticks_v2.parquet"
    if not ticks_file.exists():
        ticks_file = day_dir / "ticks.parquet"
    parts_dir = day_dir / "parts"

    if ticks_file.exists():
        source = str(ticks_file)
    elif parts_dir.exists() and list(parts_dir.glob("part-*.parquet")):
        source = str(parts_dir / "part-*.parquet")
    else:
        report: dict[str, Any] = {
            "status": "FAIL",
            "reasons": ["no_tick_data_found"],
            "total_rows": 0,
        }
        (day_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    raw_lf = pl.scan_parquet(source)
    schema = raw_lf.collect_schema()
    cols = set(schema.names())

    raw_meta = (
        raw_lf.select(
            [
                pl.len().alias("raw_total_rows"),
                pl.col("received_at_ist").min().alias("raw_first_ts"),
            ]
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    raw_total_rows = int(raw_meta["raw_total_rows"] or 0)
    session_date = _infer_session_date(day_dir, raw_meta.get("raw_first_ts"))
    session_start: datetime | None = None
    session_end: datetime | None = None
    if session_date is not None:
        session_start = datetime.combine(session_date, _parse_hhmm(session_open_ist))
        session_end = datetime.combine(session_date, _parse_hhmm(session_close_ist))
        lf = raw_lf.filter(
            (pl.col("received_at_ist") >= session_start)
            & (pl.col("received_at_ist") <= session_end)
        )
    else:
        lf = raw_lf

    # 1. Basic counts & timestamps (column-pruned, low RAM)
    basic_aggs = [
        pl.len().alias("total_rows"),
        pl.col("received_at_ist").min().alias("first_ts"),
        pl.col("received_at_ist").max().alias("last_ts"),
    ]
    if "is_stale" in cols:
        basic_aggs.append(pl.col("is_stale").sum().alias("stale_count"))
    if "schema_version" in cols:
        basic_aggs.append(pl.col("schema_version").first().alias("schema_version"))
    basic = lf.select(basic_aggs).collect(engine="streaming").to_dicts()[0]
    total_rows = int(basic["total_rows"] or 0)
    stale_count = int(basic.get("stale_count") or 0)
    stale_rate = stale_count / total_rows if total_rows else 1.0
    schema_version = str(basic.get("schema_version") or "v1")

    by_kind = {
        str(r["instrument_kind"]): int(r["len"])
        for r in lf.group_by("instrument_kind")
        .len()
        .collect(engine="streaming")
        .to_dicts()
    }
    observed_symbols = set(
        lf.select(pl.col("trading_symbol").drop_nulls().unique())
        .collect(engine="streaming")["trading_symbol"]
        .to_list()
    )
    expected_set = set(expected_symbols)
    missing_symbols = sorted(expected_set - observed_symbols) if expected_set else []

    # 2. Quote sanity on OPTION / FUTURE rows only
    non_spot = lf.filter(pl.col("instrument_kind").is_in(["OPTION", "FUTURE"]))
    q_row = (
        non_spot.select(
            [
                ((pl.col("bid") > 0) & (pl.col("ask") > 0) & (pl.col("ask") < pl.col("bid")))
                .sum()
                .alias("crossed"),
                (pl.col("bid") <= 0).sum().alias("zero_bid"),
                (pl.col("ask") <= 0).sum().alias("zero_ask"),
            ]
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    crossed = int(q_row["crossed"] or 0)
    zero_bid = int(q_row["zero_bid"] or 0)
    zero_ask = int(q_row["zero_ask"] or 0)

    # 3. Option IV & Greeks status
    opts = lf.filter(pl.col("instrument_kind") == "OPTION")
    opt_row = (
        opts.select(
            [
                pl.len().alias("opt_rows"),
                pl.col("iv").is_not_null().sum().alias("iv_solved"),
            ]
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    opt_rows = int(opt_row["opt_rows"] or 0)
    iv_solved = int(opt_row["iv_solved"] or 0)
    iv_solve_rate = iv_solved / opt_rows if opt_rows else 0.0

    greeks_status_counts: dict[str, int] = {}
    if opt_rows > 0 and "greeks_status" in cols:
        greeks_status_counts = {
            str(r["greeks_status"]): int(r["len"])
            for r in opts.group_by("greeks_status")
            .len()
            .collect(engine="streaming")
            .to_dicts()
        }

    # 4. Spread distributions (future, all options, ATM +/- 100 pts)
    spread_future = _spread_stats_lazy(lf.filter(pl.col("instrument_kind") == "FUTURE"), cols)
    spread_opt_all = _spread_stats_lazy(opts, cols)
    spread_opt_atm = (
        _spread_stats_lazy(opts.filter(pl.col("moneyness_pts").abs() <= 100.0), cols)
        if "moneyness_pts" in cols
        else {"count": 0}
    )

    # 4b. Unconfirmed SPOT price spikes inside continuous CM hours (<15:30 IST)
    spot_spike_count, post_1530_spot_rows = _detect_spot_price_spikes(lf, cols)

    raw_gaps = _load_gaps(day_dir / "gaps.jsonl")
    clipped_gaps, total_gap_sec = _clip_gaps_to_window(
        raw_gaps,
        session_start=session_start,
        session_end=session_end,
    )

    reasons: list[str] = []
    if total_rows == 0:
        reasons.append("empty_dataset")
    if crossed > max_crossed_quotes:
        reasons.append(f"crossed_quotes_exceeded:{crossed}>{max_crossed_quotes}")
    if stale_rate > max_stale_rate:
        reasons.append(f"stale_rate_exceeded:{stale_rate:.4f}>{max_stale_rate}")
    if opt_rows > 0 and iv_solve_rate < min_iv_solve_rate:
        reasons.append(f"iv_solve_rate_low:{iv_solve_rate:.4f}<{min_iv_solve_rate}")
    if total_gap_sec > max_total_gap_seconds:
        reasons.append(f"gap_seconds_exceeded:{total_gap_sec}>{max_total_gap_seconds}")
    if missing_symbols:
        reasons.append(f"missing_expected_symbols:{len(missing_symbols)}")
    if spot_spike_count > 0:
        reasons.append(f"PRICE_SPIKE:spot_unconfirmed_jumps={spot_spike_count}")

    report = {
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "schema_version": schema_version,
        "market_window_ist": f"{session_open_ist}-{session_close_ist}",
        "raw_total_rows": raw_total_rows,
        "total_rows": total_rows,
        "unique_symbols": len(observed_symbols),
        "rows_by_kind": by_kind,
        "first_received_ist": str(basic.get("first_ts")),
        "last_received_ist": str(basic.get("last_ts")),
        "raw_gap_count": len(raw_gaps),
        "gap_count": len(clipped_gaps),
        "total_gap_seconds": total_gap_sec,
        "clipped_gaps": clipped_gaps,
        "missing_expected_symbols": missing_symbols,
        "crossed_quotes": crossed,
        "zero_bid_quotes": zero_bid,
        "zero_ask_quotes": zero_ask,
        "stale_count": stale_count,
        "stale_rate": round(stale_rate, 6),
        "spot_spike_count": spot_spike_count,
        "post_1530_spot_rows": post_1530_spot_rows,
        "option_rows": opt_rows,
        "iv_solved_rows": iv_solved,
        "iv_solve_rate": round(iv_solve_rate, 6),
        "greeks_status_counts": greeks_status_counts,
        "spread_distribution": {
            "future": spread_future,
            "option_all": spread_opt_all,
            "option_atm_100": spread_opt_atm,
        },
    }
    out_path = day_dir / "quality_report.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate daily quality report JSON.")
    parser.add_argument("--day-dir", required=True, help="Path to schema=v2/date=YYYY-MM-DD dir")
    parser.add_argument("--open-ist", default="09:15", help="Market open HH:MM IST")
    parser.add_argument("--close-ist", default="15:45", help="Market close HH:MM IST")
    args = parser.parse_args()
    rep = generate_quality_report(
        Path(args.day_dir),
        session_open_ist=args.open_ist,
        session_close_ist=args.close_ist,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
