"""Standalone daily data quality report generator for ec2_collector v2 captures.

Memory-safe streaming implementation: uses Polars lazy column-pruned aggregations so it
runs comfortably on a 1 GB RAM EC2 micro instance even on full-day 68-column Parquet files.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl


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
) -> dict[str, Any]:
    """Build and write quality_report.json inside ``day_dir`` with minimal RAM usage."""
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

    lf = pl.scan_parquet(source)
    schema = lf.collect_schema()
    cols = set(schema.names())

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

    gaps = _load_gaps(day_dir / "gaps.jsonl")
    total_gap_sec = round(sum(float(g.get("duration_ms", 0.0)) for g in gaps) / 1000.0, 3)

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

    report = {
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "schema_version": schema_version,
        "total_rows": total_rows,
        "unique_symbols": len(observed_symbols),
        "rows_by_kind": by_kind,
        "first_received_ist": str(basic.get("first_ts")),
        "last_received_ist": str(basic.get("last_ts")),
        "gap_count": len(gaps),
        "total_gap_seconds": total_gap_sec,
        "missing_expected_symbols": missing_symbols,
        "crossed_quotes": crossed,
        "zero_bid_quotes": zero_bid,
        "zero_ask_quotes": zero_ask,
        "stale_count": stale_count,
        "stale_rate": round(stale_rate, 6),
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
    args = parser.parse_args()
    rep = generate_quality_report(Path(args.day_dir))
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
