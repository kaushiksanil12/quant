"""Standalone daily data quality report generator for ec2_collector v2 captures.

Reads ticks_v2.parquet (or parts/part-*.parquet) and gaps.jsonl, computes row counts,
gaps, missing expected contracts, crossed/zero quotes, spread distributions, stale rate,
IV solve rate + failure reasons, and writes quality_report.json with PASS/FAIL status.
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


def _spread_stats(df: pl.DataFrame) -> dict[str, Any]:
    if df.is_empty():
        return {"count": 0}
    valid = df.filter((pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid")))
    if valid.is_empty():
        return {"count": 0}
    pts = valid["spread_pts"]
    bps = (
        valid["full_spread_bps"].drop_nulls()
        if "full_spread_bps" in valid.columns
        else pl.Series([], dtype=pl.Float64)
    )
    return {
        "count": int(valid.height),
        "pts_p50": round(float(pts.median() or 0.0), 4),
        "pts_p75": round(float(pts.quantile(0.75) or 0.0), 4),
        "pts_p95": round(float(pts.quantile(0.95) or 0.0), 4),
        "bps_p50": round(float(bps.median() or 0.0), 2) if bps.len() else None,
        "bps_p95": round(float(bps.quantile(0.95) or 0.0), 2) if bps.len() else None,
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
    """Build and write quality_report.json inside ``day_dir``."""
    ticks_file = day_dir / "ticks_v2.parquet"
    if not ticks_file.exists():
        ticks_file = day_dir / "ticks.parquet"
    parts_dir = day_dir / "parts"

    if ticks_file.exists():
        df = pl.scan_parquet(str(ticks_file)).collect()
    elif parts_dir.exists() and list(parts_dir.glob("part-*.parquet")):
        df = pl.scan_parquet(str(parts_dir / "part-*.parquet")).collect()
    else:
        report: dict[str, Any] = {
            "status": "FAIL",
            "reasons": ["no_tick_data_found"],
            "total_rows": 0,
        }
        (day_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    gaps = _load_gaps(day_dir / "gaps.jsonl")
    total_gap_sec = round(sum(float(g.get("duration_ms", 0.0)) for g in gaps) / 1000.0, 3)

    by_kind = {
        str(r["instrument_kind"]): int(r["len"])
        for r in df.group_by("instrument_kind").len().to_dicts()
    }
    observed_symbols = set(df["trading_symbol"].drop_nulls().unique().to_list())
    expected_set = set(expected_symbols)
    missing_symbols = sorted(expected_set - observed_symbols) if expected_set else []

    non_spot = df.filter(pl.col("instrument_kind").is_in(["OPTION", "FUTURE"]))
    crossed = int(
        non_spot.filter(
            (pl.col("bid") > 0) & (pl.col("ask") > 0) & (pl.col("ask") < pl.col("bid"))
        ).height
    )
    zero_bid = int(non_spot.filter(pl.col("bid") <= 0).height)
    zero_ask = int(non_spot.filter(pl.col("ask") <= 0).height)
    stale_count = (
        int(df.filter(pl.col("is_stale")).height) if "is_stale" in df.columns else 0
    )
    stale_rate = stale_count / df.height if df.height else 1.0

    opts = df.filter(pl.col("instrument_kind") == "OPTION")
    iv_solved = int(opts.filter(pl.col("iv").is_not_null()).height) if opts.height else 0
    iv_solve_rate = iv_solved / opts.height if opts.height else 0.0
    greeks_status_counts: dict[str, int] = {}
    if opts.height and "greeks_status" in opts.columns:
        greeks_status_counts = {
            str(r["greeks_status"]): int(r["len"])
            for r in opts.group_by("greeks_status").len().to_dicts()
        }

    atm_opts = (
        opts.filter(pl.col("moneyness_pts").abs() <= 100.0)
        if ("moneyness_pts" in opts.columns and opts.height)
        else opts.head(0)
    )

    reasons: list[str] = []
    if df.height == 0:
        reasons.append("empty_dataset")
    if crossed > max_crossed_quotes:
        reasons.append(f"crossed_quotes_exceeded:{crossed}>{max_crossed_quotes}")
    if stale_rate > max_stale_rate:
        reasons.append(f"stale_rate_exceeded:{stale_rate:.4f}>{max_stale_rate}")
    if opts.height > 0 and iv_solve_rate < min_iv_solve_rate:
        reasons.append(f"iv_solve_rate_low:{iv_solve_rate:.4f}<{min_iv_solve_rate}")
    if total_gap_sec > max_total_gap_seconds:
        reasons.append(f"gap_seconds_exceeded:{total_gap_sec}>{max_total_gap_seconds}")
    if missing_symbols:
        reasons.append(f"missing_expected_symbols:{len(missing_symbols)}")

    report = {
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "schema_version": (
            str(df["schema_version"][0]) if "schema_version" in df.columns and df.height else "v1"
        ),
        "total_rows": int(df.height),
        "unique_symbols": len(observed_symbols),
        "rows_by_kind": by_kind,
        "first_received_ist": str(df["received_at_ist"].min()),
        "last_received_ist": str(df["received_at_ist"].max()),
        "gap_count": len(gaps),
        "total_gap_seconds": total_gap_sec,
        "missing_expected_symbols": missing_symbols,
        "crossed_quotes": crossed,
        "zero_bid_quotes": zero_bid,
        "zero_ask_quotes": zero_ask,
        "stale_count": stale_count,
        "stale_rate": round(stale_rate, 6),
        "option_rows": int(opts.height),
        "iv_solved_rows": iv_solved,
        "iv_solve_rate": round(iv_solve_rate, 6),
        "greeks_status_counts": greeks_status_counts,
        "spread_distribution": {
            "future": _spread_stats(df.filter(pl.col("instrument_kind") == "FUTURE")),
            "option_all": _spread_stats(opts),
            "option_atm_100": _spread_stats(atm_opts),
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
