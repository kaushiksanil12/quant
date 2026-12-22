"""Final acceptance script comparing 5 dashboard API metrics against Markdown reports.

Checks:
1. Net PnL (INR)
2. Trade count
3. Max Drawdown (%)
4. Residual share of gross PnL (%)
5. Skipped days count (API equity series vs raw equity_curve.parquet)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard_api.app import create_app  # noqa: E402
from dashboard_api.config import DEFAULT_RUNS_CONFIG_PATH, load_dashboard_config  # noqa: E402


def _parse_money(raw: str) -> float:
    return float(raw.replace(",", "").replace("₹", "").replace("INR", "").strip())


def _parse_summary_report(md: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m_net = re.search(r"\|\s*Total PnL \(INR\)\s*\|\s*[^|]+\|\s*([-\d,.]+)\s*\|", md)
    if m_net:
        out["net_pnl_inr"] = _parse_money(m_net.group(1))
    m_gross = re.search(r"\|\s*Total PnL \(INR\)\s*\|\s*([-\d,.]+)\s*\|", md)
    if m_gross:
        out["gross_pnl_inr"] = _parse_money(m_gross.group(1))
    m_trades = re.search(r"\|\s*Closed Trades\s*\|\s*[^|]+\|\s*(\d+)\s*\|", md)
    if m_trades:
        out["num_trades"] = float(m_trades.group(1))
    m_dd = re.search(r"\|\s*Max Drawdown \(%\)\s*\|\s*[^|]+\|\s*([-\d.]+)%\s*\|", md)
    if m_dd:
        out["max_drawdown_pct"] = float(m_dd.group(1))
    m_res = re.search(
        r"Higher-Order / Model Residual PnL\*\*:\s*`([-\d,.]+)`",
        md,
    )
    if m_res:
        out["residual_pnl_inr"] = _parse_money(m_res.group(1))
    return out


def _parse_full_audit_residual_pct(md: str) -> float | None:
    m = re.search(r"Higher-order Taylor residual.*?\(`([+\-]?\d+(?:\.\d+)?)%`", md)
    return abs(float(m.group(1))) if m else None


def _count_skipped_days_from_parquet(equity_path: Path) -> int:
    import polars as pl

    df = pl.read_parquet(equity_path)
    if "entry_skip_reason" not in df.columns:
        return 0
    return int(df.filter(pl.col("entry_skip_reason").is_not_null()).height)


def _row(
    label: str,
    api_val: float | None,
    ref_val: float | None,
    tol: float,
    unit: str,
) -> tuple[str, str, str, str, bool]:
    if api_val is None or ref_val is None:
        return (label, str(api_val), str(ref_val), "MISSING", False)
    diff = abs(api_val - ref_val)
    passed = diff <= tol
    return (
        label,
        f"{api_val:,.3f} {unit}",
        f"{ref_val:,.3f} {unit}",
        f"diff={diff:,.3f} (tol={tol})",
        passed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dashboard vs Markdown report acceptance check.")
    parser.add_argument("--run-id", default="monthly_baseline", help="Run ID in runs.yaml.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RUNS_CONFIG_PATH,
        help="Path to dashboard runs.yaml.",
    )
    args = parser.parse_args(argv)

    _cfg, resolved = load_dashboard_config(args.config)
    if args.run_id not in resolved:
        print(f"ERROR: run_id {args.run_id!r} not in {args.config}", file=sys.stderr)
        return 2
    rp = resolved[args.run_id]
    if not rp.folder.exists():
        print(f"ERROR: run folder does not exist: {rp.folder}", file=sys.stderr)
        return 2

    summary_md_path = rp.folder / "summary_report.md"
    audit_md_path = rp.folder / "full_audit_report.md"
    if not summary_md_path.exists():
        print(f"ERROR: summary_report.md missing at {summary_md_path}", file=sys.stderr)
        return 2

    rep = _parse_summary_report(summary_md_path.read_text(encoding="utf-8"))
    audit_res_pct = (
        _parse_full_audit_residual_pct(audit_md_path.read_text(encoding="utf-8"))
        if audit_md_path.exists()
        else None
    )

    client = TestClient(create_app(config_path=args.config))
    s_resp = client.get(f"/runs/{args.run_id}/summary")
    a_resp = client.get(f"/runs/{args.run_id}/attribution")
    e_resp = client.get(f"/runs/{args.run_id}/equity?max_points=20000")
    if s_resp.status_code != 200 or a_resp.status_code != 200 or e_resp.status_code != 200:
        print("ERROR: failed to fetch API summary/attribution/equity.", file=sys.stderr)
        return 2

    summary: dict[str, Any] = s_resp.json()
    attr: dict[str, Any] = a_resp.json()
    equity: dict[str, Any] = e_resp.json()

    m_net = summary.get("metrics_net") or {}
    api_net_pnl = float(m_net["total_pnl_inr"]) if m_net.get("total_pnl_inr") is not None else None
    api_trades = float(m_net["num_trades"]) if m_net.get("num_trades") is not None else None
    api_dd = (
        float(m_net["max_drawdown_pct"]) if m_net.get("max_drawdown_pct") is not None else None
    )

    totals = attr.get("totals") or {}
    api_res = float(totals.get("residual_pnl_inr", 0.0))
    api_gross = float((summary.get("metrics_gross") or {}).get("total_pnl_inr") or 0.0)
    api_res_pct = (abs(api_res) / abs(api_gross) * 100.0) if abs(api_gross) > 1e-9 else None

    ref_res_pct = audit_res_pct
    if ref_res_pct is None and "residual_pnl_inr" in rep and rep.get("gross_pnl_inr"):
        ref_res_pct = abs(rep["residual_pnl_inr"]) / abs(rep["gross_pnl_inr"]) * 100.0

    api_skipped = float(
        sum(1 for pt in equity.get("points", []) if pt.get("entry_skip_reason") is not None)
    )
    ref_skipped = float(_count_skipped_days_from_parquet(rp.equity_curve))

    checks = [
        _row("Net PnL", api_net_pnl, rep.get("net_pnl_inr"), 1.0, "INR"),
        _row("Trade Count", api_trades, rep.get("num_trades"), 0.0, "trades"),
        _row("Max Drawdown", api_dd, rep.get("max_drawdown_pct"), 0.05, "%"),
        _row("Residual Share", api_res_pct, ref_res_pct, 0.25, "%"),
        _row("Skipped Days", api_skipped, ref_skipped, 0.0, "days"),
    ]

    print(f"\n=== Acceptance Check: run_id={args.run_id} ({rp.folder}) ===")
    header = (
        f"{'Metric':<18} | {'Dashboard API':<22} | {'Report / Source':<22} | "
        f"{'Status':<6} | Detail"
    )
    print(header)
    print("-" * 105)
    all_ok = True
    for label, api_s, ref_s, detail, ok in checks:
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(f"{label:<18} | {api_s:<22} | {ref_s:<22} | {status:<6} | {detail}")
    print("-" * 105)
    print(f"OVERALL: {'PASS (5/5)' if all_ok else 'FAIL'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
