"""Standalone offline Black-76 IV & Greeks recompute script for legacy 35-col ticks.

Strictly read-only on the input file: writes a new sibling Parquet file
(default: <input_stem>_recomputed_b76.parquet) and never modifies the original.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl
from collect import (
    DEFAULT_PRICING_MODEL_VERSION,
    compute_option_iv_and_greeks,
    contract_expiry_close_ist,
    load_market_hours,
    resolve_market_hours,
)


def recompute_file(
    input_path: Path,
    *,
    output_path: Path | None = None,
    market_hours_path: Path | None = None,
    risk_free_rate: float = 0.065,
    pricing_model_version: str = DEFAULT_PRICING_MODEL_VERSION,
) -> Path:
    if not input_path.exists():
        raise FileNotFoundError(f"Input Parquet not found: {input_path}")
    out = output_path or input_path.with_name(f"{input_path.stem}_recomputed_b76.parquet")
    if out.resolve() == input_path.resolve():
        raise ValueError("Refusing to overwrite input file; choose a distinct output path.")

    mh_file = market_hours_path or (Path(__file__).resolve().parent / "market_hours.yaml")
    schedules = load_market_hours(mh_file)

    df = pl.read_parquet(input_path).sort(["received_at_ist", "sequence_no"])
    latest_fut: float | None = None
    latest_spot = 0.0

    fwd_col: list[float | None] = []
    basis_col: list[float | None] = []
    tte_col: list[float | None] = []
    intr_col: list[float | None] = []
    iv_col: list[float | None] = []
    delta_col: list[float | None] = []
    gamma_col: list[float | None] = []
    vega_col: list[float | None] = []
    theta_col: list[float | None] = []
    status_col: list[str] = []

    for row in df.iter_rows(named=True):
        kind = str(row.get("instrument_kind") or "")
        ltp = float(row.get("ltp") or 0.0)
        bid = float(row.get("bid") or 0.0)
        ask = float(row.get("ask") or 0.0)
        mid = 0.5 * (bid + ask) if (bid > 0.0 and ask >= bid) else ltp
        if kind == "SPOT" and ltp > 0.0:
            latest_spot = ltp
        elif kind == "FUTURE" and mid > 0.0:
            latest_fut = mid

        spot = float(row.get("spot_at_tick") or 0.0) or latest_spot
        fwd = latest_fut
        basis = round(fwd - spot, 4) if (fwd is not None and spot > 0.0) else None
        fwd_col.append(fwd)
        basis_col.append(basis)

        if kind != "OPTION":
            tte_col.append(None)
            intr_col.append(None)
            iv_col.append(None)
            delta_col.append(None)
            gamma_col.append(None)
            vega_col.append(None)
            theta_col.append(None)
            status_col.append("not_option")
            continue

        trade_date = row["trade_date"]
        expiry = row["expiry_date"]
        now_ist = row["received_at_ist"]
        strike = float(row["strike_price"] or 0.0)
        opt_type = str(row["option_type"] or "")
        sched = resolve_market_hours(schedules, trade_date)
        exp_close = contract_expiry_close_ist(expiry, trade_date, sched)
        iv, delta, gamma, vega, theta_day, t_yr, intr, status = compute_option_iv_and_greeks(
            market_price=mid,
            spot=spot,
            strike=strike,
            expiry_close_ist=exp_close,
            now_ist=now_ist,
            opt_type=opt_type,
            r=risk_free_rate,
            forward_price=fwd,
        )
        tte_col.append(t_yr)
        intr_col.append(intr)
        iv_col.append(iv)
        delta_col.append(delta)
        gamma_col.append(gamma)
        vega_col.append(vega)
        theta_col.append(theta_day)
        status_col.append(status)

    # Drop legacy IV/Greeks columns if present so recomputed Black-76 columns replace them cleanly
    drop_cols = [
        c
        for c in (
            "forward_price",
            "basis_pts",
            "time_to_expiry_years",
            "intrinsic_value",
            "iv",
            "delta",
            "gamma",
            "vega",
            "theta_per_day",
            "greeks_status",
            "pricing_model_version",
            "risk_free_rate",
        )
        if c in df.columns
    ]
    base_df = df.drop(drop_cols) if drop_cols else df
    enriched = base_df.with_columns(
        [
            pl.Series("forward_price", fwd_col, dtype=pl.Float64),
            pl.Series("basis_pts", basis_col, dtype=pl.Float64),
            pl.Series("time_to_expiry_years", tte_col, dtype=pl.Float64),
            pl.Series("intrinsic_value", intr_col, dtype=pl.Float64),
            pl.Series("iv", iv_col, dtype=pl.Float64),
            pl.Series("delta", delta_col, dtype=pl.Float64),
            pl.Series("gamma", gamma_col, dtype=pl.Float64),
            pl.Series("vega", vega_col, dtype=pl.Float64),
            pl.Series("theta_per_day", theta_col, dtype=pl.Float64),
            pl.Series("greeks_status", status_col, dtype=pl.String),
            pl.lit(pricing_model_version).alias("pricing_model_version"),
            pl.lit(risk_free_rate, dtype=pl.Float64).alias("risk_free_rate"),
        ]
    )
    tmp = out.with_suffix(".parquet.tmp")
    enriched.write_parquet(tmp, compression="zstd")
    tmp.replace(out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute Black-76 IV/Greeks on legacy ticks.")
    parser.add_argument("--input", required=True, help="Path to source ticks.parquet (read-only)")
    parser.add_argument("--output", default=None, help="Optional distinct output Parquet path")
    parser.add_argument("--risk-free-rate", type=float, default=0.065)
    parser.add_argument("--market-hours", default=None)
    args = parser.parse_args()

    out = recompute_file(
        Path(args.input),
        output_path=Path(args.output) if args.output else None,
        market_hours_path=Path(args.market_hours) if args.market_hours else None,
        risk_free_rate=args.risk_free_rate,
    )
    print(f"WROTE {out} (original untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
