"""Standalone backfill of 2026-12-29 NIFTY option 1-min candles from Kotak Neo API.

Token-only (NO totp_validate() call — never disturbs the EC2 collector session).
Strictly read-only market data; zero order placement/modify/cancel APIs.

Docs-verified SDK signature (kotakneoapi==3.0.13):
    NeoAPI.historical_data(
        neosymbol="nse_fo|<token>",
        interval="1min",
        from_date="YYYY-MM-DD",
        to_date="YYYY-MM-DD",
    )

Saves to <QUAT_DATA_ROOT>/bronze/kotak_option_candles/expiry=2026-12-29/
with source="kotak_history" and microstructure_usable=False.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
from neo_api_client.neo_api import NeoAPI

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
CAS2_EFFECTIVE_DATE = date(2026, 12, 7)

OPTION_CANDLE_SCHEMA: dict[str, pl.DataType] = {
    "timestamp_ist": pl.Datetime("us"),
    "trade_date": pl.Date(),
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "expiry_date": pl.Date(),
    "strike_price": pl.Float64(),
    "option_type": pl.String(),
    "interval": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
    "open_interest": pl.Int64(),
    "source": pl.String(),
    "microstructure_usable": pl.Boolean(),
    "fetched_at_ist": pl.Datetime("us"),
}


def _load_consumer_key(env_path: Path) -> str:
    if not env_path.exists():
        raise FileNotFoundError(f"Credentials file not found: {env_path}")
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "NEO_CONSUMER_KEY":
            cleaned = v.strip().strip('"').strip("'")
            if cleaned:
                return cleaned
    raise ValueError(f"NEO_CONSUMER_KEY not found in {env_path}")


def _to_naive_ist(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, (int, float)):
        epoch = float(raw_ts)
        if epoch > 1e12:
            epoch /= 1000.0
        return datetime.fromtimestamp(epoch, tz=UTC).astimezone(IST).replace(tzinfo=None)
    text = str(raw_ts).strip()
    if text.isdigit():
        return _to_naive_ist(int(text))
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            return dt.astimezone(IST).replace(tzinfo=None)
        return dt.replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized candle timestamp: {raw_ts!r}")


def _extract_candle_rows(payload: Any) -> list[Any]:
    if not isinstance(payload, dict):
        return []
    data = payload.get("data", payload)
    if isinstance(data, dict):
        if isinstance(data.get("candles"), list):
            return list(data["candles"])
        if isinstance(data.get("result"), list):
            return list(data["result"])
    if isinstance(data, list):
        return list(data)
    return []


def _parse_payload(
    payload: Any,
    *,
    contract: dict[str, Any],
    interval: str,
    fetched_at_ist: datetime,
) -> list[dict[str, Any]]:
    raw_rows = _extract_candle_rows(payload)
    out: list[dict[str, Any]] = []
    for item in raw_rows:
        if isinstance(item, (list, tuple)) and len(item) >= 5:
            ts = _to_naive_ist(item[0])
            o_val, h_val, l_val, c_val = (
                float(item[1]),
                float(item[2]),
                float(item[3]),
                float(item[4]),
            )
            vol = int(float(item[5])) if len(item) > 5 and item[5] is not None else 0
            oi = int(float(item[6])) if len(item) > 6 and item[6] is not None else 0
        elif isinstance(item, dict):
            ts_raw = item.get("timestamp") or item.get("time") or item.get("ts")
            if ts_raw is None:
                continue
            ts = _to_naive_ist(ts_raw)
            o_val = float(item["open"])
            h_val = float(item["high"])
            l_val = float(item["low"])
            c_val = float(item["close"])
            vol = int(float(item.get("volume", 0) or 0))
            oi = int(float(item.get("oi", item.get("open_interest", 0)) or 0))
        else:
            continue
        out.append(
            {
                "timestamp_ist": ts,
                "trade_date": ts.date(),
                "exchange_segment": "nse_fo",
                "instrument_token": str(contract["instrument_token"]),
                "trading_symbol": str(contract["trading_symbol"]),
                "expiry_date": contract["expiry_date"],
                "strike_price": float(contract["strike_price"]),
                "option_type": str(contract["option_type"]),
                "interval": interval,
                "open": o_val,
                "high": h_val,
                "low": l_val,
                "close": c_val,
                "volume": max(0, vol),
                "open_interest": max(0, oi),
                "source": "kotak_history",
                "microstructure_usable": False,
                "fetched_at_ist": fetched_at_ist,
            }
        )
    return out


def _expected_minutes_for_day(d: date, expiry: date) -> int:
    # 09:15..15:29 = 375 mins (pre-CAS2 or expiry day); 09:15..15:44 = 390 mins (CAS2 non-expiry)
    if d < CAS2_EFFECTIVE_DATE or d == expiry:
        return 375
    return 390


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "too many request", "rate limit", "ratelimit"))


def _load_target_contracts(
    data_root: Path,
    *,
    tick_dates: list[str],
    expiry_iso: str,
) -> list[dict[str, Any]]:
    frames: list[pl.DataFrame] = []
    for ds in tick_dates:
        p = data_root / "bronze" / "kotak_ticks" / "schema=v2" / f"date={ds}" / "ticks_v2.parquet"
        if not p.exists():
            print(f"WARN: missing ticks file {p}")
            continue
        df = (
            pl.scan_parquet(str(p))
            .filter(
                (pl.col("instrument_kind") == "OPTION")
                & (pl.col("expiry_date").cast(pl.String) == expiry_iso)
            )
            .select(
                "instrument_token",
                "trading_symbol",
                "strike_price",
                "option_type",
                "expiry_date",
            )
            .unique()
            .collect(engine="streaming")
        )
        frames.append(df)
    if not frames:
        return []
    combined = (
        pl.concat(frames, how="vertical")
        .unique(subset=["instrument_token"])
        .sort(["strike_price", "option_type"])
    )
    return combined.to_dicts()


def _iter_date_chunks(start: date, end: date, chunk_days: int) -> list[tuple[date, date]]:
    if start > end:
        return []
    chunks: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        c_end = min(end, cur + timedelta(days=chunk_days - 1))
        chunks.append((cur, c_end))
        cur = c_end + timedelta(days=1)
    return chunks


def _read_existing_parquet(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    if df.is_empty():
        return None
    return df.cast(pl.Schema(OPTION_CANDLE_SCHEMA))


def _write_parquet_atomic(df: pl.DataFrame, out_path: Path) -> None:
    tmp = out_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(out_path)


def _aggregate_missing_minutes_per_day(
    report_contracts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_day: dict[str, dict[str, Any]] = {}
    for c in report_contracts:
        for row in c.get("per_day", []):
            td = str(row["trade_date"])
            bucket = by_day.setdefault(
                td,
                {
                    "trade_date": td,
                    "contracts": 0,
                    "candles": 0,
                    "expected_minutes": int(row["expected_minutes"]),
                    "expected_minutes_total": 0,
                    "missing_minutes_total": 0,
                    "contracts_with_missing": 0,
                    "flat_zero_vol_total": 0,
                },
            )
            bucket["contracts"] += 1
            bucket["candles"] += int(row["candles"])
            bucket["expected_minutes_total"] += int(row["expected_minutes"])
            missing = int(row["missing_minutes"])
            bucket["missing_minutes_total"] += missing
            if missing > 0:
                bucket["contracts_with_missing"] += 1
            bucket["flat_zero_vol_total"] += int(row["flat_zero_vol"])
    return [by_day[d] for d in sorted(by_day)]


def _summarize_contract(df: pl.DataFrame, contract: dict[str, Any]) -> dict[str, Any]:
    if df.is_empty():
        return {
            "instrument_token": str(contract["instrument_token"]),
            "trading_symbol": str(contract["trading_symbol"]),
            "total_candles": 0,
            "days": 0,
            "flat_zero_vol_total": 0,
            "missing_minutes_total": 0,
            "per_day": [],
        }
    expiry = contract["expiry_date"]
    per_day_rows: list[dict[str, Any]] = []
    total_flat_zv = 0
    total_missing = 0
    grouped = (
        df.with_columns(
            (
                (pl.col("open") == pl.col("high"))
                & (pl.col("high") == pl.col("low"))
                & (pl.col("low") == pl.col("close"))
                & (pl.col("volume") == 0)
            ).alias("is_flat_zv")
        )
        .group_by("trade_date")
        .agg(
            pl.len().alias("candles"),
            pl.col("timestamp_ist").n_unique().alias("unique_mins"),
            pl.col("is_flat_zv").sum().alias("flat_zero_vol"),
            pl.col("volume").sum().alias("total_vol"),
            pl.col("timestamp_ist").min().alias("first_ts"),
            pl.col("timestamp_ist").max().alias("last_ts"),
        )
        .sort("trade_date")
    )
    for r in grouped.to_dicts():
        td: date = r["trade_date"]
        expected = _expected_minutes_for_day(td, expiry)
        missing = max(0, expected - int(r["unique_mins"]))
        flat_zv = int(r["flat_zero_vol"])
        total_flat_zv += flat_zv
        total_missing += missing
        per_day_rows.append(
            {
                "trade_date": td.isoformat(),
                "candles": int(r["candles"]),
                "expected_minutes": expected,
                "missing_minutes": missing,
                "flat_zero_vol": flat_zv,
                "total_vol": int(r["total_vol"]),
                "first_ist": str(r["first_ts"]),
                "last_ist": str(r["last_ts"]),
            }
        )
    return {
        "instrument_token": str(contract["instrument_token"]),
        "trading_symbol": str(contract["trading_symbol"]),
        "total_candles": int(df.height),
        "days": len(per_day_rows),
        "flat_zero_vol_total": total_flat_zv,
        "missing_minutes_total": total_missing,
        "per_day": per_day_rows,
    }


def _fetch_chunk_with_retry(
    client: NeoAPI,
    *,
    neosymbol: str,
    interval: str,
    from_iso: str,
    to_iso: str,
    max_retries: int,
    min_spacing_sec: float,
    last_call_mono: list[float],
) -> tuple[Any | None, str | None]:
    for attempt in range(max_retries + 1):
        wait = min_spacing_sec - (time.monotonic() - last_call_mono[0])
        if wait > 0:
            time.sleep(wait)
        last_call_mono[0] = time.monotonic()
        try:
            payload = client.historical_data(
                neosymbol=neosymbol,
                interval=interval,
                from_date=from_iso,
                to_date=to_iso,
            )
            # Some SDK versions return error dict instead of raising on 429
            if isinstance(payload, dict) and payload.get("error"):
                msg = str(payload.get("message") or payload)
                if (
                    "too many request" in msg.lower() or "429" in msg.lower()
                ) and attempt < max_retries:
                    backoff = 2.0 * (2**attempt)
                    print(f"    429/rate-limit ({msg}); retrying in {backoff:.1f}s...")
                    time.sleep(backoff)
                    continue
                return None, msg
            return payload, None
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < max_retries:
                backoff = 2.0 * (2**attempt)
                print(f"    429/rate-limit ({exc}); retrying in {backoff:.1f}s...")
                time.sleep(backoff)
                continue
            return None, str(exc)
    return None, "max_retries_exceeded"


def main(argv: list[str] | None = None) -> int:
    today_ist = datetime.now(IST).date().isoformat()
    parser = argparse.ArgumentParser(description="Backfill 2026-12-29 NIFTY option 1-min candles.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--expiry", default="2026-12-29")
    parser.add_argument("--tick-dates", nargs="+", default=["2026-12-23", "2026-12-24"])
    parser.add_argument("--from-date", default="2026-11-30")
    parser.add_argument("--to-date", default=today_ist)
    parser.add_argument("--interval", default="1min")
    parser.add_argument("--chunk-days", type=int, default=5)
    parser.add_argument("--min-spacing-sec", type=float, default=1.05)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--only-token", default=None)
    parser.add_argument("--max-contracts", type=int, default=None)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip contracts whose token=<tok>.parquet already exists.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help=(
            "Fetch from each contract's last saved trade_date (inclusive) to --to-date, "
            "merge by timestamp (newer rows replace old), and write atomically."
        ),
    )
    args = parser.parse_args(argv)

    if args.skip_existing and args.update:
        parser.error("--skip-existing and --update are mutually exclusive.")

    data_root = args.data_root or Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    env_path = args.env_file or (data_root / "secrets" / "kotak_neo.env")
    out_dir = data_root / "bronze" / "kotak_option_candles" / f"expiry={args.expiry}"
    out_dir.mkdir(parents=True, exist_ok=True)

    contracts = _load_target_contracts(
        data_root, tick_dates=args.tick_dates, expiry_iso=args.expiry
    )
    if args.only_token:
        contracts = [c for c in contracts if str(c["instrument_token"]) == str(args.only_token)]
    if args.max_contracts is not None:
        contracts = contracts[: max(0, int(args.max_contracts))]
    if not contracts:
        print("No matching contracts found.")
        return 1

    mode = "update" if args.update else ("skip_existing" if args.skip_existing else "full")
    print(
        f"Target contracts: {len(contracts)} | expiry={args.expiry} | mode={mode} | "
        f"range={args.from_date}..{args.to_date} | interval={args.interval} | "
        f"chunk_days={args.chunk_days} | spacing>={args.min_spacing_sec}s"
    )
    start_d = date.fromisoformat(args.from_date)
    end_d = date.fromisoformat(args.to_date)
    chunk_days = max(1, int(args.chunk_days))

    # Avoid loading credentials / creating client if every contract is skipped.
    client: NeoAPI | None = None
    last_call_mono = [0.0]

    report_contracts: list[dict[str, Any]] = []
    failed_contracts: list[dict[str, Any]] = []
    empty_contracts: list[dict[str, Any]] = []
    skipped_contracts: list[str] = []
    chunk_issues: list[dict[str, str]] = []

    for idx, contract in enumerate(contracts, start=1):
        tok = str(contract["instrument_token"])
        sym = str(contract["trading_symbol"])
        neosymbol = f"nse_fo|{tok}"
        out_path = out_dir / f"token={tok}.parquet"

        if args.skip_existing and out_path.exists():
            existing_df = _read_existing_parquet(out_path)
            if existing_df is not None:
                skipped_contracts.append(f"{sym} ({tok})")
                print(
                    f"\n[{idx}/{len(contracts)}] {sym} ({neosymbol}) "
                    f"SKIPPED (existing: {existing_df.height} candles)"
                )
                summary = _summarize_contract(existing_df, contract)
                summary["status"] = "skipped_existing"
                summary["empty_chunks"] = 0
                summary["error_chunks"] = 0
                report_contracts.append(summary)
                continue

        existing_df = _read_existing_parquet(out_path) if args.update else None
        contract_start = start_d
        if args.update and existing_df is not None:
            last_saved = existing_df["trade_date"].max()
            if isinstance(last_saved, date):
                contract_start = last_saved

        chunks = _iter_date_chunks(contract_start, end_d, chunk_days)
        print(
            f"\n[{idx}/{len(contracts)}] {sym} ({neosymbol}) "
            f"[{contract_start}..{end_d}, {len(chunks)} chunk(s)]"
        )

        if not chunks:
            summary_df = (
                existing_df
                if existing_df is not None
                else pl.DataFrame(schema=OPTION_CANDLE_SCHEMA)
            )
            summary = _summarize_contract(summary_df, contract)
            summary["status"] = "up_to_date"
            summary["empty_chunks"] = 0
            summary["error_chunks"] = 0
            report_contracts.append(summary)
            print("  UP TO DATE (no date range to fetch)")
            continue

        if client is None:
            consumer_key = _load_consumer_key(env_path)
            # Token-only client: NEVER calls totp_validate() or affects EC2 collector session.
            client = NeoAPI(consumer_key=consumer_key, environment="prod")

        fetched_at = datetime.now(IST).replace(tzinfo=None)
        new_rows: list[dict[str, Any]] = []
        contract_errors: list[str] = []
        contract_empty_chunks = 0
        for c_start, c_end in chunks:
            payload, err = _fetch_chunk_with_retry(
                client,
                neosymbol=neosymbol,
                interval=args.interval,
                from_iso=c_start.isoformat(),
                to_iso=c_end.isoformat(),
                max_retries=args.max_retries,
                min_spacing_sec=args.min_spacing_sec,
                last_call_mono=last_call_mono,
            )
            if err is not None:
                err_msg = f"{c_start}..{c_end}: {err}"
                contract_errors.append(err_msg)
                print(f"  {c_start}..{c_end}: ERROR {err}")
                chunk_issues.append(
                    {
                        "symbol": sym,
                        "token": tok,
                        "range": f"{c_start}..{c_end}",
                        "reason": f"error:{err}",
                    }
                )
                continue
            parsed = _parse_payload(
                payload, contract=contract, interval=args.interval, fetched_at_ist=fetched_at
            )
            if not parsed:
                contract_empty_chunks += 1
                print(f"  {c_start}..{c_end}: 0 candles (empty)")
                chunk_issues.append(
                    {
                        "symbol": sym,
                        "token": tok,
                        "range": f"{c_start}..{c_end}",
                        "reason": "empty",
                    }
                )
            else:
                print(
                    f"  {c_start}..{c_end}: {len(parsed)} candles "
                    f"({parsed[0]['timestamp_ist']} -> {parsed[-1]['timestamp_ist']})"
                )
                new_rows.extend(parsed)

        # Safety invariant: failed or empty responses NEVER overwrite existing saved Parquet.
        saved_df: pl.DataFrame
        status: str
        had_existing = existing_df is not None or out_path.exists()
        if new_rows:
            new_df = pl.DataFrame(new_rows, schema=OPTION_CANDLE_SCHEMA)
            if existing_df is not None:
                # Older rows first, newer rows second => keep="last" replaces old rows.
                merged = pl.concat([existing_df, new_df], how="vertical")
                saved_df = merged.unique(subset=["timestamp_ist"], keep="last").sort(
                    "timestamp_ist"
                )
                status = "updated_partial_error" if contract_errors else "updated"
            else:
                saved_df = new_df.unique(subset=["timestamp_ist"], keep="last").sort(
                    "timestamp_ist"
                )
                status = "fetched_partial_error" if contract_errors else "fetched"
            _write_parquet_atomic(saved_df, out_path)
            print(f"  SAVED {out_path} ({saved_df.height} unique candles, status={status})")
        else:
            preserved = _read_existing_parquet(out_path) if out_path.exists() else None
            saved_df = (
                preserved if preserved is not None else pl.DataFrame(schema=OPTION_CANDLE_SCHEMA)
            )
            if contract_errors:
                status = "failed_preserved" if preserved is not None else "failed"
                print(
                    f"  FAILED for {sym} (errors={len(contract_errors)}, "
                    f"preserved_existing={preserved is not None})"
                )
            else:
                status = "empty_preserved" if preserved is not None else "empty"
                print(f"  EMPTY for {sym} (preserved_existing={preserved is not None})")

        if contract_errors:
            failed_contracts.append(
                {
                    "instrument_token": tok,
                    "trading_symbol": sym,
                    "status": status,
                    "error_count": len(contract_errors),
                    "errors": contract_errors,
                    "saved_data_preserved": bool(had_existing and not new_rows),
                }
            )
        elif not new_rows:
            empty_contracts.append(
                {
                    "instrument_token": tok,
                    "trading_symbol": sym,
                    "status": status,
                    "saved_data_preserved": bool(had_existing),
                }
            )

        summary = _summarize_contract(saved_df, contract)
        summary["status"] = status
        summary["empty_chunks"] = contract_empty_chunks
        summary["error_chunks"] = len(contract_errors)
        report_contracts.append(summary)

    missing_per_day = _aggregate_missing_minutes_per_day(report_contracts)
    contracts_with_data = sum(1 for c in report_contracts if c["total_candles"] > 0)
    total_candles = sum(int(c["total_candles"]) for c in report_contracts)
    total_flat_zv = sum(int(c["flat_zero_vol_total"]) for c in report_contracts)
    total_missing = sum(int(c["missing_minutes_total"]) for c in report_contracts)

    report = {
        "expiry": args.expiry,
        "mode": mode,
        "from_date": args.from_date,
        "to_date": args.to_date,
        "interval": args.interval,
        "source": "kotak_history",
        "microstructure_usable": False,
        "contracts_attempted": len(contracts),
        "contracts_skipped_existing": len(skipped_contracts),
        "skipped_contracts": skipped_contracts,
        "contracts_with_data": contracts_with_data,
        "total_candles": total_candles,
        "flat_zero_vol_total": total_flat_zv,
        "missing_minutes_total": total_missing,
        "failed_contract_count": len(failed_contracts),
        "failed_contracts": failed_contracts,
        "empty_contract_count": len(empty_contracts),
        "empty_contracts": empty_contracts,
        "empty_chunk_count": sum(1 for e in chunk_issues if e["reason"] == "empty"),
        "error_chunk_count": sum(1 for e in chunk_issues if e["reason"].startswith("error:")),
        "missing_minutes_per_day": missing_per_day,
        "contracts": report_contracts,
    }
    report_path = out_dir / "report.json"
    report_tmp = report_path.with_suffix(".json.tmp")
    report_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_tmp.replace(report_path)

    print(f"\n=== REPORT WRITTEN: {report_path} ===")
    print(
        f"Summary: attempted={len(contracts)} | skipped={len(skipped_contracts)} | "
        f"with_data={contracts_with_data} | failed={len(failed_contracts)} | "
        f"empty={len(empty_contracts)} | candles={total_candles} | "
        f"missing_mins={total_missing} | flat_zv={total_flat_zv}"
    )
    if failed_contracts:
        print("Failed contracts:")
        for fc in failed_contracts:
            print(
                f"  - {fc['trading_symbol']} ({fc['instrument_token']}): "
                f"{fc['status']} ({fc['error_count']} err)"
            )
    if empty_contracts:
        print("Empty contracts:")
        for ec in empty_contracts:
            print(f"  - {ec['trading_symbol']} ({ec['instrument_token']}): {ec['status']}")
    if missing_per_day:
        print("Missing minutes per day:")
        print(
            f"  {'date':<12} {'n':>3} {'exp':>4} {'candles':>8} "
            f"{'missing':>8} {'w/miss':>6} {'flat0':>6}"
        )
        for d in missing_per_day:
            print(
                f"  {d['trade_date']:<12} {d['contracts']:>3} {d['expected_minutes']:>4} "
                f"{d['candles']:>8} {d['missing_minutes_total']:>8} "
                f"{d['contracts_with_missing']:>6} {d['flat_zero_vol_total']:>6}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
