"""Chunked backfill of NIFTY 50 1-minute spot candles from Kotak Neo API.

Token-only (no TOTP required). Strictly read-only market data.
Writes deduplicated Parquet to <QUAT_DATA_ROOT>/bronze/kotak_candles/nifty50_1min.parquet.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from backend.broker.kotak.candles import (
    CANDLE_POLARS_SCHEMA,
    IST_ZONE,
    parse_historical_candles_payload,
)
from backend.broker.kotak.client import KotakDataClientError, KotakDataOnlyClient
from backend.broker.kotak.config import load_kotak_credentials


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill NIFTY 50 1-min candles from Kotak Neo.")
    parser.add_argument("--neosymbol", default="nse_cm|Nifty 50")
    parser.add_argument("--interval", default="1min")
    parser.add_argument("--chunk-days", type=int, default=5)
    parser.add_argument("--max-days-back", type=int, default=365)
    parser.add_argument("--sleep-seconds", type=float, default=2.0)
    parser.add_argument("--empty-streak", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    out_path = data_root / "bronze" / "kotak_candles" / "nifty50_1min.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    creds = load_kotak_credentials()
    client = KotakDataOnlyClient(creds)

    today = date.today()
    end_date = today
    earliest_allowed = today - timedelta(days=args.max_days_back)

    frames: list[pl.DataFrame] = []
    consecutive_empty = 0
    chunk_num = 0

    while end_date >= earliest_allowed and consecutive_empty < args.empty_streak:
        start_date = max(earliest_allowed, end_date - timedelta(days=args.chunk_days - 1))
        chunk_num += 1
        if chunk_num > 1:
            time.sleep(args.sleep_seconds)

        try:
            payload = client.get_historical_data(
                neosymbol=args.neosymbol,
                interval=args.interval,
                from_date=start_date.isoformat(),
                to_date=end_date.isoformat(),
            )
        except KotakDataClientError as exc:
            print(f"[chunk {chunk_num}] {start_date}..{end_date}: ERR {exc}")
            if "too many request" in str(exc).lower():
                time.sleep(args.sleep_seconds * 2.5)
                continue
            consecutive_empty += 1
            end_date = start_date - timedelta(days=1)
            continue

        df = parse_historical_candles_payload(
            payload,
            exchange_segment="nse_cm",
            instrument_token="Nifty 50",
            trading_symbol="NIFTY 50",
            interval=args.interval,
            fetched_at_ist=datetime.now(tz=IST_ZONE),
        )
        if df.height == 0:
            consecutive_empty += 1
            print(
                f"[chunk {chunk_num}] {start_date}..{end_date}: "
                f"0 rows (empty={consecutive_empty})"
            )
        else:
            consecutive_empty = 0
            frames.append(df)
            print(
                f"[chunk {chunk_num}] {start_date}..{end_date}: {df.height} rows "
                f"({df['timestamp_ist'].min()!r} -> {df['timestamp_ist'].max()!r})"
            )

        end_date = start_date - timedelta(days=1)

    if not frames:
        print("No candles returned.")
        return 1

    combined = (
        pl.concat(frames, how="vertical")
        .cast(pl.Schema(CANDLE_POLARS_SCHEMA))
        .unique(subset=["timestamp_ist"], keep="last")
        .sort("timestamp_ist")
    )
    combined.write_parquet(out_path, compression="zstd")
    n_days = combined["trade_date"].n_unique()
    print(
        f"SAVED {out_path}: {combined.height} rows across {n_days} trading days "
        f"({combined['timestamp_ist'].min()!r} -> {combined['timestamp_ist'].max()!r})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
