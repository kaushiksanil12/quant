"""Date-partitioned Parquet persistence and chronological replay loader for Kotak Neo ticks."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)
IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")

KOTAK_TICK_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "received_at_ist": pl.Datetime("us"),
    "exchange_time_ist": pl.Datetime("us"),
    "has_exchange_time": pl.Boolean(),
    "trade_date": pl.Date(),
    "instrument_kind": pl.String(),
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "expiry_date": pl.Date(),
    "strike_price": pl.Float64(),
    "option_type": pl.String(),
    "lot_size": pl.Int64(),
    "ltp": pl.Float64(),
    "bid": pl.Float64(),
    "bid_qty": pl.Int64(),
    "ask": pl.Float64(),
    "ask_qty": pl.Int64(),
    "bid_orders": pl.Int64(),
    "ask_orders": pl.Int64(),
    "depth_level": pl.Int64(),
    "depth_bids_json": pl.String(),
    "depth_asks_json": pl.String(),
    "volume": pl.Int64(),
    "open_interest": pl.Int64(),
    "spot_at_tick": pl.Float64(),
    "sequence_no": pl.Int64(),
}


def normalize_naive_ist(dt: datetime) -> datetime:
    """Normalize an aware or naive datetime to wall-clock naive IST."""
    if dt.tzinfo is not None:
        return dt.astimezone(IST_ZONE).replace(tzinfo=None)
    return dt


class MarketTick(BaseModel):
    """Normalized L1 market tick for NIFTY spot or NSE F&O option contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    received_at_ist: datetime
    exchange_time_ist: datetime
    has_exchange_time: bool = True
    trade_date: date
    instrument_kind: Literal["SPOT", "OPTION", "FUTURE"]
    exchange_segment: str = Field(min_length=1)
    instrument_token: str = Field(min_length=1)
    trading_symbol: str = Field(min_length=1)
    expiry_date: date | None = None
    strike_price: float | None = None
    option_type: Literal["CE", "PE"] | None = None
    lot_size: int | None = None
    ltp: float = Field(default=0.0, ge=0.0)
    bid: float = Field(default=0.0, ge=0.0)
    bid_qty: int = Field(default=0, ge=0)
    ask: float = Field(default=0.0, ge=0.0)
    ask_qty: int = Field(default=0, ge=0)
    bid_orders: int = Field(default=0, ge=0)
    ask_orders: int = Field(default=0, ge=0)
    depth_level: int = Field(default=4, ge=1)
    depth_bids_json: str | None = None
    depth_asks_json: str | None = None
    volume: int = Field(default=0, ge=0)
    open_interest: int = Field(default=0, ge=0)
    spot_at_tick: float | None = None
    sequence_no: int = Field(default=0, ge=0)


def empty_tick_frame() -> pl.DataFrame:
    """Return an empty Polars frame matching ``KOTAK_TICK_POLARS_SCHEMA``."""
    return pl.DataFrame(schema=KOTAK_TICK_POLARS_SCHEMA)


def ticks_to_frame(ticks: Sequence[MarketTick]) -> pl.DataFrame:
    """Convert normalized ``MarketTick`` objects into a typed Polars DataFrame."""
    if not ticks:
        return empty_tick_frame()
    rows = [
        {
            **t.model_dump(),
            "received_at_ist": normalize_naive_ist(t.received_at_ist),
            "exchange_time_ist": normalize_naive_ist(t.exchange_time_ist),
        }
        for t in ticks
    ]
    return pl.DataFrame(rows, schema=KOTAK_TICK_POLARS_SCHEMA).sort(
        ["received_at_ist", "sequence_no"]
    )


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def _align_tick_schema(df: pl.DataFrame) -> pl.DataFrame:
    """Backfill optional depth columns with defaults when reading legacy L1-only Parquet files."""
    if df.is_empty():
        return empty_tick_frame()
    missing_exprs: list[pl.Expr] = []
    defaults: dict[str, Any] = {
        "bid_orders": 0,
        "ask_orders": 0,
        "depth_level": 4,
        "depth_bids_json": None,
        "depth_asks_json": None,
    }
    for col, dtype in KOTAK_TICK_POLARS_SCHEMA.items():
        if col not in df.columns:
            missing_exprs.append(pl.lit(defaults.get(col)).cast(dtype).alias(col))
    if missing_exprs:
        df = df.with_columns(missing_exprs)
    return df.select(list(KOTAK_TICK_POLARS_SCHEMA.keys()))


class TickParquetStore:
    """Date-partitioned Parquet repository under ``base_dir/date=YYYY-MM-DD/``."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def tick_path(self, trade_date: date) -> Path:
        """Return the Parquet file path for one trading day's ticks."""
        return self.base_dir / f"date={trade_date.isoformat()}" / "ticks.parquet"

    def candle_path(self, trade_date: date) -> Path:
        """Return the Parquet file path for one trading day's 1-minute candles."""
        return self.base_dir / f"date={trade_date.isoformat()}" / "candles_1min.parquet"

    def append_ticks(self, ticks: Sequence[MarketTick]) -> list[Path]:
        """Persist ticks atomically into date-partitioned Parquet files."""
        if not ticks:
            return []
        batch_df = ticks_to_frame(ticks)
        written: list[Path] = []
        for (partition_date,), part_df in batch_df.group_by(["trade_date"], maintain_order=True):
            assert isinstance(partition_date, date)
            out_path = self.tick_path(partition_date)
            if out_path.exists():
                existing = _align_tick_schema(pl.read_parquet(out_path))
                merged = (
                    pl.concat([existing, part_df], how="vertical")
                    .sort(["received_at_ist", "sequence_no"])
                )
            else:
                merged = part_df.sort(["received_at_ist", "sequence_no"])
            _atomic_write_parquet(out_path, merged)
            written.append(out_path)
        return written

    def save_candles(self, candles_df: pl.DataFrame) -> list[Path]:
        """Persist 1-minute candle bars atomically per ``trade_date`` partition."""
        if candles_df.is_empty():
            return []
        written: list[Path] = []
        for (partition_date,), part_df in candles_df.group_by(["trade_date"], maintain_order=True):
            assert isinstance(partition_date, date)
            out_path = self.candle_path(partition_date)
            if out_path.exists():
                existing = pl.read_parquet(out_path)
                merged = pl.concat([existing, part_df], how="vertical")
            else:
                merged = part_df
            merged = merged.unique(
                subset=["exchange_segment", "instrument_token", "timestamp_ist"],
                keep="last",
            ).sort(["exchange_segment", "instrument_token", "timestamp_ist"])
            _atomic_write_parquet(out_path, merged)
            written.append(out_path)
        return written

    def list_tick_dates(self) -> list[date]:
        """List all trading dates currently persisted in Parquet partitions."""
        if not self.base_dir.exists():
            return []
        dates: list[date] = []
        for child in sorted(self.base_dir.glob("date=*")):
            if (child / "ticks.parquet").exists():
                suffix = child.name.removeprefix("date=")
                try:
                    dates.append(date.fromisoformat(suffix))
                except ValueError:
                    continue
        return sorted(dates)

    def load_ticks(self, trade_date: date | None = None) -> pl.DataFrame:
        """Load saved ticks for one date or across all available date partitions."""
        if trade_date is not None:
            path = self.tick_path(trade_date)
            if not path.exists():
                return empty_tick_frame()
            return _align_tick_schema(pl.read_parquet(path)).sort(
                ["received_at_ist", "sequence_no"]
            )

        files = sorted(self.base_dir.glob("date=*/ticks.parquet"))
        if not files:
            return empty_tick_frame()
        frames = [_align_tick_schema(pl.read_parquet(f)) for f in files]
        return pl.concat(frames, how="vertical").sort(["received_at_ist", "sequence_no"])

    def load_candles(self, trade_date: date) -> pl.DataFrame:
        """Load persisted 1-minute candles for ``trade_date``, or empty frame."""
        path = self.candle_path(trade_date)
        if not path.exists():
            return pl.DataFrame()
        return pl.read_parquet(path).sort(["exchange_segment", "instrument_token", "timestamp_ist"])

    def iter_replay_ticks(self, trade_date: date | None = None) -> Iterator[MarketTick]:
        """Yield validated ``MarketTick`` objects in strict chronological order for replay."""
        df = self.load_ticks(trade_date=trade_date)
        for row in df.iter_rows(named=True):
            yield MarketTick.model_validate(row)
