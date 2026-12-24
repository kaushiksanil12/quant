"""Date-partitioned Parquet persistence and chronological replay loader for Kotak Neo ticks."""

from __future__ import annotations

import contextlib
import logging
import time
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


_OPTIONAL_TICK_DEFAULTS: dict[str, Any] = {
    "bid_orders": 0,
    "ask_orders": 0,
    "depth_level": 4,
    "depth_bids_json": None,
    "depth_asks_json": None,
}


def _align_tick_schema(df: pl.DataFrame) -> pl.DataFrame:
    """Backfill optional depth columns with defaults when reading legacy L1-only Parquet files."""
    if df.is_empty():
        return empty_tick_frame()
    missing_exprs: list[pl.Expr] = []
    for col, dtype in KOTAK_TICK_POLARS_SCHEMA.items():
        if col not in df.columns:
            missing_exprs.append(pl.lit(_OPTIONAL_TICK_DEFAULTS.get(col)).cast(dtype).alias(col))
    if missing_exprs:
        df = df.with_columns(missing_exprs)
    return df.select(list(KOTAK_TICK_POLARS_SCHEMA.keys()))


def _scan_aligned_tick_file(path: Path) -> pl.LazyFrame:
    """Build a schema-aligned lazy scan without eagerly loading the Parquet file into memory."""
    lf = pl.scan_parquet(path)
    existing_cols = set(lf.collect_schema().names())
    missing_exprs = [
        pl.lit(_OPTIONAL_TICK_DEFAULTS.get(col)).cast(dtype).alias(col)
        for col, dtype in KOTAK_TICK_POLARS_SCHEMA.items()
        if col not in existing_cols
    ]
    if missing_exprs:
        lf = lf.with_columns(missing_exprs)
    return lf.select(list(KOTAK_TICK_POLARS_SCHEMA.keys()))


class TickParquetStore:
    """Date-partitioned Parquet repository under ``base_dir/date=YYYY-MM-DD/``."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self._part_counters: dict[date, int] = {}

    def tick_path(self, trade_date: date) -> Path:
        """Return the compacted canonical Parquet file path for one trading day's ticks."""
        return self.base_dir / f"date={trade_date.isoformat()}" / "ticks.parquet"

    def parts_dir(self, trade_date: date) -> Path:
        """Return the append-only chunk directory for one trading day's ticks."""
        return self.base_dir / f"date={trade_date.isoformat()}" / "parts"

    def has_ticks(self, trade_date: date) -> bool:
        """Return True if either a compacted file or any chunk part exists for ``trade_date``."""
        if self.tick_path(trade_date).exists():
            return True
        pdir = self.parts_dir(trade_date)
        return pdir.exists() and any(pdir.glob("*.parquet"))

    def _next_part_path(self, trade_date: date) -> Path:
        pdir = self.parts_dir(trade_date)
        if trade_date not in self._part_counters:
            max_idx = 0
            if pdir.exists():
                for existing in pdir.glob("part-*.parquet"):
                    prefix = existing.stem.split("-", 2)
                    if len(prefix) >= 2 and prefix[1].isdigit():
                        max_idx = max(max_idx, int(prefix[1]))
            self._part_counters[trade_date] = max_idx
        self._part_counters[trade_date] += 1
        seq = self._part_counters[trade_date]
        return pdir / f"part-{seq:06d}-{time.time_ns()}.parquet"

    def candle_path(self, trade_date: date) -> Path:
        """Return the Parquet file path for one trading day's 1-minute candles."""
        return self.base_dir / f"date={trade_date.isoformat()}" / "candles_1min.parquet"

    def append_ticks(self, ticks: Sequence[MarketTick]) -> list[Path]:
        """Persist ticks in O(1) append-only chunk Parquet files (no full-file rewrites)."""
        if not ticks:
            return []
        batch_df = ticks_to_frame(ticks)
        written: list[Path] = []
        for (partition_date,), part_df in batch_df.group_by(["trade_date"], maintain_order=True):
            assert isinstance(partition_date, date)
            part_path = self._next_part_path(partition_date)
            _atomic_write_parquet(part_path, part_df.sort(["received_at_ist", "sequence_no"]))
            written.append(part_path)
        return written

    def compact_day(self, trade_date: date) -> Path | None:
        """Compact ``parts/*.parquet`` (and any prior ``ticks.parquet``) via streaming sink."""
        out_path = self.tick_path(trade_date)
        pdir = self.parts_dir(trade_date)
        part_files = sorted(pdir.glob("*.parquet")) if pdir.exists() else []
        if not part_files:
            return out_path if out_path.exists() else None

        sources: list[Path] = []
        if out_path.exists():
            sources.append(out_path)
        sources.extend(part_files)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".parquet.compact.tmp")
        lazy_frames = [_scan_aligned_tick_file(p) for p in sources]
        (
            pl.concat(lazy_frames, how="vertical")
            .sort(["received_at_ist", "sequence_no"])
            .sink_parquet(tmp_path)
        )
        tmp_path.replace(out_path)
        for p in part_files:
            with contextlib.suppress(OSError):
                p.unlink()
        with contextlib.suppress(OSError):
            pdir.rmdir()
        self._part_counters.pop(trade_date, None)
        logger.info("Compacted %d tick chunk(s) into %s.", len(part_files), out_path)
        return out_path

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
        """List all trading dates currently persisted (compacted file or uncompacted chunks)."""
        if not self.base_dir.exists():
            return []
        dates: list[date] = []
        for child in sorted(self.base_dir.glob("date=*")):
            pdir = child / "parts"
            has_parts = pdir.exists() and any(pdir.glob("*.parquet"))
            if (child / "ticks.parquet").exists() or has_parts:
                suffix = child.name.removeprefix("date=")
                try:
                    dates.append(date.fromisoformat(suffix))
                except ValueError:
                    continue
        return sorted(dates)

    def _load_day_ticks(self, trade_date: date) -> pl.DataFrame:
        files: list[Path] = []
        compacted = self.tick_path(trade_date)
        if compacted.exists():
            files.append(compacted)
        pdir = self.parts_dir(trade_date)
        if pdir.exists():
            files.extend(sorted(pdir.glob("*.parquet")))
        if not files:
            return empty_tick_frame()
        frames = [_align_tick_schema(pl.read_parquet(f)) for f in files]
        return pl.concat(frames, how="vertical").sort(["received_at_ist", "sequence_no"])

    def load_ticks(self, trade_date: date | None = None) -> pl.DataFrame:
        """Load saved ticks for one date or across all available date partitions."""
        if trade_date is not None:
            return self._load_day_ticks(trade_date)

        dates = self.list_tick_dates()
        if not dates:
            return empty_tick_frame()
        frames = [self._load_day_ticks(d) for d in dates]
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
