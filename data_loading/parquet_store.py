"""Parquet-backed market data loader implementing ``contracts.MarketDataLoader``."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import polars as pl

from contracts.market_data import (
    DERIVATIVE_TICK_POLARS_SCHEMA,
    MarketDataLoader,
    validate_eod_chain_frame,
)


class ParquetDataLoader(MarketDataLoader):
    """Loader reading pre-validated EOD derivative chain Parquet files via lazy scan."""

    def __init__(
        self,
        parquet_path: Path,
        *,
        is_synthetic: bool = False,
        source_label: str = "parquet_eod_store",
    ) -> None:
        self._parquet_path = parquet_path
        self._is_synthetic = is_synthetic
        self._source_label = source_label

    @property
    def source_name(self) -> str:
        return self._source_label

    @property
    def is_synthetic(self) -> bool:
        return self._is_synthetic

    def available_date_range(self, symbol: str = "NIFTY") -> tuple[date, date]:
        sym = symbol.upper()
        stats = (
            pl.scan_parquet(self._parquet_path)
            .filter(pl.col("symbol") == sym)
            .select(
                pl.col("trade_date").min().alias("min_date"),
                pl.col("trade_date").max().alias("max_date"),
            )
            .collect()
        )
        min_d = stats["min_date"][0]
        max_d = stats["max_date"][0]
        if min_d is None or max_d is None:
            raise ValueError(f"No rows found for symbol {sym!r} in {self._parquet_path}.")
        return min_d, max_d

    def load_eod_chain(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        if end_date < start_date:
            raise ValueError("end_date must be >= start_date.")
        sym = symbol.upper()
        df = (
            pl.scan_parquet(self._parquet_path)
            .filter(
                (pl.col("symbol") == sym)
                & (pl.col("trade_date") >= start_date)
                & (pl.col("trade_date") <= end_date)
            )
            .collect()
            .cast(DERIVATIVE_TICK_POLARS_SCHEMA)
            .sort(
                ["trade_date", "expiry_date", "instrument_type", "strike_price", "option_type"],
                nulls_last=False,
            )
        )
        return validate_eod_chain_frame(df)


class NSEBhavcopyLoader(MarketDataLoader):
    """Legacy interface stub preserved for backward-compatible interface checks."""

    def __init__(
        self,
        bhavcopy_dir: Path,
        *,
        bhavcopy_format: Literal["legacy", "udiff"] = "udiff",
        lot_size_fallback: int = 75,
    ) -> None:
        self._bhavcopy_dir = bhavcopy_dir
        self._bhavcopy_format = bhavcopy_format
        self._lot_size_fallback = lot_size_fallback

    @property
    def source_name(self) -> str:
        return f"nse_bhavcopy_{self._bhavcopy_format}"

    @property
    def is_synthetic(self) -> bool:
        return False

    @property
    def bhavcopy_dir(self) -> Path:
        return self._bhavcopy_dir

    def available_date_range(self, symbol: str = "NIFTY") -> tuple[date, date]:
        raise NotImplementedError(
            "Use data_loading.bhavcopy.BhavcopyLoader for multi-format NSE ingestion."
        )

    def load_eod_chain(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        raise NotImplementedError(
            "Use data_loading.bhavcopy.BhavcopyLoader for multi-format NSE ingestion."
        )
