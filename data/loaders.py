"""Abstract market data loader interface, Parquet/DuckDB helpers, and concrete loaders."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import polars as pl

from configs.schemas import StrategyConfig
from data.schemas import (
    DERIVATIVE_TICK_POLARS_SCHEMA,
    NON_NULLABLE_TICK_COLUMNS,
    validate_tick_batch_arrays,
)
from data.synthetic import SyntheticNiftyGenerator

logger = logging.getLogger(__name__)


class DataSchemaError(ValueError):
    """Raised when loaded market data fails Arrow/Polars schema or invariant validation."""


def validate_eod_chain_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Validate column names, dtypes, non-null guarantees, and array invariants on an EOD frame."""
    expected_cols = list(DERIVATIVE_TICK_POLARS_SCHEMA.keys())
    if df.columns != expected_cols:
        raise DataSchemaError(
            f"Column mismatch in EOD chain DataFrame. Expected {expected_cols}, got {df.columns}."
        )

    for col_name, expected_dtype in DERIVATIVE_TICK_POLARS_SCHEMA.items():
        actual_dtype = df.schema[col_name]
        if actual_dtype != expected_dtype:
            raise DataSchemaError(
                f"Dtype mismatch on column {col_name!r}: "
                f"expected {expected_dtype}, got {actual_dtype}."
            )

    for col_name in NON_NULLABLE_TICK_COLUMNS:
        null_count = df.get_column(col_name).null_count()
        if null_count > 0:
            raise DataSchemaError(
                f"Non-nullable column {col_name!r} contains {null_count} null value(s)."
            )

    if df.height > 0:
        is_opt = (df.get_column("instrument_type") == "OPTIDX").to_numpy()
        strikes = df.get_column("strike_price").fill_null(0.0).to_numpy()
        ok, errors = validate_tick_batch_arrays(
            open_px=df.get_column("open").to_numpy(),
            high_px=df.get_column("high").to_numpy(),
            low_px=df.get_column("low").to_numpy(),
            close_px=df.get_column("close").to_numpy(),
            settle_px=df.get_column("settle_price").to_numpy(),
            bid_px=df.get_column("bid").to_numpy(),
            ask_px=df.get_column("ask").to_numpy(),
            strike_px=strikes,
            is_option_mask=is_opt,
            lot_size=df.get_column("lot_size").to_numpy(),
            dte=df.get_column("dte").to_numpy(),
            underlying_spot=df.get_column("underlying_spot").to_numpy(),
        )
        if not ok:
            raise DataSchemaError(f"EOD tick invariant failure: {'; '.join(errors)}")

    return df


def write_eod_chain_parquet(df: pl.DataFrame, path: Path) -> Path:
    """Validate and persist an EOD derivative chain DataFrame to ZSTD-compressed Parquet."""
    validated = validate_eod_chain_frame(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated.write_parquet(path, compression="zstd", use_pyarrow=True)
    logger.info("Wrote %d EOD chain rows to %s", validated.height, path)
    return path


def read_eod_chain_parquet(path: Path) -> pl.DataFrame:
    """Read an EOD derivative chain Parquet file into a validated Polars DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    df = pl.read_parquet(path).cast(DERIVATIVE_TICK_POLARS_SCHEMA)
    return validate_eod_chain_frame(df)


def query_eod_chain_duckdb(
    source: Path | str | pl.DataFrame,
    sql: str,
    *,
    table_name: str = "eod_chain",
) -> pl.DataFrame:
    """Execute an ad-hoc DuckDB SQL query over a Polars DataFrame or Parquet source.

    Returns a Polars DataFrame directly without intermediate pandas conversion.
    """
    conn = duckdb.connect(":memory:")
    try:
        if isinstance(source, pl.DataFrame):
            conn.register(table_name, source.to_arrow())
        else:
            parquet_path = str(source).replace("'", "''")
            conn.execute(
                f"CREATE OR REPLACE VIEW {table_name} AS "
                f"SELECT * FROM read_parquet('{parquet_path}')"
            )
        arrow_result = conn.sql(sql).to_arrow_table()
        result_df = pl.from_arrow(arrow_result)
        if not isinstance(result_df, pl.DataFrame):
            raise TypeError("Expected Polars DataFrame from DuckDB Arrow output.")
        return result_df
    finally:
        conn.close()


class MarketDataLoader(ABC):
    """Abstract interface for NSE EOD options/futures market data sources.

    Downstream research, pricing, and backtest modules depend solely on this
    abstraction, enabling seamless swapping between ``SyntheticDataLoader`` and
    ``NSEBhavcopyLoader``.
    """

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable identifier of the underlying data source."""

    @property
    @abstractmethod
    def is_synthetic(self) -> bool:
        """Return True if data comes from a synthetic generator rather than real exchange logs."""

    @abstractmethod
    def available_date_range(self, symbol: str = "NIFTY") -> tuple[date, date]:
        """Return the inclusive ``(min_date, max_date)`` available for ``symbol``."""

    @abstractmethod
    def load_eod_chain(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        """Load validated EOD futures and options bars over ``[start_date, end_date]``."""

    def load_spot_series(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        """Extract unique daily underlying spot closes over ``[start_date, end_date]``."""
        chain = self.load_eod_chain(start_date=start_date, end_date=end_date, symbol=symbol)
        return (
            chain.select(["trade_date", "symbol", "underlying_spot"])
            .unique(subset=["trade_date", "symbol"])
            .sort("trade_date")
        )


class SyntheticDataLoader(MarketDataLoader):
    """Synthetic EOD chain loader backed by ``SyntheticNiftyGenerator``.

    WARNING:
        Emits ``SyntheticDataWarning`` whenever data is loaded. Synthetic output is
        strictly for pipeline validation and demonstrates no real market edge.
    """

    def __init__(
        self,
        config: StrategyConfig,
        *,
        start_date: date = date(2023, 1, 2),
        holidays: frozenset[date] = frozenset(),
    ) -> None:
        self._config = config
        self._generator = SyntheticNiftyGenerator(
            config,
            start_date=start_date,
            holidays=holidays,
        )

    @property
    def source_name(self) -> str:
        return "synthetic_nifty_generator"

    @property
    def is_synthetic(self) -> bool:
        return True

    def available_date_range(self, symbol: str = "NIFTY") -> tuple[date, date]:
        if symbol.upper() != self._config.universe.symbol.upper():
            raise ValueError(
                f"Configured synthetic symbol is {self._config.universe.symbol!r}, got {symbol!r}."
            )
        days = self._generator.trading_days
        return days[0], days[-1]

    def load_eod_chain(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        if end_date < start_date:
            raise ValueError("end_date must be >= start_date.")
        if symbol.upper() != self._config.universe.symbol.upper():
            raise ValueError(
                f"Configured synthetic symbol is {self._config.universe.symbol!r}, got {symbol!r}."
            )
        df = self._generator.generate(start_date=start_date, end_date=end_date, emit_warning=True)
        return validate_eod_chain_frame(df)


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
    """Interface stub for real NSE F&O Bhavcopy CSV/ZIP ingestion (future pass).

    Supports configuring either legacy NSE F&O bhavcopy schema (``legacy``) or
    SEBI/NSE UDiFF harmonized bhavcopy schema (``udiff``).
    """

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
            "NSEBhavcopyLoader is an interface stub in Pass 1. Provide historical NSE "
            "bhavcopy files and implement CSV/ZIP mapping to DERIVATIVE_TICK_POLARS_SCHEMA."
        )

    def load_eod_chain(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        raise NotImplementedError(
            "NSEBhavcopyLoader is an interface stub in Pass 1. Provide historical NSE "
            "bhavcopy files and implement CSV/ZIP mapping to DERIVATIVE_TICK_POLARS_SCHEMA."
        )
