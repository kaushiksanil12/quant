"""Shared market-data contracts: tick schemas, reference DTOs, Parquet I/O, & loader ports."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.contracts.config_base import is_date_in_effective_window

logger = logging.getLogger(__name__)

SYNTHETIC_DATA_WARNING_MESSAGE = (
    "SYNTHETIC DATA WARNING: Generated EOD NIFTY options/futures data is purely synthetic. "
    "Results on synthetic data demonstrate pipeline mechanics only and are NOT evidence of edge."
)


class SyntheticDataWarning(UserWarning):
    """Runtime warning emitted whenever synthetic market data is generated or loaded."""


class DataSchemaError(ValueError):
    """Raised when loaded market data fails Arrow/Polars schema or invariant validation."""


class InstrumentType(StrEnum):
    """NSE equity derivative instrument classifications."""

    FUTIDX = "FUTIDX"
    OPTIDX = "OPTIDX"


class OptionType(StrEnum):
    """European/American option right (NSE index options are European: CE/PE)."""

    CE = "CE"
    PE = "PE"


class ExpiryType(StrEnum):
    """Contract expiry cadence."""

    WEEKLY = "WEEKLY"
    MONTHLY = "MONTHLY"


class HolidayShiftRule(StrEnum):
    """Exchange rule when a nominal expiry date falls on a holiday or weekend."""

    PREVIOUS_TRADING_DAY = "PREVIOUS_TRADING_DAY"


class ReferenceLookupError(ValueError):
    """Raised when no valid point-in-time reference rule covers a trade date."""


@dataclass(frozen=True, slots=True)
class LotSizeRuleRow:
    """Effective-dated contract multiplier rule, optionally scoped by expiry series."""

    symbol: str
    effective_from: date
    effective_to: date | None
    lot_size: int
    is_placeholder: bool
    source_note: str
    expiry_from: date | None = None
    expiry_to: date | None = None

    def applies_on(self, symbol: str, as_of_date: date) -> bool:
        if symbol.upper() != self.symbol:
            return False
        return is_date_in_effective_window(as_of_date, self.effective_from, self.effective_to)

    def applies_to_contract(self, symbol: str, trade_date: date, expiry_date: date) -> bool:
        if not self.applies_on(symbol, trade_date):
            return False
        if self.expiry_from is not None and expiry_date < self.expiry_from:
            return False
        return not (self.expiry_to is not None and expiry_date > self.expiry_to)


@dataclass(frozen=True, slots=True)
class ExpiryRuleRow:
    """Effective-dated weekly/monthly expiry weekday and holiday shift policy."""

    symbol: str
    effective_from: date
    effective_to: date | None
    weekly_expiry_weekday: int
    monthly_expiry_weekday: int
    holiday_shift_rule: HolidayShiftRule
    is_placeholder: bool
    source_note: str

    def applies_on(self, symbol: str, as_of_date: date) -> bool:
        if symbol.upper() != self.symbol:
            return False
        return is_date_in_effective_window(as_of_date, self.effective_from, self.effective_to)


@dataclass(frozen=True, slots=True)
class HolidayRow:
    """Exchange clearing/trading holiday entry."""

    holiday_date: date
    holiday_name: str
    segment: str
    is_placeholder: bool
    source_note: str


@dataclass(frozen=True, slots=True)
class RiskFreeRateRow:
    """Effective-dated annualized risk-free rate entry (T-bill / MIBOR)."""

    effective_from: date
    effective_to: date | None
    annualized_rate: float
    rate_benchmark: str
    is_placeholder: bool
    source_note: str

    def applies_on(self, as_of_date: date) -> bool:
        return is_date_in_effective_window(as_of_date, self.effective_from, self.effective_to)


@dataclass(frozen=True, slots=True)
class ReferenceTables:
    """Validated bundle of point-in-time exchange reference schedules."""

    lot_sizes: tuple[LotSizeRuleRow, ...]
    expiry_rules: tuple[ExpiryRuleRow, ...]
    holidays: frozenset[date]
    holiday_rows: tuple[HolidayRow, ...]
    risk_free_rates: tuple[RiskFreeRateRow, ...]
    has_placeholders: bool

    def resolve_risk_free_rate_on_date(self, as_of_date: date) -> float:
        """Resolve annualized risk-free rate active on ``as_of_date``."""
        matches = [row for row in self.risk_free_rates if row.applies_on(as_of_date)]
        if not matches:
            raise ReferenceLookupError(
                f"No risk-free rate entry covers trade_date={as_of_date.isoformat()}."
            )
        if len(matches) > 1:
            raise ReferenceLookupError(
                f"Multiple risk-free rate entries match {as_of_date.isoformat()}."
            )
        return matches[0].annualized_rate


class DerivativeTick(BaseModel):
    """Validated EOD bar record for a single NSE index futures or options contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_date: date
    symbol: str = Field(min_length=1, max_length=16)
    contract_symbol: str = Field(min_length=1, max_length=64)
    instrument_type: InstrumentType
    expiry_date: date
    expiry_type: ExpiryType
    dte: int = Field(ge=0)
    strike_price: float | None = None
    option_type: OptionType | None = None
    open: float = Field(ge=0.0)
    high: float = Field(ge=0.0)
    low: float = Field(ge=0.0)
    close: float = Field(ge=0.0)
    settle_price: float = Field(ge=0.0)
    bid: float = Field(ge=0.0)
    ask: float = Field(ge=0.0)
    volume_contracts: int = Field(ge=0)
    open_interest_contracts: int = Field(ge=0)
    oi_change_contracts: int
    lot_size: int = Field(gt=0)
    turnover_inr: float = Field(ge=0.0)
    underlying_spot: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_invariants(self) -> DerivativeTick:
        if self.expiry_date < self.trade_date:
            raise ValueError("expiry_date must be >= trade_date.")
        expected_dte = (self.expiry_date - self.trade_date).days
        if self.dte != expected_dte:
            raise ValueError(
                f"dte ({self.dte}) must equal (expiry_date - trade_date).days ({expected_dte})."
            )

        if self.instrument_type == InstrumentType.OPTIDX:
            if self.strike_price is None or self.strike_price <= 0.0:
                raise ValueError("OPTIDX contracts must specify a positive strike_price.")
            if self.option_type is None:
                raise ValueError("OPTIDX contracts must specify option_type ('CE' or 'PE').")
        else:
            if self.strike_price is not None:
                raise ValueError("FUTIDX contracts must have strike_price=None.")
            if self.option_type is not None:
                raise ValueError("FUTIDX contracts must have option_type=None.")

        if self.low > min(self.open, self.close):
            raise ValueError("low must be <= min(open, close).")
        if self.high < max(self.open, self.close):
            raise ValueError("high must be >= max(open, close).")
        if self.high < self.low:
            raise ValueError("high must be >= low.")
        if self.ask < self.bid:
            raise ValueError("ask must be >= bid.")
        return self


DERIVATIVE_TICK_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("contract_symbol", pa.string(), nullable=False),
        pa.field("instrument_type", pa.string(), nullable=False),
        pa.field("expiry_date", pa.date32(), nullable=False),
        pa.field("expiry_type", pa.string(), nullable=False),
        pa.field("dte", pa.int32(), nullable=False),
        pa.field("strike_price", pa.float64(), nullable=True),
        pa.field("option_type", pa.string(), nullable=True),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("settle_price", pa.float64(), nullable=False),
        pa.field("bid", pa.float64(), nullable=False),
        pa.field("ask", pa.float64(), nullable=False),
        pa.field("volume_contracts", pa.int64(), nullable=False),
        pa.field("open_interest_contracts", pa.int64(), nullable=False),
        pa.field("oi_change_contracts", pa.int64(), nullable=False),
        pa.field("lot_size", pa.int32(), nullable=False),
        pa.field("turnover_inr", pa.float64(), nullable=False),
        pa.field("underlying_spot", pa.float64(), nullable=False),
    ]
)

DERIVATIVE_TICK_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "trade_date": pl.Date(),
        "symbol": pl.String(),
        "contract_symbol": pl.String(),
        "instrument_type": pl.String(),
        "expiry_date": pl.Date(),
        "expiry_type": pl.String(),
        "dte": pl.Int32(),
        "strike_price": pl.Float64(),
        "option_type": pl.String(),
        "open": pl.Float64(),
        "high": pl.Float64(),
        "low": pl.Float64(),
        "close": pl.Float64(),
        "settle_price": pl.Float64(),
        "bid": pl.Float64(),
        "ask": pl.Float64(),
        "volume_contracts": pl.Int64(),
        "open_interest_contracts": pl.Int64(),
        "oi_change_contracts": pl.Int64(),
        "lot_size": pl.Int32(),
        "turnover_inr": pl.Float64(),
        "underlying_spot": pl.Float64(),
    }
)

NON_NULLABLE_TICK_COLUMNS: tuple[str, ...] = tuple(
    field.name for field in DERIVATIVE_TICK_ARROW_SCHEMA if not field.nullable
)


def parse_tick_record(raw: Mapping[str, Any]) -> DerivativeTick:
    """Pure parser converting a raw mapping into a validated ``DerivativeTick``."""
    normalized = dict(raw)
    if "symbol" in normalized and isinstance(normalized["symbol"], str):
        normalized["symbol"] = normalized["symbol"].strip().upper()
    if "contract_symbol" in normalized and isinstance(normalized["contract_symbol"], str):
        normalized["contract_symbol"] = normalized["contract_symbol"].strip().upper()
    return DerivativeTick.model_validate(normalized)


def validate_tick_batch_arrays(
    *,
    open_px: npt.NDArray[np.float64],
    high_px: npt.NDArray[np.float64],
    low_px: npt.NDArray[np.float64],
    close_px: npt.NDArray[np.float64],
    settle_px: npt.NDArray[np.float64],
    bid_px: npt.NDArray[np.float64],
    ask_px: npt.NDArray[np.float64],
    strike_px: npt.NDArray[np.float64],
    is_option_mask: npt.NDArray[np.bool_],
    lot_size: npt.NDArray[np.int32],
    dte: npt.NDArray[np.int32],
    underlying_spot: npt.NDArray[np.float64],
) -> tuple[bool, tuple[str, ...]]:
    """Pure vectorized array validation for EOD derivative tick batches."""
    errors: list[str] = []
    n = close_px.shape[0]
    arrays_1d: tuple[tuple[str, npt.NDArray[Any]], ...] = (
        ("open_px", open_px),
        ("high_px", high_px),
        ("low_px", low_px),
        ("close_px", close_px),
        ("settle_px", settle_px),
        ("bid_px", bid_px),
        ("ask_px", ask_px),
        ("strike_px", strike_px),
        ("is_option_mask", is_option_mask),
        ("lot_size", lot_size),
        ("dte", dte),
        ("underlying_spot", underlying_spot),
    )
    for name, arr in arrays_1d:
        if arr.ndim != 1 or arr.shape[0] != n:
            errors.append(f"{name} must be 1D with length {n}, got shape {arr.shape}.")
            return False, tuple(errors)

    if n == 0:
        return True, ()

    non_strike_floats = (
        open_px,
        high_px,
        low_px,
        close_px,
        settle_px,
        bid_px,
        ask_px,
        underlying_spot,
    )
    if any(not np.all(np.isfinite(arr)) for arr in non_strike_floats):
        errors.append("Non-finite floating-point value detected in price/spot arrays.")
    if (
        np.any(open_px < 0.0)
        or np.any(low_px < 0.0)
        or np.any(close_px < 0.0)
        or np.any(settle_px < 0.0)
    ):
        errors.append("Negative OHLC/settlement price detected.")
    if np.any(bid_px < 0.0) or np.any(ask_px < bid_px):
        errors.append("Invalid bid/ask quote (bid < 0 or ask < bid).")
    if np.any(low_px > np.minimum(open_px, close_px)) or np.any(
        high_px < np.maximum(open_px, close_px)
    ):
        errors.append(
            "OHLC consistency violated (low <= min(open, close) and high >= max(open, close))."
        )
    if np.any(underlying_spot <= 0.0):
        errors.append("Non-positive underlying_spot detected.")
    if np.any(lot_size <= 0):
        errors.append("Non-positive lot_size detected.")
    if np.any(dte < 0):
        errors.append("Negative dte detected.")

    if np.any(is_option_mask):
        opt_strikes = strike_px[is_option_mask]
        if not np.all(np.isfinite(opt_strikes)) or np.any(opt_strikes <= 0.0):
            errors.append("Option rows must have finite positive strike_price.")

    return len(errors) == 0, tuple(errors)


def ticks_to_arrow_table(ticks: Sequence[DerivativeTick]) -> pa.Table:
    """Serialize validated ``DerivativeTick`` records to a strongly typed PyArrow Table."""
    rows = [tick.model_dump(mode="python") for tick in ticks]
    for row in rows:
        row["instrument_type"] = row["instrument_type"].value
        row["expiry_type"] = row["expiry_type"].value
        if row["option_type"] is not None:
            row["option_type"] = row["option_type"].value
    return pa.Table.from_pylist(rows, schema=DERIVATIVE_TICK_ARROW_SCHEMA)


def ticks_to_polars(ticks: Sequence[DerivativeTick]) -> pl.DataFrame:
    """Serialize validated ``DerivativeTick`` records to a Polars DataFrame via Arrow."""
    arrow_tbl = ticks_to_arrow_table(ticks)
    df = pl.from_arrow(arrow_tbl)
    if not isinstance(df, pl.DataFrame):
        raise TypeError("Expected pl.DataFrame from Arrow table conversion.")
    return df.cast(DERIVATIVE_TICK_POLARS_SCHEMA)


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
    """Execute an ad-hoc DuckDB SQL query over a Polars DataFrame or Parquet source."""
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
    """Abstract interface for NSE EOD options/futures market data sources."""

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
