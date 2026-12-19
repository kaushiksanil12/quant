"""Market tick schemas (Pydantic v2, PyArrow, Polars) and pure-function tick validators.

Hot-path note:
    ``parse_tick_record`` and ``validate_tick_batch_arrays`` operate purely on plain
    mappings/primitives or contiguous NumPy arrays with zero global state and zero pandas
    dependencies, providing a direct 1:1 signature for future Rust (PyO3) or C++20 porting.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    """Pure parser converting a raw mapping into a validated ``DerivativeTick``.

    Designed as a stateless hot-path candidate suitable for PyO3/C++20 replacement.
    """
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
    """Pure vectorized array validation for EOD derivative tick batches.

    Operates strictly on 1D NumPy arrays with no pandas or global state, mirroring
    the exact interface intended for a future Rust/C++20 FFI implementation.
    """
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
