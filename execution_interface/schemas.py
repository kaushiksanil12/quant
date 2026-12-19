"""Pydantic v2, PyArrow, and Polars schemas for order intents and margin evaluations."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import StrEnum

import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data.schemas import InstrumentType, OptionType


class OrderSide(StrEnum):
    """Order side."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    """Execution order type."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"
    IOC = "IOC"


class TimeInForce(StrEnum):
    """Order time-in-force policy."""

    DAY = "DAY"
    IOC = "IOC"


class OrderPurpose(StrEnum):
    """Strategy lifecycle purpose for a multi-leg or single-leg order intent."""

    STRADDLE_ENTRY = "STRADDLE_ENTRY"
    STRADDLE_EXIT = "STRADDLE_EXIT"
    DELTA_HEDGE = "DELTA_HEDGE"


class OrderLegIntent(BaseModel):
    """Single option or futures leg within an ``OrderIntent``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leg_id: str = Field(min_length=1, max_length=64)
    contract_symbol: str = Field(min_length=1, max_length=64)
    instrument_type: InstrumentType
    expiry_date: date
    strike_price: float | None = None
    option_type: OptionType | None = None
    side: OrderSide
    quantity_lots: int = Field(gt=0)
    lot_size: int = Field(gt=0)
    quantity_units: int = Field(gt=0)
    order_type: OrderType
    limit_price: float | None = Field(default=None, ge=0.0)
    reference_mid_price: float = Field(ge=0.0)
    reference_spread: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_leg_invariants(self) -> OrderLegIntent:
        expected_units = self.quantity_lots * self.lot_size
        if self.quantity_units != expected_units:
            raise ValueError(
                f"quantity_units ({self.quantity_units}) must equal "
                f"quantity_lots * lot_size ({expected_units})."
            )
        if self.instrument_type == InstrumentType.OPTIDX:
            if self.strike_price is None or self.strike_price <= 0.0:
                raise ValueError("OPTIDX leg must specify a positive strike_price.")
            if self.option_type is None:
                raise ValueError("OPTIDX leg must specify option_type.")
        else:
            if self.strike_price is not None or self.option_type is not None:
                raise ValueError("FUTIDX leg must have strike_price=None and option_type=None.")

        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("LIMIT leg must specify limit_price.")
        return self


class OrderIntent(BaseModel):
    """Atomic single- or multi-leg execution intent routed to risk & execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent_id: str = Field(min_length=1, max_length=64)
    signal_id: str = Field(min_length=1, max_length=64)
    trade_date: date
    symbol: str = Field(min_length=1, max_length=16)
    purpose: OrderPurpose
    time_in_force: TimeInForce
    legs: tuple[OrderLegIntent, ...] = Field(min_length=1)
    estimated_margin_inr: float = Field(ge=0.0)
    available_margin_inr: float = Field(ge=0.0)
    max_slippage_bps: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_legs_dates(self) -> OrderIntent:
        for leg in self.legs:
            if leg.expiry_date < self.trade_date:
                raise ValueError(
                    f"Leg {leg.leg_id} expiry_date ({leg.expiry_date}) "
                    f"precedes trade_date ({self.trade_date})."
                )
        return self


class MarginEvaluationResult(BaseModel):
    """Outcome of a pre-trade SPAN + exposure margin check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    required_span_inr: float = Field(ge=0.0)
    required_exposure_inr: float = Field(ge=0.0)
    total_required_margin_inr: float = Field(ge=0.0)
    available_margin_inr: float = Field(ge=0.0)
    utilization_ratio: float = Field(ge=0.0)
    rejection_reason: str | None = None

    @model_validator(mode="after")
    def _validate_margin_sum(self) -> MarginEvaluationResult:
        expected = self.required_span_inr + self.required_exposure_inr
        if abs(self.total_required_margin_inr - expected) > 1e-6:
            raise ValueError("total_required_margin_inr must equal span + exposure.")
        if not self.approved and not self.rejection_reason:
            raise ValueError("Rejected MarginEvaluationResult must include rejection_reason.")
        return self


class RoutingDecision(BaseModel):
    """Stateless routing response returned by an ``OrderRouter`` implementation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent_id: str = Field(min_length=1, max_length=64)
    accepted: bool
    margin_check: MarginEvaluationResult
    routed_leg_ids: tuple[str, ...]
    status_message: str = Field(min_length=1)


ORDER_LEG_INTENT_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("intent_id", pa.string(), nullable=False),
        pa.field("signal_id", pa.string(), nullable=False),
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("purpose", pa.string(), nullable=False),
        pa.field("time_in_force", pa.string(), nullable=False),
        pa.field("leg_id", pa.string(), nullable=False),
        pa.field("contract_symbol", pa.string(), nullable=False),
        pa.field("instrument_type", pa.string(), nullable=False),
        pa.field("expiry_date", pa.date32(), nullable=False),
        pa.field("strike_price", pa.float64(), nullable=True),
        pa.field("option_type", pa.string(), nullable=True),
        pa.field("side", pa.string(), nullable=False),
        pa.field("quantity_lots", pa.int32(), nullable=False),
        pa.field("lot_size", pa.int32(), nullable=False),
        pa.field("quantity_units", pa.int64(), nullable=False),
        pa.field("order_type", pa.string(), nullable=False),
        pa.field("limit_price", pa.float64(), nullable=True),
        pa.field("reference_mid_price", pa.float64(), nullable=False),
        pa.field("reference_spread", pa.float64(), nullable=False),
        pa.field("estimated_margin_inr", pa.float64(), nullable=False),
        pa.field("available_margin_inr", pa.float64(), nullable=False),
        pa.field("max_slippage_bps", pa.float64(), nullable=False),
    ]
)

ORDER_LEG_INTENT_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "intent_id": pl.String(),
        "signal_id": pl.String(),
        "trade_date": pl.Date(),
        "symbol": pl.String(),
        "purpose": pl.String(),
        "time_in_force": pl.String(),
        "leg_id": pl.String(),
        "contract_symbol": pl.String(),
        "instrument_type": pl.String(),
        "expiry_date": pl.Date(),
        "strike_price": pl.Float64(),
        "option_type": pl.String(),
        "side": pl.String(),
        "quantity_lots": pl.Int32(),
        "lot_size": pl.Int32(),
        "quantity_units": pl.Int64(),
        "order_type": pl.String(),
        "limit_price": pl.Float64(),
        "reference_mid_price": pl.Float64(),
        "reference_spread": pl.Float64(),
        "estimated_margin_inr": pl.Float64(),
        "available_margin_inr": pl.Float64(),
        "max_slippage_bps": pl.Float64(),
    }
)


def order_intents_to_arrow_table(intents: Sequence[OrderIntent]) -> pa.Table:
    """Flatten ``OrderIntent`` objects into a leg-level PyArrow Table for persistence/FFI."""
    rows: list[dict[str, object]] = []
    for intent in intents:
        for leg in intent.legs:
            rows.append(
                {
                    "intent_id": intent.intent_id,
                    "signal_id": intent.signal_id,
                    "trade_date": intent.trade_date,
                    "symbol": intent.symbol,
                    "purpose": intent.purpose.value,
                    "time_in_force": intent.time_in_force.value,
                    "leg_id": leg.leg_id,
                    "contract_symbol": leg.contract_symbol,
                    "instrument_type": leg.instrument_type.value,
                    "expiry_date": leg.expiry_date,
                    "strike_price": leg.strike_price,
                    "option_type": leg.option_type.value if leg.option_type is not None else None,
                    "side": leg.side.value,
                    "quantity_lots": leg.quantity_lots,
                    "lot_size": leg.lot_size,
                    "quantity_units": leg.quantity_units,
                    "order_type": leg.order_type.value,
                    "limit_price": leg.limit_price,
                    "reference_mid_price": leg.reference_mid_price,
                    "reference_spread": leg.reference_spread,
                    "estimated_margin_inr": intent.estimated_margin_inr,
                    "available_margin_inr": intent.available_margin_inr,
                    "max_slippage_bps": intent.max_slippage_bps,
                }
            )
    return pa.Table.from_pylist(rows, schema=ORDER_LEG_INTENT_ARROW_SCHEMA)
