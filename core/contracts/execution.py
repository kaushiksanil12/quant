"""Shared execution, risk, order routing, & versioned transaction cost contracts."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from typing import Protocol

import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.contracts.config_base import is_date_in_effective_window
from core.contracts.market_data import InstrumentType, OptionType


class BrokerageMode(StrEnum):
    """Supported brokerage calculation modes."""

    FLAT_PER_ORDER = "FLAT_PER_ORDER"
    PCT_OF_TURNOVER = "PCT_OF_TURNOVER"
    HYBRID = "HYBRID"


class GstComponent(StrEnum):
    """Cost components eligible for GST application."""

    BROKERAGE = "brokerage"
    EXCHANGE_TXN_CHARGES = "exchange_txn_charges"
    SEBI_TURNOVER_FEE = "sebi_turnover_fee"


class BrokerageSchedule(BaseModel):
    """Brokerage fee parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: BrokerageMode
    flat_per_order_inr: float = Field(ge=0.0)
    pct_of_turnover: float = Field(ge=0.0, le=0.1)
    min_per_order_inr: float = Field(ge=0.0)
    max_per_order_inr: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_min_max(self) -> BrokerageSchedule:
        if self.max_per_order_inr < self.min_per_order_inr:
            raise ValueError("max_per_order_inr must be >= min_per_order_inr.")
        return self


class SlippageSchedule(BaseModel):
    """Spread- and order-size-aware slippage parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spread_fraction: float = Field(ge=0.0, le=2.0)
    size_impact_coeff: float = Field(ge=0.0, le=10.0)
    size_impact_exponent: float = Field(ge=0.0, le=2.0)
    reference_liquidity_contracts: float = Field(gt=0.0)
    min_slippage_ticks: float = Field(ge=0.0)


class OptionsCostRates(BaseModel):
    """Statutory, exchange, brokerage, and slippage parameters for index options."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stt_sell_premium_rate: float = Field(ge=0.0, le=0.1)
    stt_exercise_intrinsic_rate: float = Field(ge=0.0, le=0.1)
    exchange_txn_premium_rate: float = Field(ge=0.0, le=0.1)
    sebi_turnover_rate: float = Field(ge=0.0, le=0.1)
    stamp_duty_buy_premium_rate: float = Field(ge=0.0, le=0.1)
    brokerage: BrokerageSchedule
    slippage: SlippageSchedule


class FuturesCostRates(BaseModel):
    """Statutory, exchange, brokerage, and slippage parameters for index futures."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stt_sell_notional_rate: float = Field(ge=0.0, le=0.1)
    exchange_txn_notional_rate: float = Field(ge=0.0, le=0.1)
    sebi_turnover_rate: float = Field(ge=0.0, le=0.1)
    stamp_duty_buy_notional_rate: float = Field(ge=0.0, le=0.1)
    brokerage: BrokerageSchedule
    slippage: SlippageSchedule


class CostScheduleVersion(BaseModel):
    """Single effective-dated cost and slippage schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    effective_from: date
    effective_to: date | None = None
    is_placeholder: bool = True
    notes: str = Field(min_length=1)
    gst_rate: float = Field(ge=0.0, le=1.0)
    gst_applicable_components: tuple[GstComponent, ...] = Field(min_length=1)
    options: OptionsCostRates
    futures: FuturesCostRates

    @model_validator(mode="after")
    def _validate_dates_and_components(self) -> CostScheduleVersion:
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise ValueError("effective_to must be >= effective_from.")
        if len(set(self.gst_applicable_components)) != len(self.gst_applicable_components):
            raise ValueError("gst_applicable_components must not contain duplicate entries.")
        return self

    def applies_on(self, as_of_date: date) -> bool:
        """Return True if this cost schedule is active on ``as_of_date``."""
        return is_date_in_effective_window(as_of_date, self.effective_from, self.effective_to)


class CostConfig(BaseModel):
    """Versioned transaction cost configuration spanning multiple effective-date regimes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    versions: tuple[CostScheduleVersion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_versions_timeline(self) -> CostConfig:
        seen_names: set[str] = set()
        for v in self.versions:
            if v.version in seen_names:
                raise ValueError(f"Duplicate cost schedule version identifier: {v.version!r}")
            seen_names.add(v.version)

        ordered = sorted(self.versions, key=lambda item: item.effective_from)
        for idx in range(len(ordered) - 1):
            curr = ordered[idx]
            nxt = ordered[idx + 1]
            if curr.effective_to is None:
                raise ValueError(
                    f"Cost schedule {curr.version!r} has effective_to=None before {nxt.version!r}."
                )
            if curr.effective_to >= nxt.effective_from:
                raise ValueError(
                    f"Overlapping effective dates between {curr.version!r} "
                    f"(ends {curr.effective_to}) and {nxt.version!r} (starts {nxt.effective_from})."
                )
        return self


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


def check_margin_pure(
    *,
    required_span_inr: float,
    required_exposure_inr: float,
    available_margin_inr: float,
    max_utilization_pct: float,
    margin_buffer_inr: float = 0.0,
) -> MarginEvaluationResult:
    """Pure, stateless margin sufficiency check over scalar primitives."""
    if required_span_inr < 0.0 or required_exposure_inr < 0.0:
        raise ValueError("Required SPAN and exposure margins must be non-negative.")
    if available_margin_inr < 0.0:
        raise ValueError("available_margin_inr must be non-negative.")
    if not (0.0 < max_utilization_pct <= 1.0):
        raise ValueError("max_utilization_pct must be in (0, 1].")

    total_required = required_span_inr + required_exposure_inr
    usable_margin = max(0.0, available_margin_inr - margin_buffer_inr) * max_utilization_pct

    if available_margin_inr == 0.0:
        utilization = float("inf") if total_required > 0.0 else 0.0
    else:
        utilization = total_required / available_margin_inr

    if total_required > usable_margin:
        return MarginEvaluationResult(
            approved=False,
            required_span_inr=required_span_inr,
            required_exposure_inr=required_exposure_inr,
            total_required_margin_inr=total_required,
            available_margin_inr=available_margin_inr,
            utilization_ratio=utilization if utilization != float("inf") else 999.0,
            rejection_reason=(
                f"Required margin INR {total_required:,.2f} exceeds usable margin "
                f"INR {usable_margin:,.2f}."
            ),
        )

    return MarginEvaluationResult(
        approved=True,
        required_span_inr=required_span_inr,
        required_exposure_inr=required_exposure_inr,
        total_required_margin_inr=total_required,
        available_margin_inr=available_margin_inr,
        utilization_ratio=utilization,
        rejection_reason=None,
    )


class OrderRouter(Protocol):
    """Protocol for stateless order-intent validation and routing."""

    def route_intent(
        self,
        intent: OrderIntent,
        *,
        required_span_inr: float,
        required_exposure_inr: float,
        max_utilization_pct: float,
        margin_buffer_inr: float,
    ) -> RoutingDecision:
        """Evaluate margin and return a deterministic routing decision."""
        ...


def route_order_intent_pure(
    intent: OrderIntent,
    *,
    required_span_inr: float,
    required_exposure_inr: float,
    max_utilization_pct: float,
    margin_buffer_inr: float = 0.0,
) -> RoutingDecision:
    """Pure reference order-routing function over validated ``OrderIntent`` schemas."""
    margin_eval = check_margin_pure(
        required_span_inr=required_span_inr,
        required_exposure_inr=required_exposure_inr,
        available_margin_inr=intent.available_margin_inr,
        max_utilization_pct=max_utilization_pct,
        margin_buffer_inr=margin_buffer_inr,
    )
    if not margin_eval.approved:
        return RoutingDecision(
            intent_id=intent.intent_id,
            accepted=False,
            margin_check=margin_eval,
            routed_leg_ids=(),
            status_message=margin_eval.rejection_reason or "Rejected by margin check.",
        )

    return RoutingDecision(
        intent_id=intent.intent_id,
        accepted=True,
        margin_check=margin_eval,
        routed_leg_ids=tuple(leg.leg_id for leg in intent.legs),
        status_message=f"Routed {len(intent.legs)} leg(s) for {intent.purpose.value}.",
    )
