"""Versioned NSE transaction cost and spread/size slippage engine.

All fee rates and slippage parameters are loaded strictly from ``configs/costs.yaml``
via ``CostConfig`` and resolved dynamically by ``trade_date`` using
``resolve_cost_schedule``. Zero statutory or brokerage rates are hard-coded here.

Hot-path note:
    ``compute_slippage_per_unit_pure``, ``compute_brokerage_pure``,
    ``compute_fill_cost_pure``, and ``compute_fill_costs_batch_pure`` operate purely on
    scalar primitives, validated config schemas, or 1D NumPy arrays with no pandas or
    global state, ready for 1:1 Rust/C++20 porting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from core.contracts.execution import (
    BrokerageMode,
    BrokerageSchedule,
    CostConfig,
    CostScheduleVersion,
    GstComponent,
    OrderSide,
    SlippageSchedule,
)
from core.contracts.market_data import InstrumentType
from ml.evaluation.backtest.config import resolve_cost_schedule


class ExecutionChannel(StrEnum):
    """Execution channel differentiating exchange fills from expiry settlement."""

    MARKET_ORDER = "MARKET_ORDER"
    EXPIRY_SETTLEMENT = "EXPIRY_SETTLEMENT"


@dataclass(frozen=True, slots=True)
class FillCostBreakdown:
    """Itemized execution slippage and statutory/broker charges for one leg fill."""

    contract_symbol: str
    instrument_type: InstrumentType
    side: OrderSide
    execution_channel: ExecutionChannel
    trade_date: date
    quantity_lots: int
    lot_size: int
    quantity_units: int
    reference_price: float
    effective_fill_price: float
    turnover_inr: float
    slippage_per_unit_inr: float
    slippage_inr: float
    brokerage_inr: float
    stt_inr: float
    exchange_txn_inr: float
    sebi_turnover_inr: float
    stamp_duty_inr: float
    gst_inr: float
    total_charges_inr: float
    total_cost_with_slippage_inr: float
    cost_schedule_version: str
    is_placeholder_schedule: bool


def compute_slippage_per_unit_pure(
    *,
    reference_price: float,
    bid_ask_spread: float,
    quantity_lots: int,
    tick_size: float,
    slippage_schedule: SlippageSchedule,
) -> float:
    """Compute spread- and order-size-aware adverse per-unit price slippage.

    Model:
        ``raw = spread_fraction * spread + size_impact_coeff * spread *
        (quantity_lots / reference_liquidity_contracts) ** size_impact_exponent``
        ``slippage = max(raw, min_slippage_ticks * tick_size)``
    """
    if reference_price < 0.0:
        raise ValueError("reference_price must be non-negative.")
    if bid_ask_spread < 0.0:
        raise ValueError("bid_ask_spread must be non-negative.")
    if quantity_lots <= 0:
        raise ValueError("quantity_lots must be positive.")
    if tick_size <= 0.0:
        raise ValueError("tick_size must be positive.")

    impact_ratio = float(quantity_lots) / float(slippage_schedule.reference_liquidity_contracts)
    size_impact = (
        slippage_schedule.size_impact_coeff
        * bid_ask_spread
        * (impact_ratio**slippage_schedule.size_impact_exponent)
    )
    spread_cost = slippage_schedule.spread_fraction * bid_ask_spread
    min_floor = slippage_schedule.min_slippage_ticks * tick_size
    return float(max(spread_cost + size_impact, min_floor))


def compute_brokerage_pure(
    schedule: BrokerageSchedule,
    turnover_inr: float,
) -> float:
    """Compute order-leg brokerage in INR from a validated ``BrokerageSchedule``."""
    if turnover_inr < 0.0:
        raise ValueError("turnover_inr must be non-negative.")

    if schedule.mode == BrokerageMode.FLAT_PER_ORDER:
        raw = schedule.flat_per_order_inr
    elif schedule.mode == BrokerageMode.PCT_OF_TURNOVER:
        raw = turnover_inr * schedule.pct_of_turnover
    else:
        raw = schedule.flat_per_order_inr + turnover_inr * schedule.pct_of_turnover

    return float(min(schedule.max_per_order_inr, max(schedule.min_per_order_inr, raw)))


def _compute_gst_inr(
    *,
    schedule: CostScheduleVersion,
    brokerage_inr: float,
    exchange_txn_inr: float,
    sebi_turnover_inr: float,
) -> float:
    """Compute GST strictly over components enumerated in ``schedule.gst_applicable_components``."""
    gst_base = 0.0
    for component in schedule.gst_applicable_components:
        if component == GstComponent.BROKERAGE:
            gst_base += brokerage_inr
        elif component == GstComponent.EXCHANGE_TXN_CHARGES:
            gst_base += exchange_txn_inr
        elif component == GstComponent.SEBI_TURNOVER_FEE:
            gst_base += sebi_turnover_inr
    return float(gst_base * schedule.gst_rate)


def compute_fill_cost_pure(
    *,
    contract_symbol: str,
    instrument_type: InstrumentType,
    side: OrderSide,
    trade_date: date,
    quantity_lots: int,
    lot_size: int,
    reference_price: float,
    bid_ask_spread: float,
    tick_size: float,
    schedule: CostScheduleVersion,
    execution_channel: ExecutionChannel = ExecutionChannel.MARKET_ORDER,
    is_long_option_exercise: bool = False,
    apply_costs: bool = True,
    apply_slippage: bool = True,
) -> FillCostBreakdown:
    """Compute itemized slippage and transaction charges for a single leg fill.

    All rates are taken exclusively from ``schedule`` (no hard-coded constants).
    If ``execution_channel == EXPIRY_SETTLEMENT``, slippage and exchange order fees
    are zero; for ITM long option exercise (``is_long_option_exercise=True``) when
    ``apply_costs=True``, STT uses ``schedule.options.stt_exercise_intrinsic_rate``.
    """
    if quantity_lots <= 0 or lot_size <= 0:
        raise ValueError("quantity_lots and lot_size must both be positive.")
    if reference_price < 0.0 or bid_ask_spread < 0.0:
        raise ValueError("reference_price and bid_ask_spread must be non-negative.")

    qty_units = quantity_lots * lot_size

    if execution_channel == ExecutionChannel.EXPIRY_SETTLEMENT or not apply_slippage:
        raw_slip_per_unit = 0.0
    else:
        slip_cfg = (
            schedule.options.slippage
            if instrument_type == InstrumentType.OPTIDX
            else schedule.futures.slippage
        )
        raw_slip_per_unit = compute_slippage_per_unit_pure(
            reference_price=reference_price,
            bid_ask_spread=bid_ask_spread,
            quantity_lots=quantity_lots,
            tick_size=tick_size,
            slippage_schedule=slip_cfg,
        )

    if side == OrderSide.BUY:
        effective_fill_price = reference_price + raw_slip_per_unit
    else:
        effective_fill_price = max(0.0, reference_price - raw_slip_per_unit)

    realized_slip_per_unit = abs(effective_fill_price - reference_price)
    slippage_inr = float(realized_slip_per_unit * float(qty_units))
    turnover_inr = float(effective_fill_price * float(qty_units))

    if not apply_costs:
        brokerage_inr = 0.0
        stt_inr = 0.0
        exchange_txn_inr = 0.0
        sebi_turnover_inr = 0.0
        stamp_duty_inr = 0.0
        gst_inr = 0.0
    elif execution_channel == ExecutionChannel.EXPIRY_SETTLEMENT:
        brokerage_inr = 0.0
        exchange_txn_inr = 0.0
        sebi_turnover_inr = 0.0
        stamp_duty_inr = 0.0
        gst_inr = 0.0
        if (
            instrument_type == InstrumentType.OPTIDX
            and is_long_option_exercise
            and turnover_inr > 0.0
        ):
            stt_inr = float(turnover_inr * schedule.options.stt_exercise_intrinsic_rate)
        else:
            stt_inr = 0.0
    elif instrument_type == InstrumentType.OPTIDX:
        opt_rates = schedule.options
        brokerage_inr = compute_brokerage_pure(opt_rates.brokerage, turnover_inr)
        stt_inr = (
            float(turnover_inr * opt_rates.stt_sell_premium_rate)
            if side == OrderSide.SELL
            else 0.0
        )
        exchange_txn_inr = float(turnover_inr * opt_rates.exchange_txn_premium_rate)
        sebi_turnover_inr = float(turnover_inr * opt_rates.sebi_turnover_rate)
        stamp_duty_inr = (
            float(turnover_inr * opt_rates.stamp_duty_buy_premium_rate)
            if side == OrderSide.BUY
            else 0.0
        )
        gst_inr = _compute_gst_inr(
            schedule=schedule,
            brokerage_inr=brokerage_inr,
            exchange_txn_inr=exchange_txn_inr,
            sebi_turnover_inr=sebi_turnover_inr,
        )
    else:
        fut_rates = schedule.futures
        brokerage_inr = compute_brokerage_pure(fut_rates.brokerage, turnover_inr)
        stt_inr = (
            float(turnover_inr * fut_rates.stt_sell_notional_rate)
            if side == OrderSide.SELL
            else 0.0
        )
        exchange_txn_inr = float(turnover_inr * fut_rates.exchange_txn_notional_rate)
        sebi_turnover_inr = float(turnover_inr * fut_rates.sebi_turnover_rate)
        stamp_duty_inr = (
            float(turnover_inr * fut_rates.stamp_duty_buy_notional_rate)
            if side == OrderSide.BUY
            else 0.0
        )
        gst_inr = _compute_gst_inr(
            schedule=schedule,
            brokerage_inr=brokerage_inr,
            exchange_txn_inr=exchange_txn_inr,
            sebi_turnover_inr=sebi_turnover_inr,
        )

    total_charges_inr = float(
        brokerage_inr + stt_inr + exchange_txn_inr + sebi_turnover_inr + stamp_duty_inr + gst_inr
    )
    total_cost_with_slippage_inr = float(total_charges_inr + slippage_inr)

    return FillCostBreakdown(
        contract_symbol=contract_symbol,
        instrument_type=instrument_type,
        side=side,
        execution_channel=execution_channel,
        trade_date=trade_date,
        quantity_lots=quantity_lots,
        lot_size=lot_size,
        quantity_units=qty_units,
        reference_price=float(reference_price),
        effective_fill_price=float(effective_fill_price),
        turnover_inr=turnover_inr,
        slippage_per_unit_inr=float(realized_slip_per_unit),
        slippage_inr=slippage_inr,
        brokerage_inr=brokerage_inr,
        stt_inr=stt_inr,
        exchange_txn_inr=exchange_txn_inr,
        sebi_turnover_inr=sebi_turnover_inr,
        stamp_duty_inr=stamp_duty_inr,
        gst_inr=gst_inr,
        total_charges_inr=total_charges_inr,
        total_cost_with_slippage_inr=total_cost_with_slippage_inr,
        cost_schedule_version=schedule.version,
        is_placeholder_schedule=schedule.is_placeholder,
    )


def compute_fill_costs_for_date(
    *,
    cost_config: CostConfig,
    contract_symbol: str,
    instrument_type: InstrumentType,
    side: OrderSide,
    trade_date: date,
    quantity_lots: int,
    lot_size: int,
    reference_price: float,
    bid_ask_spread: float,
    tick_size: float,
    execution_channel: ExecutionChannel = ExecutionChannel.MARKET_ORDER,
    is_long_option_exercise: bool = False,
    apply_costs: bool = True,
    apply_slippage: bool = True,
) -> FillCostBreakdown:
    """Resolve active effective-dated cost schedule for ``trade_date`` and compute fill costs."""
    schedule = resolve_cost_schedule(cost_config, trade_date)
    return compute_fill_cost_pure(
        contract_symbol=contract_symbol,
        instrument_type=instrument_type,
        side=side,
        trade_date=trade_date,
        quantity_lots=quantity_lots,
        lot_size=lot_size,
        reference_price=reference_price,
        bid_ask_spread=bid_ask_spread,
        tick_size=tick_size,
        schedule=schedule,
        execution_channel=execution_channel,
        is_long_option_exercise=is_long_option_exercise,
        apply_costs=apply_costs,
        apply_slippage=apply_slippage,
    )


def compute_fill_costs_batch_pure(
    *,
    is_option_mask: npt.NDArray[np.bool_],
    is_buy_mask: npt.NDArray[np.bool_],
    quantity_lots: npt.NDArray[np.int32],
    lot_size: npt.NDArray[np.int32],
    reference_price: npt.NDArray[np.float64],
    bid_ask_spread: npt.NDArray[np.float64],
    tick_size: float,
    schedule: CostScheduleVersion,
    apply_costs: bool = True,
    apply_slippage: bool = True,
) -> dict[str, npt.NDArray[np.float64]]:
    """Vectorized array-based batch market-order cost computation for FFI parity."""
    n = reference_price.shape[0]
    for arr_name, arr in (
        ("is_option_mask", is_option_mask),
        ("is_buy_mask", is_buy_mask),
        ("quantity_lots", quantity_lots),
        ("lot_size", lot_size),
        ("reference_price", reference_price),
        ("bid_ask_spread", bid_ask_spread),
    ):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"{arr_name} must be 1D with length {n}, got {arr.shape}.")

    effective_fill = np.zeros(n, dtype=np.float64)
    slippage_inr = np.zeros(n, dtype=np.float64)
    brokerage_inr = np.zeros(n, dtype=np.float64)
    stt_inr = np.zeros(n, dtype=np.float64)
    exchange_txn_inr = np.zeros(n, dtype=np.float64)
    sebi_inr = np.zeros(n, dtype=np.float64)
    stamp_inr = np.zeros(n, dtype=np.float64)
    gst_inr = np.zeros(n, dtype=np.float64)
    total_charges_inr = np.zeros(n, dtype=np.float64)

    for i in range(n):
        bd = compute_fill_cost_pure(
            contract_symbol=f"ROW_{i}",
            instrument_type=InstrumentType.OPTIDX if is_option_mask[i] else InstrumentType.FUTIDX,
            side=OrderSide.BUY if is_buy_mask[i] else OrderSide.SELL,
            trade_date=schedule.effective_from,
            quantity_lots=int(quantity_lots[i]),
            lot_size=int(lot_size[i]),
            reference_price=float(reference_price[i]),
            bid_ask_spread=float(bid_ask_spread[i]),
            tick_size=tick_size,
            schedule=schedule,
            execution_channel=ExecutionChannel.MARKET_ORDER,
            apply_costs=apply_costs,
            apply_slippage=apply_slippage,
        )
        effective_fill[i] = bd.effective_fill_price
        slippage_inr[i] = bd.slippage_inr
        brokerage_inr[i] = bd.brokerage_inr
        stt_inr[i] = bd.stt_inr
        exchange_txn_inr[i] = bd.exchange_txn_inr
        sebi_inr[i] = bd.sebi_turnover_inr
        stamp_inr[i] = bd.stamp_duty_inr
        gst_inr[i] = bd.gst_inr
        total_charges_inr[i] = bd.total_charges_inr

    return {
        "effective_fill_price": effective_fill,
        "slippage_inr": slippage_inr,
        "brokerage_inr": brokerage_inr,
        "stt_inr": stt_inr,
        "exchange_txn_inr": exchange_txn_inr,
        "sebi_turnover_inr": sebi_inr,
        "stamp_duty_inr": stamp_inr,
        "gst_inr": gst_inr,
        "total_charges_inr": total_charges_inr,
        "total_cost_with_slippage_inr": total_charges_inr + slippage_inr,
    }
