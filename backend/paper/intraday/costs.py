"""Step 1: Dual-mode 2026 statutory cost calculator and L8 5x5 book helpers.

Strictly paper-mode research utilities. Never imports or calls broker order APIs.
Reads the 2026-04-01 statutory cost regime (v3-placeholder-regime-c) defaults:
  - STT: 0.15% on option sell premium
  - Exchange txn: 0.04% per side (placeholder)
  - SEBI fee: 0.0001% per side (placeholder)
  - Stamp duty: 0.003% on buy premium (placeholder)
  - GST: 18% on brokerage + exchange txn + SEBI fee
  - Dual brokerage logging: ₹0/order (Neo Trade API regular MIS/NRML)
    and ₹20/order (stress benchmark).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

NIFTY_LOT_SIZE: int = 65
DEFAULT_BASELINE_SPREAD_PTS: float = 0.25  # ₹16.25 per 65-qty lot


@dataclass(frozen=True, slots=True)
class StatutoryCostRates:
    """Option statutory cost rates matching v3-placeholder-regime-c (eff. 2026-04-01)."""

    stt_sell_premium_rate: float = 0.0015
    exchange_txn_rate: float = 0.0004
    sebi_turnover_rate: float = 0.000001
    stamp_duty_buy_rate: float = 0.00003
    gst_rate: float = 0.18


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Itemized round-trip cost breakdown for a single option trade."""

    brokerage_per_order_inr: float
    brokerage_inr: float
    stt_inr: float
    exchange_txn_inr: float
    sebi_inr: float
    stamp_duty_inr: float
    gst_inr: float
    statutory_and_brokerage_inr: float
    spread_inr: float
    total_inr: float
    breakeven_pts: float


@dataclass(frozen=True, slots=True)
class DualCostResult:
    """Simultaneous ₹0/order API and ₹20/order stress cost breakdowns."""

    api_zero_brokerage: CostBreakdown
    stress_20_brokerage: CostBreakdown


@dataclass(frozen=True, slots=True)
class DepthLevel:
    """Single level in a Kotak Neo Level-8 5x5 order book."""

    price: float
    qty: int


@dataclass(frozen=True, slots=True)
class BookFillEstimate:
    """Result of walking a 5x5 L8 order book for a target quantity."""

    filled_qty: int
    unfilled_qty: int
    vwap_price: float
    best_price: float
    slippage_pts: float
    book_pressure: float


def compute_option_round_trip_cost(
    buy_price: float,
    sell_price: float,
    qty: int = NIFTY_LOT_SIZE,
    brokerage_per_order_inr: float = 0.0,
    spread_pts: float = DEFAULT_BASELINE_SPREAD_PTS,
    rates: StatutoryCostRates = StatutoryCostRates(),
) -> CostBreakdown:
    """Compute exact round-trip statutory, brokerage, and spread cost in INR."""
    if buy_price <= 0 or sell_price <= 0 or qty <= 0:
        raise ValueError("buy_price, sell_price, and qty must be positive.")
    if spread_pts < 0 or brokerage_per_order_inr < 0:
        raise ValueError("spread_pts and brokerage_per_order_inr must be non-negative.")

    buy_notional = buy_price * qty
    sell_notional = sell_price * qty
    total_notional = buy_notional + sell_notional

    brokerage = 2.0 * brokerage_per_order_inr
    stt = sell_notional * rates.stt_sell_premium_rate
    exch_txn = total_notional * rates.exchange_txn_rate
    sebi = total_notional * rates.sebi_turnover_rate
    stamp = buy_notional * rates.stamp_duty_buy_rate
    gst = rates.gst_rate * (brokerage + exch_txn + sebi)

    statutory_and_brok = brokerage + stt + exch_txn + sebi + stamp + gst
    spread_inr = spread_pts * qty
    total = statutory_and_brok + spread_inr

    return CostBreakdown(
        brokerage_per_order_inr=brokerage_per_order_inr,
        brokerage_inr=round(brokerage, 4),
        stt_inr=round(stt, 4),
        exchange_txn_inr=round(exch_txn, 4),
        sebi_inr=round(sebi, 4),
        stamp_duty_inr=round(stamp, 4),
        gst_inr=round(gst, 4),
        statutory_and_brokerage_inr=round(statutory_and_brok, 4),
        spread_inr=round(spread_inr, 4),
        total_inr=round(total, 4),
        breakeven_pts=round(total / qty, 6),
    )


def compute_dual_round_trip_cost(
    buy_price: float,
    sell_price: float,
    qty: int = NIFTY_LOT_SIZE,
    spread_pts: float = DEFAULT_BASELINE_SPREAD_PTS,
    rates: StatutoryCostRates = StatutoryCostRates(),
) -> DualCostResult:
    """Compute both ₹0/order API and ₹20/order stress round-trip costs."""
    return DualCostResult(
        api_zero_brokerage=compute_option_round_trip_cost(
            buy_price=buy_price,
            sell_price=sell_price,
            qty=qty,
            brokerage_per_order_inr=0.0,
            spread_pts=spread_pts,
            rates=rates,
        ),
        stress_20_brokerage=compute_option_round_trip_cost(
            buy_price=buy_price,
            sell_price=sell_price,
            qty=qty,
            brokerage_per_order_inr=20.0,
            spread_pts=spread_pts,
            rates=rates,
        ),
    )


def compute_book_pressure(
    bids: Sequence[DepthLevel],
    asks: Sequence[DepthLevel],
) -> float:
    """Compute L8 book pressure: (sum(V_bid) - sum(V_ask)) / (sum(V_bid) + sum(V_ask))."""
    bid_vol = sum(max(level.qty, 0) for level in bids)
    ask_vol = sum(max(level.qty, 0) for level in asks)
    denom = bid_vol + ask_vol
    if denom == 0:
        return 0.0
    return (bid_vol - ask_vol) / denom


def compute_order_flow_imbalance(
    prev_bids: Sequence[DepthLevel],
    prev_asks: Sequence[DepthLevel],
    curr_bids: Sequence[DepthLevel],
    curr_asks: Sequence[DepthLevel],
    levels: int = 3,
) -> float:
    """Compute simplified multi-level Order Flow Imbalance (OFI) across top L8 levels."""
    n = min(levels, len(prev_bids), len(prev_asks), len(curr_bids), len(curr_asks))
    ofi = 0.0
    for i in range(n):
        pb, cb = prev_bids[i], curr_bids[i]
        pa, ca = prev_asks[i], curr_asks[i]
        if cb.price > pb.price:
            bid_flow = float(cb.qty)
        elif cb.price == pb.price:
            bid_flow = float(cb.qty - pb.qty)
        else:
            bid_flow = -float(pb.qty)

        if ca.price < pa.price:
            ask_flow = float(ca.qty)
        elif ca.price == pa.price:
            ask_flow = float(ca.qty - pa.qty)
        else:
            ask_flow = -float(pa.qty)

        ofi += bid_flow - ask_flow
    return ofi


def walk_l8_book(
    side_levels: Sequence[DepthLevel],
    target_qty: int,
    opposing_levels: Sequence[DepthLevel] = (),
) -> BookFillEstimate:
    """Walk the L8 5x5 book levels for a buy (ask side) or sell (bid side) fill."""
    if target_qty <= 0:
        raise ValueError("target_qty must be positive.")
    valid = [lvl for lvl in side_levels if lvl.qty > 0 and lvl.price > 0 and isfinite(lvl.price)]
    if not valid:
        return BookFillEstimate(
            filled_qty=0,
            unfilled_qty=target_qty,
            vwap_price=0.0,
            best_price=0.0,
            slippage_pts=0.0,
            book_pressure=0.0,
        )

    best_price = valid[0].price
    remaining = target_qty
    cost = 0.0
    filled = 0
    for lvl in valid:
        take = min(remaining, lvl.qty)
        cost += take * lvl.price
        filled += take
        remaining -= take
        if remaining == 0:
            break

    vwap = cost / filled if filled > 0 else 0.0
    slippage = abs(vwap - best_price) if filled > 0 else 0.0
    pressure = compute_book_pressure(opposing_levels, valid) if opposing_levels else 0.0

    return BookFillEstimate(
        filled_qty=filled,
        unfilled_qty=remaining,
        vwap_price=round(vwap, 4),
        best_price=best_price,
        slippage_pts=round(slippage, 4),
        book_pressure=round(pressure, 6),
    )
