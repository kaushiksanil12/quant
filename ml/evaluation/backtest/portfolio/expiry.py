"""Cash settlement at expiry, futures roll/close logic, and NSE holiday expiry rules.

Handles weekly and monthly expiries uniformly for index options (`OPTIDX` settles
in cash at intrinsic value against the final underlying settlement price) and
index futures (`FUTIDX` rolls to the next monthly expiry when options remain open
beyond near-month futures expiry, or cash-settles/closes otherwise).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.market_data import ExpiryType, OptionType
from ml.evaluation.backtest.portfolio.positions import (
    FuturesHedgeLegPosition,
    MultiLegPosition,
    OptionLegPosition,
)

logger = logging.getLogger(__name__)


class FuturesExpiryAction(StrEnum):
    """Lifecycle action for an open ``FUTIDX`` delta-hedge contract."""

    NONE = "NONE"
    CLOSE = "CLOSE"
    ROLL = "ROLL"
    SETTLE = "SETTLE"


@dataclass(frozen=True, slots=True)
class ExpirySettlementLine:
    """Single contract settlement event generated at option or futures expiry."""

    contract_symbol: str
    is_option: bool
    expiry_date: date
    settlement_date: date
    expiry_type: ExpiryType
    signed_lots: int
    lot_size: int
    signed_units: int
    settlement_price: float
    previous_mark_price: float
    was_holiday_delayed: bool


def compute_option_expiry_intrinsic_pure(
    strikes: npt.ArrayLike,
    is_call: npt.ArrayLike,
    final_settlement_price: float,
) -> npt.NDArray[np.float64]:
    """Compute cash-settled European index option intrinsic value at final settlement.

    Args:
        strikes: Option strike prices (> 0).
        is_call: Boolean array (``True`` for CE, ``False`` for PE).
        final_settlement_price: Underlying index closing / final settlement price.
    """
    if not np.isfinite(final_settlement_price) or final_settlement_price < 0.0:
        raise ValueError("final_settlement_price must be finite and non-negative.")

    k_arr = np.asarray(strikes, dtype=np.float64)
    c_arr = np.asarray(is_call, dtype=np.bool_)
    if k_arr.shape != c_arr.shape:
        raise ValueError("strikes and is_call must have identical shape.")

    return np.where(
        c_arr,
        np.maximum(final_settlement_price - k_arr, 0.0),
        np.maximum(k_arr - final_settlement_price, 0.0),
    )


def adjust_expiry_date_for_holidays(
    nominal_expiry: date,
    holidays: frozenset[date] = frozenset(),
) -> tuple[date, bool]:
    """Shift a weekend or market-holiday nominal expiry to the preceding trading day.

    Mirrors standard NSE circular practice: when a scheduled expiry Thursday falls on
    an exchange holiday or weekend, expiry advances to the previous trading day.
    """
    adjusted = nominal_expiry
    shifted = False
    while adjusted.weekday() >= 5 or adjusted in holidays:
        adjusted -= timedelta(days=1)
        shifted = True
    return adjusted, shifted


def classify_expiry_type(
    expiry_date: date,
    holidays: frozenset[date] = frozenset(),
) -> ExpiryType:
    """Classify an expiry date as NSE MONTHLY (last Thursday cycle) vs WEEKLY."""
    year = expiry_date.year
    month = expiry_date.month
    next_month_first = (
        date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    )

    last_day = next_month_first - timedelta(days=1)
    cursor = last_day
    while cursor.weekday() != 3:
        cursor -= timedelta(days=1)

    monthly_expiry, _ = adjust_expiry_date_for_holidays(cursor, holidays)
    if expiry_date == monthly_expiry:
        return ExpiryType.MONTHLY
    return ExpiryType.WEEKLY


def resolve_option_final_settlement_price(
    day_chain: pl.DataFrame,
    *,
    override_settlement_price: float | None = None,
) -> float:
    """Resolve the index final settlement price used for NSE option cash settlement."""
    if override_settlement_price is not None:
        if not np.isfinite(override_settlement_price) or override_settlement_price < 0.0:
            raise ValueError("override_settlement_price must be finite and non-negative.")
        return float(override_settlement_price)

    if day_chain.height == 0:
        raise ValueError("Cannot resolve option final settlement price from empty day_chain.")

    return float(day_chain["underlying_spot"][0])


def resolve_futures_final_settlement_price(
    day_chain: pl.DataFrame,
    *,
    contract_symbol: str,
    override_settlement_price: float | None = None,
) -> float:
    """Resolve final settlement price for an expiring ``FUTIDX`` contract."""
    if override_settlement_price is not None:
        if not np.isfinite(override_settlement_price) or override_settlement_price < 0.0:
            raise ValueError("override_settlement_price must be finite and non-negative.")
        return float(override_settlement_price)

    row = day_chain.filter(
        (pl.col("instrument_type") == "FUTIDX")
        & (pl.col("contract_symbol") == contract_symbol)
    )
    if row.height > 0:
        return float(row["settle_price"][0])

    if day_chain.height == 0:
        raise ValueError("Cannot resolve futures settlement price from empty day_chain.")

    return float(day_chain["underlying_spot"][0])


def build_expiring_option_settlements(
    legs: tuple[OptionLegPosition, ...],
    *,
    current_date: date,
    day_chain: pl.DataFrame,
    holidays: frozenset[date] = frozenset(),
    override_settlement_price: float | None = None,
) -> tuple[list[ExpirySettlementLine], tuple[OptionLegPosition, ...]]:
    """Cash-settle any option legs whose expiry has arrived (``expiry_date <= current_date``)."""
    expiring = [leg for leg in legs if leg.expiry_date <= current_date]
    remaining = tuple(leg for leg in legs if leg.expiry_date > current_date)
    if not expiring:
        return [], remaining

    final_spot = resolve_option_final_settlement_price(
        day_chain, override_settlement_price=override_settlement_price
    )
    strikes = np.array([leg.strike_price for leg in expiring], dtype=np.float64)
    is_call = np.array([leg.option_type == OptionType.CE for leg in expiring], dtype=np.bool_)
    intrinsics = compute_option_expiry_intrinsic_pure(strikes, is_call, final_spot)

    lines: list[ExpirySettlementLine] = []
    for idx, leg in enumerate(expiring):
        adj_exp, was_holiday_shifted = adjust_expiry_date_for_holidays(
            leg.expiry_date, holidays=holidays
        )
        was_delayed = current_date > leg.expiry_date or was_holiday_shifted
        if current_date > leg.expiry_date:
            logger.warning(
                "Contract %s expiry_date %s preceded session date %s (holiday/gap closure); "
                "settling against final underlying spot %.2f.",
                leg.contract_symbol,
                leg.expiry_date.isoformat(),
                current_date.isoformat(),
                final_spot,
            )
        lines.append(
            ExpirySettlementLine(
                contract_symbol=leg.contract_symbol,
                is_option=True,
                expiry_date=adj_exp if adj_exp <= current_date else leg.expiry_date,
                settlement_date=current_date,
                expiry_type=leg.expiry_type,
                signed_lots=leg.signed_lots,
                lot_size=leg.lot_size,
                signed_units=leg.signed_units,
                settlement_price=float(intrinsics[idx]),
                previous_mark_price=float(leg.last_mark_price),
                was_holiday_delayed=was_delayed,
            )
        )
    return lines, remaining


def plan_futures_expiry_action(
    *,
    open_hedge: FuturesHedgeLegPosition | None,
    open_position: MultiLegPosition | None,
    day_chain: pl.DataFrame,
    current_date: date,
    roll_before_dte: int = 1,
) -> tuple[FuturesExpiryAction, dict[str, Any] | None]:
    """Determine whether an open futures hedge must settle, close, or roll to the next month."""
    if open_hedge is None or open_hedge.signed_lots == 0:
        return FuturesExpiryAction.NONE, None

    if open_hedge.expiry_date <= current_date:
        return FuturesExpiryAction.SETTLE, None

    if open_position is None:
        return FuturesExpiryAction.CLOSE, None

    fut_dte = (open_hedge.expiry_date - current_date).days
    if open_position.target_expiry > open_hedge.expiry_date and fut_dte <= roll_before_dte:
        next_futs = day_chain.filter(
            (pl.col("instrument_type") == "FUTIDX")
            & (pl.col("expiry_date") > open_hedge.expiry_date)
        ).sort("dte")
        if next_futs.height > 0:
            return FuturesExpiryAction.ROLL, next_futs.row(0, named=True)
        logger.warning(
            "Futures hedge %s due to roll on %s (dte=%d) before option expiry %s, "
            "but no next-month FUTIDX contract is quoted.",
            open_hedge.contract_symbol,
            current_date.isoformat(),
            fut_dte,
            open_position.target_expiry.isoformat(),
        )

    return FuturesExpiryAction.NONE, None
