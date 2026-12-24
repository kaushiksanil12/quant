"""Multi-leg derivative position ledger and point-in-time valuation helpers.

Supports short straddles cleanly alongside extensible builders for short strangles
and iron condors, plus a paired index futures hedge leg. Tracks per-leg entry price,
signed lots, and point-in-time lot size captured from configuration or historical bars.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.market_data import ExpiryType, OptionType
from core.contracts.models import StrategyConfig
from core.contracts.processing import PricingKernelPort


class PositionStructureType(StrEnum):
    """Supported multi-leg option position archetypes."""

    SHORT_STRADDLE = "SHORT_STRADDLE"
    SHORT_STRANGLE = "SHORT_STRANGLE"
    IRON_CONDOR = "IRON_CONDOR"


@dataclass(frozen=True, slots=True)
class LotSizeEffectiveRule:
    """Optional effective-date and contract-series rule for NIFTY contract lot sizes."""

    effective_from: date
    lot_size: int
    effective_to: date | None = None
    expiry_from: date | None = None
    expiry_to: date | None = None

    def applies_on(self, as_of_date: date, *, expiry_date: date | None = None) -> bool:
        if as_of_date < self.effective_from:
            return False
        if self.effective_to is not None and as_of_date > self.effective_to:
            return False
        if expiry_date is not None:
            if self.expiry_from is not None and expiry_date < self.expiry_from:
                return False
            if self.expiry_to is not None and expiry_date > self.expiry_to:
                return False
        return True


@dataclass(frozen=True, slots=True)
class OptionLegPosition:
    """State snapshot for a single option leg inside an open ``MultiLegPosition``."""

    leg_id: str
    contract_symbol: str
    expiry_date: date
    expiry_type: ExpiryType
    strike_price: float
    option_type: OptionType
    signed_lots: int
    lot_size: int
    entry_price: float
    entry_reference_price: float
    entry_date: date
    last_mark_price: float
    last_implied_vol: float
    last_delta: float
    last_gamma: float
    last_theta_per_day: float
    last_vega: float
    last_forward_price: float

    @property
    def signed_units(self) -> int:
        """Signed quantity in underlying index units."""
        return self.signed_lots * self.lot_size

    @property
    def abs_lots(self) -> int:
        return abs(self.signed_lots)

    @property
    def abs_units(self) -> int:
        return abs(self.signed_units)

    @property
    def mtm_value_inr(self) -> float:
        """Current signed market value in INR (negative for short option liabilities)."""
        return float(self.signed_units * self.last_mark_price)


@dataclass(frozen=True, slots=True)
class FuturesHedgeLegPosition:
    """State snapshot for an open index futures delta-hedge leg."""

    leg_id: str
    contract_symbol: str
    expiry_date: date
    signed_lots: int
    lot_size: int
    avg_entry_price: float
    avg_entry_reference_price: float
    last_mark_price: float

    @property
    def signed_units(self) -> int:
        return self.signed_lots * self.lot_size

    @property
    def mtm_value_inr(self) -> float:
        """Unrealized MTM value relative to entry reference (futures are unfunded MTM)."""
        return float(self.signed_units * (self.last_mark_price - self.avg_entry_reference_price))


@dataclass(frozen=True, slots=True)
class MultiLegPosition:
    """Open or closed multi-leg option position metadata and constituent legs."""

    position_id: str
    structure_type: PositionStructureType
    symbol: str
    entry_signal_id: str
    entry_date: date
    target_expiry: date
    reference_strike: float
    option_legs: tuple[OptionLegPosition, ...]
    initial_credit_ref_inr: float
    initial_credit_exec_inr: float
    entry_costs_inr: float
    entry_slippage_inr: float
    hedge_rebalance_count: int = 0

    def with_option_legs(self, new_legs: tuple[OptionLegPosition, ...]) -> MultiLegPosition:
        return replace(self, option_legs=new_legs)

    def with_incremented_hedge_count(self) -> MultiLegPosition:
        return replace(self, hedge_rebalance_count=self.hedge_rebalance_count + 1)

    @property
    def total_lots_per_leg(self) -> int:
        if not self.option_legs:
            return 0
        return max(abs(leg.signed_lots) for leg in self.option_legs)

    @property
    def lot_size(self) -> int:
        if not self.option_legs:
            return 0
        return self.option_legs[0].lot_size


def resolve_point_in_time_lot_size(
    *,
    as_of_date: date,
    config: StrategyConfig,
    expiry_date: date | None = None,
    market_bar_lot_size: int | None = None,
    lot_size_schedule: Sequence[LotSizeEffectiveRule] | None = None,
) -> int:
    """Resolve point-in-time contract lot size without lookahead.

    Priority order:
      1. Explicit effective-dated (and contract-series expiry-filtered) ``lot_size_schedule``.
      2. ``market_bar_lot_size`` observed on ``as_of_date`` in market data.
      3. ``config.universe.default_lot_size``.
    """
    if lot_size_schedule:
        matches = [
            rule.lot_size
            for rule in lot_size_schedule
            if rule.applies_on(as_of_date, expiry_date=expiry_date)
        ]
        distinct = set(matches)
        if len(distinct) > 1:
            raise ValueError(
                f"Multiple conflicting lot size rules match {as_of_date.isoformat()} "
                f"(expiry={expiry_date}): {matches}"
            )
        if len(matches) >= 1:
            return int(matches[0])

    if market_bar_lot_size is not None and market_bar_lot_size > 0:
        return int(market_bar_lot_size)

    return int(config.universe.default_lot_size)


def compute_option_legs_mtm_value_inr_pure(
    signed_units: npt.ArrayLike,
    mark_prices: npt.ArrayLike,
) -> float:
    """Pure signed MTM value ``sum(signed_units * mark_prices)`` over 1D arrays."""
    units_arr = np.asarray(signed_units, dtype=np.float64)
    marks_arr = np.asarray(mark_prices, dtype=np.float64)
    if units_arr.ndim != 1 or marks_arr.ndim != 1 or units_arr.shape != marks_arr.shape:
        raise ValueError("signed_units and mark_prices must be 1D arrays of equal length.")
    return float(np.sum(units_arr * marks_arr))


def compute_cost_to_close_inr(legs: Sequence[OptionLegPosition]) -> float:
    """Compute positive net INR debit required to close an option structure at marks."""
    if not legs:
        return 0.0
    units = np.array([float(leg.signed_units) for leg in legs], dtype=np.float64)
    marks = np.array([float(leg.last_mark_price) for leg in legs], dtype=np.float64)
    return float(-compute_option_legs_mtm_value_inr_pure(units, marks))


def build_short_straddle_legs(
    *,
    position_id: str,
    ce_contract_symbol: str,
    pe_contract_symbol: str,
    expiry_date: date,
    expiry_type: ExpiryType,
    atm_strike: float,
    lots: int,
    lot_size: int,
    ce_entry_fill_price: float,
    ce_entry_ref_price: float,
    pe_entry_fill_price: float,
    pe_entry_ref_price: float,
    entry_date: date,
    ce_mark: float | None = None,
    pe_mark: float | None = None,
    ce_iv: float = 0.0,
    pe_iv: float = 0.0,
    ce_delta: float = 0.0,
    pe_delta: float = 0.0,
    ce_gamma: float = 0.0,
    pe_gamma: float = 0.0,
    ce_theta_per_day: float = 0.0,
    pe_theta_per_day: float = 0.0,
    ce_vega: float = 0.0,
    pe_vega: float = 0.0,
    forward_price: float = 0.0,
) -> tuple[OptionLegPosition, ...]:
    """Construct two short ATM option legs for a short straddle."""
    if lots <= 0 or lot_size <= 0:
        raise ValueError("lots and lot_size must be positive.")

    return (
        OptionLegPosition(
            leg_id=f"{position_id}_CE_SHORT",
            contract_symbol=ce_contract_symbol,
            expiry_date=expiry_date,
            expiry_type=expiry_type,
            strike_price=float(atm_strike),
            option_type=OptionType.CE,
            signed_lots=-lots,
            lot_size=lot_size,
            entry_price=float(ce_entry_fill_price),
            entry_reference_price=float(ce_entry_ref_price),
            entry_date=entry_date,
            last_mark_price=float(ce_mark if ce_mark is not None else ce_entry_ref_price),
            last_implied_vol=float(ce_iv),
            last_delta=float(ce_delta),
            last_gamma=float(ce_gamma),
            last_theta_per_day=float(ce_theta_per_day),
            last_vega=float(ce_vega),
            last_forward_price=float(forward_price),
        ),
        OptionLegPosition(
            leg_id=f"{position_id}_PE_SHORT",
            contract_symbol=pe_contract_symbol,
            expiry_date=expiry_date,
            expiry_type=expiry_type,
            strike_price=float(atm_strike),
            option_type=OptionType.PE,
            signed_lots=-lots,
            lot_size=lot_size,
            entry_price=float(pe_entry_fill_price),
            entry_reference_price=float(pe_entry_ref_price),
            entry_date=entry_date,
            last_mark_price=float(pe_mark if pe_mark is not None else pe_entry_ref_price),
            last_implied_vol=float(pe_iv),
            last_delta=float(pe_delta),
            last_gamma=float(pe_gamma),
            last_theta_per_day=float(pe_theta_per_day),
            last_vega=float(pe_vega),
            last_forward_price=float(forward_price),
        ),
    )


def build_short_strangle_legs(
    *,
    position_id: str,
    call_contract_symbol: str,
    put_contract_symbol: str,
    expiry_date: date,
    expiry_type: ExpiryType,
    call_strike: float,
    put_strike: float,
    lots: int,
    lot_size: int,
    call_entry_fill_price: float,
    call_entry_ref_price: float,
    put_entry_fill_price: float,
    put_entry_ref_price: float,
    entry_date: date,
) -> tuple[OptionLegPosition, ...]:
    """Construct two short OTM option legs for a short strangle (extensibility structure)."""
    if call_strike <= put_strike:
        raise ValueError("Short strangle requires call_strike > put_strike.")
    if lots <= 0 or lot_size <= 0:
        raise ValueError("lots and lot_size must be positive.")

    return (
        OptionLegPosition(
            leg_id=f"{position_id}_CE_SHORT",
            contract_symbol=call_contract_symbol,
            expiry_date=expiry_date,
            expiry_type=expiry_type,
            strike_price=float(call_strike),
            option_type=OptionType.CE,
            signed_lots=-lots,
            lot_size=lot_size,
            entry_price=float(call_entry_fill_price),
            entry_reference_price=float(call_entry_ref_price),
            entry_date=entry_date,
            last_mark_price=float(call_entry_ref_price),
            last_implied_vol=0.0,
            last_delta=0.0,
            last_gamma=0.0,
            last_theta_per_day=0.0,
            last_vega=0.0,
            last_forward_price=0.0,
        ),
        OptionLegPosition(
            leg_id=f"{position_id}_PE_SHORT",
            contract_symbol=put_contract_symbol,
            expiry_date=expiry_date,
            expiry_type=expiry_type,
            strike_price=float(put_strike),
            option_type=OptionType.PE,
            signed_lots=-lots,
            lot_size=lot_size,
            entry_price=float(put_entry_fill_price),
            entry_reference_price=float(put_entry_ref_price),
            entry_date=entry_date,
            last_mark_price=float(put_entry_ref_price),
            last_implied_vol=0.0,
            last_delta=0.0,
            last_gamma=0.0,
            last_theta_per_day=0.0,
            last_vega=0.0,
            last_forward_price=0.0,
        ),
    )


def build_iron_condor_legs(
    *,
    position_id: str,
    short_call_symbol: str,
    long_call_symbol: str,
    short_put_symbol: str,
    long_put_symbol: str,
    expiry_date: date,
    expiry_type: ExpiryType,
    short_call_strike: float,
    long_call_strike: float,
    short_put_strike: float,
    long_put_strike: float,
    lots: int,
    lot_size: int,
    short_call_prices: tuple[float, float],
    long_call_prices: tuple[float, float],
    short_put_prices: tuple[float, float],
    long_put_prices: tuple[float, float],
    entry_date: date,
) -> tuple[OptionLegPosition, ...]:
    """Construct four option legs (short inner + long outer wings) for an iron condor."""
    if not (long_put_strike < short_put_strike <= short_call_strike < long_call_strike):
        raise ValueError(
            "Iron condor requires long_put_strike < short_put_strike <= "
            "short_call_strike < long_call_strike."
        )
    if lots <= 0 or lot_size <= 0:
        raise ValueError("lots and lot_size must be positive.")

    def _leg(
        suffix: str,
        sym: str,
        strike: float,
        opt_type: OptionType,
        signed_lots: int,
        prices: tuple[float, float],
    ) -> OptionLegPosition:
        fill_px, ref_px = prices
        return OptionLegPosition(
            leg_id=f"{position_id}_{suffix}",
            contract_symbol=sym,
            expiry_date=expiry_date,
            expiry_type=expiry_type,
            strike_price=float(strike),
            option_type=opt_type,
            signed_lots=signed_lots,
            lot_size=lot_size,
            entry_price=float(fill_px),
            entry_reference_price=float(ref_px),
            entry_date=entry_date,
            last_mark_price=float(ref_px),
            last_implied_vol=0.0,
            last_delta=0.0,
            last_gamma=0.0,
            last_theta_per_day=0.0,
            last_vega=0.0,
            last_forward_price=0.0,
        )

    return (
        _leg(
            "CE_SHORT",
            short_call_symbol,
            short_call_strike,
            OptionType.CE,
            -lots,
            short_call_prices,
        ),
        _leg(
            "CE_LONG", long_call_symbol, long_call_strike, OptionType.CE, lots, long_call_prices
        ),
        _leg(
            "PE_SHORT",
            short_put_symbol,
            short_put_strike,
            OptionType.PE,
            -lots,
            short_put_prices,
        ),
        _leg("PE_LONG", long_put_symbol, long_put_strike, OptionType.PE, lots, long_put_prices),
    )


def resolve_forward_for_expiry_day(
    day_chain: pl.DataFrame,
    *,
    expiry_date: date,
    config: StrategyConfig,
    price_field: str = "settle_price",
) -> float:
    """Resolve same-day forward ``F`` for ``expiry_date`` from ``day_chain``."""
    if "forward_price" in day_chain.columns:
        exp_f = day_chain.filter(
            (pl.col("expiry_date") == expiry_date) & pl.col("forward_price").is_not_null()
        )
        if exp_f.height > 0:
            f_cached = float(exp_f["forward_price"][0])
            if np.isfinite(f_cached) and f_cached > 0.0:
                return f_cached

    fut_rows = day_chain.filter(
        (pl.col("instrument_type") == "FUTIDX") & (pl.col("expiry_date") == expiry_date)
    )
    if fut_rows.height > 0:
        col_name = price_field if price_field in fut_rows.columns else "close"
        f_val = float(fut_rows[col_name][0])
        if np.isfinite(f_val) and f_val > 0.0:
            return f_val

    if day_chain.height == 0:
        raise ValueError("Cannot resolve forward price from an empty day_chain.")

    trade_date_val = day_chain["trade_date"][0]
    spot_val = float(day_chain["underlying_spot"][0])
    dte = max(0, (expiry_date - trade_date_val).days)
    t_years = float(dte) / float(config.pricing.calendar_days_per_year)
    return float(
        spot_val
        * np.exp((config.pricing.risk_free_rate - config.pricing.dividend_yield) * t_years)
    )


def mark_option_legs_with_market_data(
    legs: tuple[OptionLegPosition, ...],
    *,
    day_chain: pl.DataFrame,
    config: StrategyConfig,
    pricing_kernel: PricingKernelPort,
    mtm_price_field: str = "settle_price",
) -> tuple[OptionLegPosition, ...]:
    """Update marks, implied vols, and Black-76 Greeks for open option legs on a trading day.

    Uses only same-day data ``day_chain``. Reuses enriched Black-76 columns if already
    present and valid; otherwise computes Black-76 IV and Greeks directly on the fly.
    """
    if not legs:
        return ()

    has_enriched = {
        "forward_price",
        "implied_vol",
        "delta",
        "gamma",
        "theta_annual",
        "vega",
    }.issubset(set(day_chain.columns))

    opt_rows = day_chain.filter(pl.col("instrument_type") == "OPTIDX")
    by_sym: dict[str, dict[str, Any]] = {
        str(row["contract_symbol"]): row for row in opt_rows.iter_rows(named=True)
    }

    updated: list[OptionLegPosition] = []
    for leg in legs:
        row = by_sym.get(leg.contract_symbol)
        is_call = leg.option_type == OptionType.CE
        iv_resolved: float | None = None

        if row is None:
            # Strike outside day_chain window or unquoted on day t: mark causally via Black-76
            if day_chain.height == 0:
                updated.append(leg)
                continue
            today_d: date = day_chain["trade_date"][0]
            rem_dte = max(0, (leg.expiry_date - today_d).days)
            t_years = float(rem_dte) / float(config.pricing.calendar_days_per_year)
            fwd_val = resolve_forward_for_expiry_day(
                day_chain, expiry_date=leg.expiry_date, config=config
            )
            iv_resolved = (
                leg.last_implied_vol
                if leg.last_implied_vol > 0.0
                else config.pricing.iv_solver_initial_guess
            )
            theo_arr = pricing_kernel.price(
                forward=np.array([fwd_val], dtype=np.float64),
                strike=np.array([leg.strike_price], dtype=np.float64),
                time_to_expiry_years=np.array([t_years], dtype=np.float64),
                risk_free_rate=np.array([config.pricing.risk_free_rate], dtype=np.float64),
                vol=np.array([iv_resolved], dtype=np.float64),
                is_call=np.array([is_call], dtype=np.bool_),
            )
            mark_px = float(theo_arr[0]) if np.isfinite(theo_arr[0]) else leg.last_mark_price
        else:
            if mtm_price_field == "mid":
                bid = float(row["bid"])
                ask = float(row["ask"])
                mark_px = (
                    0.5 * (bid + ask)
                    if bid > 0.0 and ask >= bid
                    else float(row["close"])
                )
            else:
                mark_px = float(row[mtm_price_field])

            dte = int(row["dte"])
            t_years = float(max(dte, 0)) / float(config.pricing.calendar_days_per_year)
            fwd_val = (
                float(row["forward_price"])
                if has_enriched and row.get("forward_price") is not None
                else resolve_forward_for_expiry_day(
                    day_chain, expiry_date=leg.expiry_date, config=config
                )
            )
            if has_enriched and mtm_price_field == "settle_price":
                raw_iv = row.get("implied_vol")
                raw_delta = row.get("delta")
                if raw_iv is not None and raw_delta is not None:
                    cand_iv = float(raw_iv)
                    if np.isfinite(cand_iv) and cand_iv > 0.0:
                        iv_resolved = cand_iv

            if iv_resolved is None:
                iv_arr = pricing_kernel.implied_volatility_from_config(
                    market_price=np.array([mark_px], dtype=np.float64),
                    forward=np.array([fwd_val], dtype=np.float64),
                    strike=np.array([leg.strike_price], dtype=np.float64),
                    time_to_expiry_years=np.array([t_years], dtype=np.float64),
                    is_call=np.array([is_call], dtype=np.bool_),
                    pricing_config=config.pricing,
                )
                solved_iv = float(iv_arr[0])
                if np.isfinite(solved_iv) and solved_iv > 0.0:
                    iv_resolved = solved_iv
                elif leg.last_implied_vol > 0.0:
                    iv_resolved = leg.last_implied_vol
                else:
                    iv_resolved = config.pricing.iv_solver_initial_guess

        greeks = pricing_kernel.greeks(
            forward=np.array([fwd_val], dtype=np.float64),
            strike=np.array([leg.strike_price], dtype=np.float64),
            time_to_expiry_years=np.array([t_years], dtype=np.float64),
            risk_free_rate=np.array([config.pricing.risk_free_rate], dtype=np.float64),
            vol=np.array([iv_resolved], dtype=np.float64),
            is_call=np.array([is_call], dtype=np.bool_),
            calendar_days_per_year=config.pricing.calendar_days_per_year,
        )

        delta_val = float(greeks.delta[0])
        gamma_val = float(greeks.gamma[0])
        theta_day_val = float(greeks.theta_per_day[0])
        vega_val = float(greeks.vega[0])

        updated.append(
            replace(
                leg,
                last_mark_price=mark_px,
                last_implied_vol=float(iv_resolved),
                last_delta=0.0 if np.isnan(delta_val) else delta_val,
                last_gamma=0.0 if np.isnan(gamma_val) else gamma_val,
                last_theta_per_day=0.0 if np.isnan(theta_day_val) else theta_day_val,
                last_vega=0.0 if np.isnan(vega_val) else vega_val,
                last_forward_price=fwd_val,
            )
        )

    return tuple(updated)
