"""Delta-hedging calculator and futures contract selection for open option books.

Hot-path note:
    ``compute_option_book_greeks_pure``, ``compute_net_delta_lots_pure``, and
    ``compute_delta_hedge_target_pure`` are stateless pure functions over 1D NumPy
    arrays and scalar primitives, matching the interface for Rust/C++20 porting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.models import DeltaHedgeConfig
from ml.evaluation.backtest.portfolio.positions import FuturesHedgeLegPosition, OptionLegPosition


@dataclass(frozen=True, slots=True)
class PortfolioGreeks:
    """Aggregated portfolio-level option Greeks."""

    delta_units: float
    gamma_units: float
    theta_per_day_inr: float
    vega_inr: float


@dataclass(frozen=True, slots=True)
class HedgeRebalanceDecision:
    """Outcome of a daily EOD delta-hedge band evaluation."""

    option_delta_units: float
    current_hedge_lots: int
    net_delta_lots: float
    ideal_hedge_lots: float
    target_hedge_lots: int
    delta_trade_lots: int
    band_breached: bool
    abs_band_lots: float


def compute_option_book_greeks_pure(
    signed_units: npt.ArrayLike,
    deltas: npt.ArrayLike,
    gammas: npt.ArrayLike,
    thetas_per_day: npt.ArrayLike,
    vegas: npt.ArrayLike,
) -> PortfolioGreeks:
    """Compute portfolio dollar/unit Greeks purely from 1D NumPy arrays."""
    u = np.asarray(signed_units, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    g = np.asarray(gammas, dtype=np.float64)
    th = np.asarray(thetas_per_day, dtype=np.float64)
    v = np.asarray(vegas, dtype=np.float64)

    for name, arr in (
        ("signed_units", u),
        ("deltas", d),
        ("gammas", g),
        ("thetas_per_day", th),
        ("vegas", v),
    ):
        if arr.ndim != 1 or arr.shape[0] != u.shape[0]:
            raise ValueError(f"{name} must be 1D with length {u.shape[0]}, got {arr.shape}.")

    if u.shape[0] == 0:
        return PortfolioGreeks(0.0, 0.0, 0.0, 0.0)

    return PortfolioGreeks(
        delta_units=float(np.sum(u * np.nan_to_num(d, nan=0.0))),
        gamma_units=float(np.sum(u * np.nan_to_num(g, nan=0.0))),
        theta_per_day_inr=float(np.sum(u * np.nan_to_num(th, nan=0.0))),
        vega_inr=float(np.sum(u * np.nan_to_num(v, nan=0.0))),
    )


def compute_net_delta_lots_pure(
    option_signed_units: npt.ArrayLike,
    option_deltas: npt.ArrayLike,
    hedge_signed_lots: int,
    hedge_lot_size: int,
) -> float:
    """Compute net portfolio delta expressed in futures-lot equivalents."""
    if hedge_lot_size <= 0:
        raise ValueError("hedge_lot_size must be positive.")

    u = np.asarray(option_signed_units, dtype=np.float64)
    d = np.asarray(option_deltas, dtype=np.float64)
    if u.ndim != 1 or d.ndim != 1 or u.shape != d.shape:
        raise ValueError("option_signed_units and option_deltas must be 1D arrays of equal length.")

    opt_delta_units = float(np.sum(u * np.nan_to_num(d, nan=0.0))) if u.size > 0 else 0.0
    hedge_delta_units = float(hedge_signed_lots * hedge_lot_size)
    return float((opt_delta_units + hedge_delta_units) / float(hedge_lot_size))


def compute_delta_hedge_target_pure(
    *,
    option_signed_units: npt.ArrayLike,
    option_deltas: npt.ArrayLike,
    current_hedge_lots: int,
    hedge_lot_size: int,
    abs_band_lots: float,
) -> HedgeRebalanceDecision:
    """Evaluate delta-hedge band and compute whole-lot futures trade to neutralize delta.

    Rebalances whenever ``|net_delta_lots| > abs_band_lots``. Target futures lots
    are rounded to the nearest integer lot (``np.rint(-option_delta_units / lot_size)``),
    which strictly minimizes post-hedge ``|net_delta_lots|`` over integer futures lots.
    """
    if hedge_lot_size <= 0:
        raise ValueError("hedge_lot_size must be positive.")
    if abs_band_lots <= 0.0:
        raise ValueError("abs_band_lots must be positive.")

    u = np.asarray(option_signed_units, dtype=np.float64)
    d = np.asarray(option_deltas, dtype=np.float64)
    if u.ndim != 1 or d.ndim != 1 or u.shape != d.shape:
        raise ValueError("option_signed_units and option_deltas must be 1D arrays of equal length.")

    option_delta_units = float(np.sum(u * np.nan_to_num(d, nan=0.0))) if u.size > 0 else 0.0
    hedge_delta_units = float(current_hedge_lots * hedge_lot_size)
    net_delta_lots = float((option_delta_units + hedge_delta_units) / float(hedge_lot_size))

    ideal_hedge_lots = float(-option_delta_units / float(hedge_lot_size))
    band_breached = abs(net_delta_lots) > abs_band_lots

    if not band_breached:
        return HedgeRebalanceDecision(
            option_delta_units=option_delta_units,
            current_hedge_lots=current_hedge_lots,
            net_delta_lots=net_delta_lots,
            ideal_hedge_lots=ideal_hedge_lots,
            target_hedge_lots=current_hedge_lots,
            delta_trade_lots=0,
            band_breached=False,
            abs_band_lots=abs_band_lots,
        )

    target_hedge_lots = int(np.rint(ideal_hedge_lots))
    delta_trade_lots = int(target_hedge_lots - current_hedge_lots)
    return HedgeRebalanceDecision(
        option_delta_units=option_delta_units,
        current_hedge_lots=current_hedge_lots,
        net_delta_lots=net_delta_lots,
        ideal_hedge_lots=ideal_hedge_lots,
        target_hedge_lots=target_hedge_lots,
        delta_trade_lots=delta_trade_lots,
        band_breached=True,
        abs_band_lots=abs_band_lots,
    )


def evaluate_legs_delta_hedge(
    option_legs: Sequence[OptionLegPosition],
    open_hedge: FuturesHedgeLegPosition | None,
    *,
    hedge_lot_size: int,
    delta_hedge_config: DeltaHedgeConfig,
) -> tuple[PortfolioGreeks, HedgeRebalanceDecision]:
    """Convenience wrapper evaluating current option book Greeks and futures hedge target."""
    if not option_legs:
        curr_lots = open_hedge.signed_lots if open_hedge is not None else 0
        decision = compute_delta_hedge_target_pure(
            option_signed_units=np.empty(0, dtype=np.float64),
            option_deltas=np.empty(0, dtype=np.float64),
            current_hedge_lots=curr_lots,
            hedge_lot_size=hedge_lot_size,
            abs_band_lots=delta_hedge_config.abs_net_delta_band_lots,
        )
        return PortfolioGreeks(0.0, 0.0, 0.0, 0.0), decision

    signed_units = np.array([float(leg.signed_units) for leg in option_legs], dtype=np.float64)
    deltas = np.array([float(leg.last_delta) for leg in option_legs], dtype=np.float64)
    gammas = np.array([float(leg.last_gamma) for leg in option_legs], dtype=np.float64)
    thetas = np.array([float(leg.last_theta_per_day) for leg in option_legs], dtype=np.float64)
    vegas = np.array([float(leg.last_vega) for leg in option_legs], dtype=np.float64)

    greeks = compute_option_book_greeks_pure(signed_units, deltas, gammas, thetas, vegas)
    curr_lots = open_hedge.signed_lots if open_hedge is not None else 0
    decision = compute_delta_hedge_target_pure(
        option_signed_units=signed_units,
        option_deltas=deltas,
        current_hedge_lots=curr_lots,
        hedge_lot_size=hedge_lot_size,
        abs_band_lots=delta_hedge_config.abs_net_delta_band_lots,
    )
    return greeks, decision


def select_hedge_futures_contract(
    day_chain: pl.DataFrame,
    *,
    target_option_expiry: date,
    delta_hedge_config: DeltaHedgeConfig,
    min_dte: int = 1,
) -> dict[str, Any] | None:
    """Select the hedging ``FUTIDX`` contract on a trading day without lookahead."""
    futs = day_chain.filter(
        (pl.col("instrument_type") == "FUTIDX") & (pl.col("dte") >= min_dte)
    ).sort("dte")
    if futs.height == 0:
        return None

    if delta_hedge_config.hedge_expiry_preference == "MATCHING_OR_NEAR_MONTHLY":
        exact = futs.filter(pl.col("expiry_date") == target_option_expiry)
        if exact.height > 0:
            return exact.row(0, named=True)

    return futs.row(0, named=True)
