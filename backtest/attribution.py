"""Daily Black-76 PnL attribution into theta, vega, hedged gamma/delta, hedge PnL, and costs.

Hot-path note:
    ``compute_daily_greek_attribution_pure`` and ``build_daily_pnl_attribution`` are
    pure functions over 1D NumPy arrays and scalars with zero pandas or global state.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class DailyPnlAttribution:
    """Exact daily decomposition tying Black-76 Greeks and hedge moves to net equity change.

    Identities guaranteed to floating-point precision:
      1. ``gross_pnl_inr = option_gross_pnl_inr + hedge_pnl_inr``
      2. ``hedged_delta_gamma_pnl_inr = opt_delta + opt_gamma + hedge_pnl_inr``
      3. ``gross_pnl_inr = theta_pnl_inr + vega_pnl_inr + hedged_delta_gamma_pnl_inr + residual``
      4. ``net_pnl_inr = gross_pnl_inr - total_costs_inr``
    """

    trade_date: date
    theta_pnl_inr: float
    vega_pnl_inr: float
    option_delta_pnl_inr: float
    option_gamma_pnl_inr: float
    hedged_delta_gamma_pnl_inr: float
    hedge_pnl_inr: float
    option_gross_pnl_inr: float
    residual_higher_order_pnl_inr: float
    gross_pnl_inr: float
    explicit_charges_inr: float
    slippage_inr: float
    total_costs_inr: float
    net_pnl_inr: float


def compute_daily_greek_attribution_pure(
    *,
    prev_signed_units: npt.ArrayLike,
    prev_deltas: npt.ArrayLike,
    prev_gammas: npt.ArrayLike,
    prev_thetas_per_day: npt.ArrayLike,
    prev_vegas: npt.ArrayLike,
    d_forward: npt.ArrayLike,
    d_vol: npt.ArrayLike,
    d_calendar_days: float,
) -> tuple[float, float, float, float]:
    """Second-order Black-76 Taylor attribution over overnight held option legs.

    Returns:
        ``(theta_pnl_inr, vega_pnl_inr, option_delta_pnl_inr, option_gamma_pnl_inr)``.
    """
    if d_calendar_days < 0.0:
        raise ValueError("d_calendar_days must be non-negative.")

    u = np.asarray(prev_signed_units, dtype=np.float64)
    delta = np.asarray(prev_deltas, dtype=np.float64)
    gamma = np.asarray(prev_gammas, dtype=np.float64)
    theta_day = np.asarray(prev_thetas_per_day, dtype=np.float64)
    vega = np.asarray(prev_vegas, dtype=np.float64)
    df = np.asarray(d_forward, dtype=np.float64)
    dv = np.asarray(d_vol, dtype=np.float64)

    n = u.shape[0]
    for name, arr in (
        ("prev_signed_units", u),
        ("prev_deltas", delta),
        ("prev_gammas", gamma),
        ("prev_thetas_per_day", theta_day),
        ("prev_vegas", vega),
        ("d_forward", df),
        ("d_vol", dv),
    ):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"{name} must be 1D with length {n}, got {arr.shape}.")

    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    theta_pnl = float(np.sum(u * np.nan_to_num(theta_day, nan=0.0) * d_calendar_days))
    vega_pnl = float(np.sum(u * np.nan_to_num(vega, nan=0.0) * np.nan_to_num(dv, nan=0.0)))
    delta_pnl = float(np.sum(u * np.nan_to_num(delta, nan=0.0) * np.nan_to_num(df, nan=0.0)))
    gamma_pnl = float(
        0.5 * np.sum(u * np.nan_to_num(gamma, nan=0.0) * (np.nan_to_num(df, nan=0.0) ** 2))
    )
    return theta_pnl, vega_pnl, delta_pnl, gamma_pnl


def build_daily_pnl_attribution(
    *,
    trade_date: date,
    prev_signed_units: npt.ArrayLike,
    prev_deltas: npt.ArrayLike,
    prev_gammas: npt.ArrayLike,
    prev_thetas_per_day: npt.ArrayLike,
    prev_vegas: npt.ArrayLike,
    d_forward: npt.ArrayLike,
    d_vol: npt.ArrayLike,
    d_calendar_days: float,
    option_gross_pnl_inr: float,
    hedge_pnl_inr: float,
    explicit_charges_inr: float,
    slippage_inr: float,
) -> DailyPnlAttribution:
    """Assemble full daily PnL attribution record reconciling Greeks, hedge, and costs."""
    theta_pnl, vega_pnl, opt_delta_pnl, opt_gamma_pnl = compute_daily_greek_attribution_pure(
        prev_signed_units=prev_signed_units,
        prev_deltas=prev_deltas,
        prev_gammas=prev_gammas,
        prev_thetas_per_day=prev_thetas_per_day,
        prev_vegas=prev_vegas,
        d_forward=d_forward,
        d_vol=d_vol,
        d_calendar_days=d_calendar_days,
    )
    hedged_delta_gamma = float(opt_delta_pnl + opt_gamma_pnl + hedge_pnl_inr)
    residual = float(
        option_gross_pnl_inr - (theta_pnl + vega_pnl + opt_delta_pnl + opt_gamma_pnl)
    )
    gross_pnl = float(option_gross_pnl_inr + hedge_pnl_inr)
    total_costs = float(explicit_charges_inr + slippage_inr)
    net_pnl = float(gross_pnl - total_costs)

    return DailyPnlAttribution(
        trade_date=trade_date,
        theta_pnl_inr=theta_pnl,
        vega_pnl_inr=vega_pnl,
        option_delta_pnl_inr=opt_delta_pnl,
        option_gamma_pnl_inr=opt_gamma_pnl,
        hedged_delta_gamma_pnl_inr=hedged_delta_gamma,
        hedge_pnl_inr=float(hedge_pnl_inr),
        option_gross_pnl_inr=float(option_gross_pnl_inr),
        residual_higher_order_pnl_inr=residual,
        gross_pnl_inr=gross_pnl,
        explicit_charges_inr=float(explicit_charges_inr),
        slippage_inr=float(slippage_inr),
        total_costs_inr=total_costs,
        net_pnl_inr=net_pnl,
    )
