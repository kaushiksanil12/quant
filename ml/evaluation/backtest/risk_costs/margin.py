"""Configurable SPAN + exposure margin engine and shortfall risk controls.

Hot-path note:
    ``compute_position_margin_pure`` operates purely over contiguous 1D NumPy arrays
    and validated ``CapitalMarginConfig`` parameters with no pandas or global state,
    and ``evaluate_position_margin_pure`` delegates directly to
    ``execution_interface.ports.check_margin_pure``.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from core.contracts.execution import MarginEvaluationResult, check_margin_pure
from core.contracts.models import CapitalMarginConfig


class MarginShortfallRule(StrEnum):
    """Policy invoked when an open portfolio breaches available margin."""

    FORCE_CLOSE_ALL = "FORCE_CLOSE_ALL"
    FORCE_CLOSE_HEDGE_FIRST = "FORCE_CLOSE_HEDGE_FIRST"
    LOG_ONLY = "LOG_ONLY"


def _compute_single_expiry_option_margin(
    *,
    units: npt.NDArray[np.float64],
    strikes: npt.NDArray[np.float64],
    is_call: npt.NDArray[np.bool_],
    underlying_spot: float,
    margin_config: CapitalMarginConfig,
    extra_elm_pct: float = 0.0,
) -> tuple[float, float]:
    """Compute SPAN and Exposure margin for options sharing one expiry date."""
    span_pct = margin_config.span_margin_pct
    exp_pct = margin_config.exposure_margin_pct + extra_elm_pct
    min_short_pct = margin_config.option_short_minimum_margin_pct
    offset_pct = margin_config.straddle_hedge_offset_pct

    def _side_span_and_notional(
        side_mask: npt.NDArray[np.bool_], call_flag: bool
    ) -> tuple[float, float]:
        short_idx = np.flatnonzero(side_mask & (units < 0.0))
        if short_idx.size == 0:
            return 0.0, 0.0

        long_idx = np.flatnonzero(side_mask & (units > 0.0))
        long_strikes = strikes[long_idx]
        long_rem = units[long_idx].copy()

        total_side_span = 0.0
        total_short_notional = 0.0

        for s_i in short_idx:
            short_u = float(-units[s_i])
            k_short = float(strikes[s_i])
            notional = short_u * underlying_spot
            total_short_notional += notional

            otm = (
                max(k_short - underlying_spot, 0.0)
                if call_flag
                else max(underlying_spot - k_short, 0.0)
            )
            unit_span = max(span_pct * underlying_spot - otm, min_short_pct * underlying_spot)

            # Cap short-option risk if paired with protective long wing(s) (e.g. iron condor)
            matched_span = 0.0
            unmatched_u = short_u
            if long_rem.size > 0:
                for l_pos in range(long_rem.size):
                    if unmatched_u <= 0.0:
                        break
                    avail_l = float(long_rem[l_pos])
                    if avail_l <= 0.0:
                        continue
                    match = min(unmatched_u, avail_l)
                    wing_width = abs(float(long_strikes[l_pos]) - k_short)
                    matched_span += match * min(unit_span, wing_width)
                    unmatched_u -= match
                    long_rem[l_pos] -= match

            total_side_span += matched_span + unmatched_u * unit_span

        return float(total_side_span), float(total_short_notional)

    ce_mask = is_call
    pe_mask = ~is_call
    ce_span, ce_short_notional = _side_span_and_notional(ce_mask, True)
    pe_span, pe_short_notional = _side_span_and_notional(pe_mask, False)

    # Short CE + short PE straddle/strangle offset: only one side can be ITM at expiry
    paired_span_offset = offset_pct * min(ce_span, pe_span)
    expiry_span = ce_span + pe_span - paired_span_offset
    expiry_exposure = exp_pct * (ce_short_notional + pe_short_notional)
    return float(max(0.0, expiry_span)), float(max(0.0, expiry_exposure))


def compute_position_margin_pure(
    *,
    option_signed_units: npt.ArrayLike,
    option_strikes: npt.ArrayLike,
    option_is_call: npt.ArrayLike,
    option_expiry_ids: npt.ArrayLike,
    hedge_signed_units: int,
    underlying_spot: float,
    margin_config: CapitalMarginConfig,
    option_is_expiry_day: npt.ArrayLike | None = None,
    as_of_date: date | None = None,
) -> tuple[float, float]:
    """Compute portfolio ``(required_span_inr, required_exposure_inr)`` purely over arrays.

    Models short-option OTM reduction floored by ``option_short_minimum_margin_pct``,
    short-straddle CE/PE risk offset (``straddle_hedge_offset_pct``), protective
    spread capping for long option wings, optional post-SEBI expiry-day additional ELM
    on short options, and futures SPAN + exposure on hedges.
    """
    if not np.isfinite(underlying_spot) or underlying_spot <= 0.0:
        raise ValueError("underlying_spot must be finite and positive.")

    u = np.asarray(option_signed_units, dtype=np.float64)
    k = np.asarray(option_strikes, dtype=np.float64)
    c = np.asarray(option_is_call, dtype=np.bool_)
    exp_ids = np.asarray(option_expiry_ids, dtype=np.int64)
    exp_day_mask = (
        np.asarray(option_is_expiry_day, dtype=np.bool_)
        if option_is_expiry_day is not None
        else np.zeros(u.shape[0], dtype=np.bool_)
    )

    for name, arr in (
        ("option_signed_units", u),
        ("option_strikes", k),
        ("option_is_call", c),
        ("option_expiry_ids", exp_ids),
        ("option_is_expiry_day", exp_day_mask),
    ):
        if arr.ndim != 1 or arr.shape[0] != u.shape[0]:
            raise ValueError(f"{name} must be 1D with length {u.shape[0]}, got {arr.shape}.")

    elm_eff_from = margin_config.expiry_day_extra_elm_effective_from
    elm_active_date = (
        margin_config.expiry_day_extra_elm_pct > 0.0
        and (
            elm_eff_from is None
            or (as_of_date is not None and as_of_date >= elm_eff_from)
        )
    )

    total_span = 0.0
    total_exposure = 0.0

    if u.size > 0:
        for exp_id in np.unique(exp_ids):
            mask = exp_ids == exp_id
            exp_extra_elm = (
                margin_config.expiry_day_extra_elm_pct
                if (elm_active_date and bool(np.any(exp_day_mask[mask])))
                else 0.0
            )
            exp_span, exp_exposure = _compute_single_expiry_option_margin(
                units=u[mask],
                strikes=k[mask],
                is_call=c[mask],
                underlying_spot=underlying_spot,
                margin_config=margin_config,
                extra_elm_pct=exp_extra_elm,
            )
            total_span += exp_span
            total_exposure += exp_exposure

    if hedge_signed_units != 0:
        fut_notional = float(abs(hedge_signed_units)) * underlying_spot
        total_span += margin_config.span_margin_pct * fut_notional
        total_exposure += margin_config.exposure_margin_pct * fut_notional

    return float(total_span), float(total_exposure)


def evaluate_position_margin_pure(
    *,
    option_signed_units: npt.ArrayLike,
    option_strikes: npt.ArrayLike,
    option_is_call: npt.ArrayLike,
    option_expiry_ids: npt.ArrayLike,
    hedge_signed_units: int,
    underlying_spot: float,
    available_margin_inr: float,
    margin_config: CapitalMarginConfig,
    option_is_expiry_day: npt.ArrayLike | None = None,
    as_of_date: date | None = None,
) -> MarginEvaluationResult:
    """Compute required margin and validate sufficiency via ``check_margin_pure``."""
    span_inr, exposure_inr = compute_position_margin_pure(
        option_signed_units=option_signed_units,
        option_strikes=option_strikes,
        option_is_call=option_is_call,
        option_expiry_ids=option_expiry_ids,
        hedge_signed_units=hedge_signed_units,
        underlying_spot=underlying_spot,
        margin_config=margin_config,
        option_is_expiry_day=option_is_expiry_day,
        as_of_date=as_of_date,
    )
    return check_margin_pure(
        required_span_inr=span_inr,
        required_exposure_inr=exposure_inr,
        available_margin_inr=max(0.0, float(available_margin_inr)),
        max_utilization_pct=margin_config.max_margin_utilization_pct,
        margin_buffer_inr=margin_config.margin_buffer_inr,
    )
