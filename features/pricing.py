"""Pure vectorized Black-76 pricing, Greeks, implied volatility solver, and spot-BS diagnostics.

Design notes for Rust (PyO3) / C++20 porting:
    Every function in this module is stateless, has zero pandas or global state
    dependencies, and operates strictly over contiguous NumPy ``float64``/``bool``
    arrays (or scalar floats). The signatures map directly to FFI array kernels.

Black-76 vs Spot-Based Black-Scholes-Merton (BSM) divergence notes:
    1. Pricing variable: Black-76 prices directly on the futures/forward price ``F``
       for the contract's expiry ``T`` rather than spot ``S``. Using spot ``S``
       without full carry adjustment (``F = S * exp((r - q) * T)`` + basis)
       misprices options whenever ``r != q`` or basis is non-zero.
    2. Delta: Black-76 futures delta is ``dV/dF = exp(-r * T) * N(d1)`` (call) or
       ``exp(-r * T) * (N(d1) - 1)`` (put). Spot BSM delta is ``dV/dS = exp(-q * T) * N(d1)``,
       which differs by a factor of ``exp((r - q) * T)`` and assumes spot hedging
       rather than futures delta-hedging.
    3. Gamma: Black-76 futures gamma ``d^2V/dF^2`` differs from spot BSM gamma
       ``d^2V/dS^2`` by ``(F / S)^2 = exp(2 * (r - q) * T)``.
    4. Theta: Holding ``F`` fixed, Black-76 theta includes ``+r * V`` from unwinding
       present-value discounting ``exp(-r * T)`` on an unfunded futures-quoted
       payoff, whereas spot BSM holds ``S`` fixed and includes carry ``(r - q) * F * delta_F``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr

from configs.schemas import PricingConfig

_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_VEGA_NEWTON_FLOOR: float = 1e-12
_BOUNDARY_ABS_TOL: float = 1e-12


@dataclass(frozen=True, slots=True)
class Black76Greeks:
    """Container for vectorized Black-76 option Greeks (all shapes match broadcast inputs)."""

    delta: npt.NDArray[np.float64]
    gamma: npt.NDArray[np.float64]
    theta: npt.NDArray[np.float64]
    theta_per_day: npt.NDArray[np.float64]
    vega: npt.NDArray[np.float64]
    vega_per_pct: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SpotVsBlack76Divergence:
    """Diagnostic summary quantifying where spot-based BS diverges from Black-76."""

    max_abs_price_diff_naive_spot: float
    max_abs_delta_diff: float
    max_abs_gamma_diff: float
    max_abs_theta_diff: float
    diverges_mask: npt.NDArray[np.bool_]


def _norm_pdf(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Standard normal probability density function."""
    return np.asarray(_INV_SQRT_2PI * np.exp(-0.5 * x * x), dtype=np.float64)


def _norm_cdf(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Standard normal cumulative distribution function."""
    return np.asarray(ndtr(x), dtype=np.float64)


def _broadcast_float_and_bool(
    *float_args: npt.ArrayLike,
    bool_arg: npt.ArrayLike,
) -> tuple[list[npt.NDArray[np.float64]], npt.NDArray[np.bool_]]:
    """Broadcast float arrays together with a boolean call/put mask."""
    float_arrays = [np.asarray(arg, dtype=np.float64) for arg in float_args]
    bool_array = np.asarray(bool_arg, dtype=np.bool_)
    broadcasted = np.broadcast_arrays(*float_arrays, bool_array)
    out_floats = [np.asarray(arr, dtype=np.float64) for arr in broadcasted[:-1]]
    out_bool = np.asarray(broadcasted[-1], dtype=np.bool_)
    return out_floats, out_bool


def black76_price(
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    vol: npt.ArrayLike,
    is_call: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Compute vectorized Black-76 European option prices on the forward/futures price ``F``.

    Args:
        forward: Futures or forward price ``F > 0``.
        strike: Option strike price ``K > 0``.
        time_to_expiry_years: Time to expiry in years ``T >= 0``.
        risk_free_rate: Continuously compounded annualized risk-free rate ``r``.
        vol: Annualized implied volatility ``sigma > 0``.
        is_call: Boolean array/mask (``True`` for CE/call, ``False`` for PE/put).

    Returns:
        Array of Black-76 option prices; invalid domain entries (non-positive
        ``F``, ``K``, ``vol`` or non-finite inputs) yield ``NaN``. At ``T <= 0``,
        returns undiscounted intrinsic value ``max(F - K, 0)`` or ``max(K - F, 0)``.
    """
    (f_arr, k_arr, t_arr, r_arr, v_arr), call_arr = _broadcast_float_and_bool(
        forward, strike, time_to_expiry_years, risk_free_rate, vol, bool_arg=is_call
    )

    out = np.full(f_arr.shape, np.nan, dtype=np.float64)
    finite_domain = (
        np.isfinite(f_arr)
        & np.isfinite(k_arr)
        & np.isfinite(t_arr)
        & np.isfinite(r_arr)
        & np.isfinite(v_arr)
        & (f_arr > 0.0)
        & (k_arr > 0.0)
        & (v_arr > 0.0)
    )

    expired_mask = finite_domain & (t_arr <= 0.0)
    if np.any(expired_mask):
        intrinsic = np.where(
            call_arr[expired_mask],
            np.maximum(f_arr[expired_mask] - k_arr[expired_mask], 0.0),
            np.maximum(k_arr[expired_mask] - f_arr[expired_mask], 0.0),
        )
        out[expired_mask] = intrinsic

    active = finite_domain & (t_arr > 0.0)
    if np.any(active):
        f_a = f_arr[active]
        k_a = k_arr[active]
        t_a = t_arr[active]
        r_a = r_arr[active]
        v_a = v_arr[active]
        c_a = call_arr[active]

        df = np.exp(-r_a * t_a)
        sqrt_t = np.sqrt(t_a)
        vol_sqrt_t = v_a * sqrt_t
        d1 = (np.log(f_a / k_a) + 0.5 * v_a * v_a * t_a) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        call_px = df * (f_a * _norm_cdf(d1) - k_a * _norm_cdf(d2))
        put_px = df * (k_a * _norm_cdf(-d2) - f_a * _norm_cdf(-d1))
        out[active] = np.where(c_a, call_px, put_px)

    return out


def black76_greeks(
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    vol: npt.ArrayLike,
    is_call: npt.ArrayLike,
    *,
    calendar_days_per_year: int = 365,
) -> Black76Greeks:
    """Compute vectorized Black-76 Greeks (delta, gamma, theta, vega) w.r.t. forward ``F``.

    Note:
        ``delta`` and ``gamma`` are derivatives with respect to the futures/forward
        price ``F`` (not spot ``S``), which is the exact hedge ratio when delta-hedging
        with index futures. ``vega`` is ``dV/d(sigma)`` per unit (1.00) volatility, and
        ``vega_per_pct`` is ``vega / 100.0``. ``theta`` is ``dV/dt = -dV/dT`` annualized,
        and ``theta_per_day`` divides by ``calendar_days_per_year``.
    """
    if calendar_days_per_year <= 0:
        raise ValueError("calendar_days_per_year must be positive.")

    (f_arr, k_arr, t_arr, r_arr, v_arr), call_arr = _broadcast_float_and_bool(
        forward, strike, time_to_expiry_years, risk_free_rate, vol, bool_arg=is_call
    )

    shape = f_arr.shape
    delta = np.full(shape, np.nan, dtype=np.float64)
    gamma = np.full(shape, np.nan, dtype=np.float64)
    theta = np.full(shape, np.nan, dtype=np.float64)
    vega = np.full(shape, np.nan, dtype=np.float64)

    finite_domain = (
        np.isfinite(f_arr)
        & np.isfinite(k_arr)
        & np.isfinite(t_arr)
        & np.isfinite(r_arr)
        & np.isfinite(v_arr)
        & (f_arr > 0.0)
        & (k_arr > 0.0)
        & (v_arr > 0.0)
    )

    expired_mask = finite_domain & (t_arr <= 0.0)
    if np.any(expired_mask):
        f_e = f_arr[expired_mask]
        k_e = k_arr[expired_mask]
        c_e = call_arr[expired_mask]
        delta[expired_mask] = np.where(
            c_e,
            np.where(f_e > k_e, 1.0, 0.0),
            np.where(k_e > f_e, -1.0, 0.0),
        )
        gamma[expired_mask] = 0.0
        theta[expired_mask] = 0.0
        vega[expired_mask] = 0.0

    active = finite_domain & (t_arr > 0.0)
    if np.any(active):
        f_a = f_arr[active]
        k_a = k_arr[active]
        t_a = t_arr[active]
        r_a = r_arr[active]
        v_a = v_arr[active]
        c_a = call_arr[active]

        df = np.exp(-r_a * t_a)
        sqrt_t = np.sqrt(t_a)
        vol_sqrt_t = v_a * sqrt_t
        d1 = (np.log(f_a / k_a) + 0.5 * v_a * v_a * t_a) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t

        nd1 = _norm_cdf(d1)
        nd2 = _norm_cdf(d2)
        n_minus_d1 = _norm_cdf(-d1)
        n_minus_d2 = _norm_cdf(-d2)
        pdf_d1 = _norm_pdf(d1)

        delta_a = np.where(c_a, df * nd1, -df * n_minus_d1)
        gamma_a = (df * pdf_d1) / (f_a * vol_sqrt_t)
        vega_a = f_a * df * pdf_d1 * sqrt_t

        call_px_a = df * (f_a * nd1 - k_a * nd2)
        put_px_a = df * (k_a * n_minus_d2 - f_a * n_minus_d1)
        option_px_a = np.where(c_a, call_px_a, put_px_a)

        # Black-76 theta holding F fixed: dV/dt = -dV/dT = -(df*F*n(d1)*vol)/(2*sqrt(T)) + r*V
        theta_a = -(df * f_a * pdf_d1 * v_a) / (2.0 * sqrt_t) + r_a * option_px_a

        delta[active] = delta_a
        gamma[active] = gamma_a
        theta[active] = theta_a
        vega[active] = vega_a

    return Black76Greeks(
        delta=delta,
        gamma=gamma,
        theta=theta,
        theta_per_day=theta / float(calendar_days_per_year),
        vega=vega,
        vega_per_pct=vega / 100.0,
    )


def implied_volatility_black76(
    market_price: npt.ArrayLike,
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    is_call: npt.ArrayLike,
    *,
    initial_guess: float = 0.18,
    tol: float = 1e-7,
    max_newton_iter: int = 25,
    min_vol: float = 1e-4,
    max_vol: float = 5.0,
    max_bisection_iter: int = 60,
) -> npt.NDArray[np.float64]:
    """Vectorized Black-76 implied volatility solver using safeguarded Newton + bisection fallback.

    Checks no-arbitrage bounds against ``min_vol`` and ``max_vol`` first, runs
    safeguarded Newton-Raphson iterations inside the live bracket ``[lo, hi]``,
    falls back to bisection whenever vega is near zero or a Newton proposal leaves
    the bracket, and finishes any remaining unconverged brackets via bisection.
    Returns ``NaN`` for expired, invalid, or arbitrage-violating prices.
    """
    if not (0.0 < min_vol < initial_guess < max_vol):
        raise ValueError("Must satisfy 0 < min_vol < initial_guess < max_vol.")
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_newton_iter < 1 or max_bisection_iter < 1:
        raise ValueError("Iteration limits must be >= 1.")

    (px_arr, f_arr, k_arr, t_arr, r_arr), call_arr = _broadcast_float_and_bool(
        market_price, forward, strike, time_to_expiry_years, risk_free_rate, bool_arg=is_call
    )

    out = np.full(px_arr.shape, np.nan, dtype=np.float64)
    candidate = (
        np.isfinite(px_arr)
        & np.isfinite(f_arr)
        & np.isfinite(k_arr)
        & np.isfinite(t_arr)
        & np.isfinite(r_arr)
        & (px_arr > 0.0)
        & (f_arr > 0.0)
        & (k_arr > 0.0)
        & (t_arr > 0.0)
    )
    if not np.any(candidate):
        return out

    idx_cand = np.flatnonzero(candidate)
    px_c = px_arr.ravel()[idx_cand]
    f_c = f_arr.ravel()[idx_cand]
    k_c = k_arr.ravel()[idx_cand]
    t_c = t_arr.ravel()[idx_cand]
    r_c = r_arr.ravel()[idx_cand]
    c_c = call_arr.ravel()[idx_cand]

    df_c = np.exp(-r_c * t_c)
    lb_c = df_c * np.where(c_c, np.maximum(f_c - k_c, 0.0), np.maximum(k_c - f_c, 0.0))
    ub_c = df_c * np.where(c_c, f_c, k_c)

    no_arb = (px_c > lb_c + _BOUNDARY_ABS_TOL) & (px_c < ub_c - _BOUNDARY_ABS_TOL)
    if not np.any(no_arb):
        return out

    idx_arb = idx_cand[no_arb]
    px_v = px_c[no_arb]
    f_v = f_c[no_arb]
    k_v = k_c[no_arb]
    t_v = t_c[no_arb]
    r_v = r_c[no_arb]
    c_v = c_c[no_arb]

    lo = np.full(px_v.shape, min_vol, dtype=np.float64)
    hi = np.full(px_v.shape, max_vol, dtype=np.float64)
    px_lo = black76_price(f_v, k_v, t_v, r_v, lo, c_v)
    px_hi = black76_price(f_v, k_v, t_v, r_v, hi, c_v)

    solved = np.full(px_v.shape, np.nan, dtype=np.float64)
    at_lo = np.abs(px_v - px_lo) <= tol
    at_hi = np.abs(px_v - px_hi) <= tol
    solved[at_lo] = min_vol
    solved[at_hi] = max_vol

    bracketed = (~at_lo) & (~at_hi) & (px_v > px_lo) & (px_v < px_hi)
    if np.any(bracketed):
        idx_b = np.flatnonzero(bracketed)
        px_b = px_v[idx_b]
        f_b = f_v[idx_b]
        k_b = k_v[idx_b]
        t_b = t_v[idx_b]
        r_b = r_v[idx_b]
        c_b = c_v[idx_b]

        lo_b = lo[idx_b].copy()
        hi_b = hi[idx_b].copy()
        sigma_b = np.full(idx_b.shape, initial_guess, dtype=np.float64)
        active = np.ones(idx_b.shape, dtype=np.bool_)

        # Safeguarded Newton-Raphson iterations
        for _ in range(max_newton_iter):
            if not np.any(active):
                break
            act_idx = np.flatnonzero(active)
            f_a = f_b[act_idx]
            k_a = k_b[act_idx]
            t_a = t_b[act_idx]
            r_a = r_b[act_idx]
            c_a = c_b[act_idx]
            sig_a = sigma_b[act_idx]

            df_a = np.exp(-r_a * t_a)
            sqrt_t_a = np.sqrt(t_a)
            vol_sqrt_t_a = sig_a * sqrt_t_a
            d1_a = (np.log(f_a / k_a) + 0.5 * sig_a * sig_a * t_a) / vol_sqrt_t_a
            d2_a = d1_a - vol_sqrt_t_a

            call_px_a = df_a * (f_a * _norm_cdf(d1_a) - k_a * _norm_cdf(d2_a))
            put_px_a = df_a * (k_a * _norm_cdf(-d2_a) - f_a * _norm_cdf(-d1_a))
            model_px_a = np.where(c_a, call_px_a, put_px_a)
            diff_a = model_px_a - px_b[act_idx]

            conv_local = np.abs(diff_a) <= tol
            if np.any(conv_local):
                active[act_idx[conv_local]] = False

            rem_local = ~conv_local
            if not np.any(rem_local):
                break

            rem_idx = act_idx[rem_local]
            diff_rem = diff_a[rem_local]
            sig_rem = sig_a[rem_local]
            lo_rem = np.where(diff_rem < 0.0, np.maximum(lo_b[rem_idx], sig_rem), lo_b[rem_idx])
            hi_rem = np.where(diff_rem > 0.0, np.minimum(hi_b[rem_idx], sig_rem), hi_b[rem_idx])
            lo_b[rem_idx] = lo_rem
            hi_b[rem_idx] = hi_rem

            vega_rem = (
                f_a[rem_local]
                * df_a[rem_local]
                * _norm_pdf(d1_a[rem_local])
                * sqrt_t_a[rem_local]
            )
            safe_vega = np.where(vega_rem > _VEGA_NEWTON_FLOOR, vega_rem, 1.0)
            newton_cand = sig_rem - diff_rem / safe_vega
            use_newton = (
                (vega_rem > _VEGA_NEWTON_FLOOR)
                & (newton_cand > lo_rem)
                & (newton_cand < hi_rem)
            )
            sigma_b[rem_idx] = np.where(use_newton, newton_cand, 0.5 * (lo_rem + hi_rem))

        # Pure bisection fallback for any deep-wing/stalled elements still active
        if np.any(active):
            for _ in range(max_bisection_iter):
                if not np.any(active):
                    break
                act_idx = np.flatnonzero(active)
                mid = 0.5 * (lo_b[act_idx] + hi_b[act_idx])
                mid_px = black76_price(
                    f_b[act_idx], k_b[act_idx], t_b[act_idx], r_b[act_idx], mid, c_b[act_idx]
                )
                diff_m = mid_px - px_b[act_idx]
                sigma_b[act_idx] = mid

                done_m = (np.abs(diff_m) <= tol) | ((hi_b[act_idx] - lo_b[act_idx]) <= tol)
                if np.any(done_m):
                    active[act_idx[done_m]] = False

                rem_m = ~done_m
                if np.any(rem_m):
                    rem_idx = act_idx[rem_m]
                    diff_rm = diff_m[rem_m]
                    mid_rm = mid[rem_m]
                    lo_b[rem_idx] = np.where(diff_rm < 0.0, mid_rm, lo_b[rem_idx])
                    hi_b[rem_idx] = np.where(diff_rm > 0.0, mid_rm, hi_b[rem_idx])

        solved[idx_b] = sigma_b

    out_flat = out.ravel()
    out_flat[idx_arb] = solved
    return out


def implied_volatility_from_config(
    market_price: npt.ArrayLike,
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    is_call: npt.ArrayLike,
    pricing_config: PricingConfig,
) -> npt.NDArray[np.float64]:
    """Convenience wrapper binding ``PricingConfig`` solver tolerances and rate."""
    return implied_volatility_black76(
        market_price=market_price,
        forward=forward,
        strike=strike,
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=pricing_config.risk_free_rate,
        is_call=is_call,
        initial_guess=pricing_config.iv_solver_initial_guess,
        tol=pricing_config.iv_solver_tol,
        max_newton_iter=pricing_config.iv_solver_max_newton_iter,
        min_vol=pricing_config.iv_solver_min_vol,
        max_vol=pricing_config.iv_solver_max_vol,
    )


def compare_black76_vs_spot_bs(
    spot: npt.ArrayLike,
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    dividend_yield: npt.ArrayLike,
    vol: npt.ArrayLike,
    is_call: npt.ArrayLike,
    *,
    divergence_tol: float = 1e-4,
) -> SpotVsBlack76Divergence:
    """Flag and measure where spot-based Black-Scholes differs from Black-76.

    Evaluates two common spot-BS discrepancies:
    1. Naive spot BS plugging ``S`` in place of ``F`` (ignoring carry/basis).
    2. Carry-adjusted spot BSM ``dV/dS``, ``d^2V/dS^2``, and ``-dV/dT`` holding ``S``
       fixed vs Black-76 futures Greeks holding ``F`` fixed.
    """
    (s_arr, f_arr, k_arr, t_arr, r_arr), call_arr = _broadcast_float_and_bool(
        spot, forward, strike, time_to_expiry_years, risk_free_rate, bool_arg=is_call
    )
    q_arr = np.broadcast_to(np.asarray(dividend_yield, dtype=np.float64), s_arr.shape)
    v_arr = np.broadcast_to(np.asarray(vol, dtype=np.float64), s_arr.shape)

    b76_px = black76_price(f_arr, k_arr, t_arr, r_arr, v_arr, call_arr)
    b76_grk = black76_greeks(f_arr, k_arr, t_arr, r_arr, v_arr, call_arr)

    # Naive spot BS (q=0, substituting spot S directly without forward carry)
    naive_spot_px = np.full(s_arr.shape, np.nan, dtype=np.float64)
    active = (
        np.isfinite(s_arr)
        & np.isfinite(f_arr)
        & np.isfinite(k_arr)
        & np.isfinite(t_arr)
        & np.isfinite(v_arr)
        & (s_arr > 0.0)
        & (f_arr > 0.0)
        & (k_arr > 0.0)
        & (t_arr > 0.0)
        & (v_arr > 0.0)
    )

    spot_bs_delta = np.full(s_arr.shape, np.nan, dtype=np.float64)
    spot_bs_gamma = np.full(s_arr.shape, np.nan, dtype=np.float64)
    spot_bs_theta = np.full(s_arr.shape, np.nan, dtype=np.float64)

    if np.any(active):
        s_a = s_arr[active]
        f_a = f_arr[active]
        k_a = k_arr[active]
        t_a = t_arr[active]
        r_a = r_arr[active]
        q_a = q_arr[active]
        v_a = v_arr[active]
        c_a = call_arr[active]

        df_r = np.exp(-r_a * t_a)
        sqrt_t = np.sqrt(t_a)
        vol_sqrt_t = v_a * sqrt_t

        # 1) Naive spot BS price (r only, using S instead of F)
        d1_naive = (np.log(s_a / k_a) + (r_a + 0.5 * v_a * v_a) * t_a) / vol_sqrt_t
        d2_naive = d1_naive - vol_sqrt_t
        naive_c = s_a * _norm_cdf(d1_naive) - k_a * df_r * _norm_cdf(d2_naive)
        naive_p = k_a * df_r * _norm_cdf(-d2_naive) - s_a * _norm_cdf(-d1_naive)
        naive_spot_px[active] = np.where(c_a, naive_c, naive_p)

        # 2) Carry-adjusted spot BSM Greeks along F/S ratio
        carry_ratio = f_a / s_a
        spot_bs_delta[active] = b76_grk.delta[active] * carry_ratio
        spot_bs_gamma[active] = b76_grk.gamma[active] * (carry_ratio * carry_ratio)
        spot_bs_theta[active] = b76_grk.theta[active] - (r_a - q_a) * f_a * b76_grk.delta[active]

    price_diff = np.abs(naive_spot_px - b76_px)
    delta_diff = np.abs(spot_bs_delta - b76_grk.delta)
    gamma_diff = np.abs(spot_bs_gamma - b76_grk.gamma)
    theta_diff = np.abs(spot_bs_theta - b76_grk.theta)

    diverges = (
        (np.nan_to_num(price_diff, nan=0.0) > divergence_tol)
        | (np.nan_to_num(delta_diff, nan=0.0) > divergence_tol)
        | (np.nan_to_num(theta_diff, nan=0.0) > divergence_tol)
    )

    return SpotVsBlack76Divergence(
        max_abs_price_diff_naive_spot=float(np.nanmax(price_diff)) if np.any(active) else 0.0,
        max_abs_delta_diff=float(np.nanmax(delta_diff)) if np.any(active) else 0.0,
        max_abs_gamma_diff=float(np.nanmax(gamma_diff)) if np.any(active) else 0.0,
        max_abs_theta_diff=float(np.nanmax(theta_diff)) if np.any(active) else 0.0,
        diverges_mask=diverges,
    )
