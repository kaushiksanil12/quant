"""Tests for Black-76 pricing, vectorized Greeks, IV solver, and spot-BS divergence flags."""

from __future__ import annotations

import numpy as np
import pytest

from configs import StrategyConfig
from features import (
    black76_greeks,
    black76_price,
    compare_black76_vs_spot_bs,
    implied_volatility_black76,
    implied_volatility_from_config,
)


def test_black76_put_call_parity() -> None:
    forwards = np.array([23500.0, 24000.0, 24500.0, 25000.0])
    strikes = np.array([24000.0, 24000.0, 23800.0, 25500.0])
    tenors = np.array([7.0 / 365.0, 30.0 / 365.0, 45.0 / 365.0, 90.0 / 365.0])
    r = 0.065
    vols = np.array([0.12, 0.18, 0.24, 0.30])

    calls = black76_price(forwards, strikes, tenors, r, vols, True)
    puts = black76_price(forwards, strikes, tenors, r, vols, False)
    rhs = np.exp(-r * tenors) * (forwards - strikes)

    np.testing.assert_allclose(calls - puts, rhs, rtol=0.0, atol=1e-10)


def test_black76_greeks_match_finite_differences() -> None:
    forwards = np.array([24000.0, 24000.0, 24250.0, 23750.0])
    strikes = np.array([24000.0, 23500.0, 24500.0, 24000.0])
    tenors = np.array([30.0 / 365.0, 45.0 / 365.0, 21.0 / 365.0, 60.0 / 365.0])
    r = 0.065
    vols = np.array([0.16, 0.20, 0.14, 0.25])
    is_call = np.array([True, False, True, False])

    greeks = black76_greeks(
        forwards, strikes, tenors, r, vols, is_call, calendar_days_per_year=365
    )

    h_f = 1e-2
    px_f_up = black76_price(forwards + h_f, strikes, tenors, r, vols, is_call)
    px_f_mid = black76_price(forwards, strikes, tenors, r, vols, is_call)
    px_f_dn = black76_price(forwards - h_f, strikes, tenors, r, vols, is_call)
    fd_delta = (px_f_up - px_f_dn) / (2.0 * h_f)
    fd_gamma = (px_f_up - 2.0 * px_f_mid + px_f_dn) / (h_f * h_f)

    h_v = 1e-5
    fd_vega = (
        black76_price(forwards, strikes, tenors, r, vols + h_v, is_call)
        - black76_price(forwards, strikes, tenors, r, vols - h_v, is_call)
    ) / (2.0 * h_v)

    h_t = 1e-5
    # Theta is dV/dt = -dV/dT holding forward F fixed
    fd_theta = (
        black76_price(forwards, strikes, tenors - h_t, r, vols, is_call)
        - black76_price(forwards, strikes, tenors + h_t, r, vols, is_call)
    ) / (2.0 * h_t)

    np.testing.assert_allclose(greeks.delta, fd_delta, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(greeks.gamma, fd_gamma, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(greeks.vega, fd_vega, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(greeks.theta, fd_theta, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(greeks.theta_per_day * 365.0, greeks.theta, atol=1e-10)
    np.testing.assert_allclose(greeks.vega_per_pct * 100.0, greeks.vega, atol=1e-10)

    # Check call/put Greek relationships from put-call parity
    c_grk = black76_greeks(forwards, strikes, tenors, r, vols, True)
    p_grk = black76_greeks(forwards, strikes, tenors, r, vols, False)
    c_px = black76_price(forwards, strikes, tenors, r, vols, True)
    p_px = black76_price(forwards, strikes, tenors, r, vols, False)
    np.testing.assert_allclose(c_grk.delta - p_grk.delta, np.exp(-r * tenors), atol=1e-10)
    np.testing.assert_allclose(c_grk.gamma, p_grk.gamma, atol=1e-12)
    np.testing.assert_allclose(c_grk.vega, p_grk.vega, atol=1e-10)
    np.testing.assert_allclose(c_grk.theta - p_grk.theta, r * (c_px - p_px), atol=1e-10)


def test_iv_round_trip_and_bisection_fallback(default_strategy_config: StrategyConfig) -> None:
    rng = np.random.default_rng(123)
    n = 120
    forwards = rng.uniform(23000.0, 25000.0, size=n)
    strikes = forwards * rng.uniform(0.85, 1.15, size=n)
    tenors = rng.uniform(3.0 / 365.0, 180.0 / 365.0, size=n)
    true_vols = rng.uniform(0.06, 1.25, size=n)
    is_call = rng.integers(0, 2, size=n).astype(np.bool_)

    r = default_strategy_config.pricing.risk_free_rate
    prices = black76_price(forwards, strikes, tenors, r, true_vols, is_call)
    solved_iv = implied_volatility_from_config(
        market_price=prices,
        forward=forwards,
        strike=strikes,
        time_to_expiry_years=tenors,
        is_call=is_call,
        pricing_config=default_strategy_config.pricing,
    )
    re_priced = black76_price(forwards, strikes, tenors, r, solved_iv, is_call)

    np.testing.assert_allclose(re_priced, prices, rtol=0.0, atol=1e-6)
    # Tight vol accuracy where vega is non-trivial
    greeks = black76_greeks(forwards, strikes, tenors, r, true_vols, is_call)
    meaningful_vega = greeks.vega > 1.0
    assert np.any(meaningful_vega)
    np.testing.assert_allclose(solved_iv[meaningful_vega], true_vols[meaningful_vega], atol=1e-6)

    # Extreme deep-OTM short-dated contract where vega at initial_guess=0.18 underflows -> bisection
    wing_f = np.array([24000.0])
    wing_k = np.array([29000.0])
    wing_t = np.array([7.0 / 365.0])
    wing_vol = np.array([0.75])
    wing_px = black76_price(wing_f, wing_k, wing_t, 0.065, wing_vol, np.array([True]))
    wing_iv = implied_volatility_black76(
        wing_px, wing_f, wing_k, wing_t, 0.065, np.array([True]), tol=1e-7, max_newton_iter=20
    )
    wing_re_px = black76_price(wing_f, wing_k, wing_t, 0.065, wing_iv, np.array([True]))
    np.testing.assert_allclose(wing_iv, wing_vol, atol=1e-6)
    np.testing.assert_allclose(wing_re_px, wing_px, atol=1e-7)


def test_iv_solver_rejects_arbitrage_and_expired_contracts() -> None:
    f = np.array([24000.0, 24000.0, 24000.0, 24000.0])
    k = np.array([23500.0, 24000.0, 24000.0, 24000.0])
    t = np.array([30.0 / 365.0, 30.0 / 365.0, 0.0, 30.0 / 365.0])
    r = 0.065
    is_call = np.array([True, True, True, True])

    df = float(np.exp(-r * (30.0 / 365.0)))
    below_intrinsic = df * (24000.0 - 23500.0) - 5.0
    above_forward = df * 24000.0 + 10.0
    valid_px = black76_price(24000.0, 24000.0, 30.0 / 365.0, r, 0.18, True).item()

    ivs = implied_volatility_black76(
        market_price=np.array([below_intrinsic, above_forward, 100.0, valid_px]),
        forward=f,
        strike=k,
        time_to_expiry_years=t,
        risk_free_rate=r,
        is_call=is_call,
    )
    assert np.isnan(ivs[0])
    assert np.isnan(ivs[1])
    assert np.isnan(ivs[2])
    assert ivs[3] == pytest.approx(0.18, abs=1e-7)


def test_spot_bs_divergence_diagnostic_flags_differences() -> None:
    spot = np.array([24000.0, 24000.0])
    r = 0.065
    q = 0.012
    tenors = np.array([30.0 / 365.0, 60.0 / 365.0])
    forward = spot * np.exp((r - q) * tenors)
    strikes = np.array([24000.0, 24500.0])
    vols = np.array([0.16, 0.18])
    is_call = np.array([True, False])

    div = compare_black76_vs_spot_bs(
        spot=spot,
        forward=forward,
        strike=strikes,
        time_to_expiry_years=tenors,
        risk_free_rate=r,
        dividend_yield=q,
        vol=vols,
        is_call=is_call,
        divergence_tol=1e-4,
    )
    assert np.all(div.diverges_mask)
    assert div.max_abs_price_diff_naive_spot > 1.0
    assert div.max_abs_delta_diff > 1e-3
    assert div.max_abs_theta_diff > 10.0
