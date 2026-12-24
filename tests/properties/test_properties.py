"""Property-based tests (Hypothesis) for Black-76 pricing, IV solver, and pure metrics."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from ml.data_processing.pricing import (
    black76_greeks,
    black76_price,
    implied_volatility_black76,
)
from ml.evaluation.backtest.analytics.metrics import (
    compute_max_drawdown_pure,
    compute_sharpe_ratio_pure,
    compute_trade_metrics_pure,
)

# Bounded realistic domain strategies keeping Vega away from IEEE-754 underflow
_FWD_ST = st.floats(min_value=5000.0, max_value=50000.0, allow_nan=False, allow_infinity=False)
_MONEYNESS_ST = st.floats(min_value=0.75, max_value=1.35, allow_nan=False, allow_infinity=False)
_TENOR_ST = st.floats(min_value=5.0 / 365.0, max_value=2.0, allow_nan=False, allow_infinity=False)
_RATE_ST = st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False)
_VOL_ST = st.floats(min_value=0.05, max_value=1.20, allow_nan=False, allow_infinity=False)


@settings(max_examples=80, deadline=None)
@given(fwd=_FWD_ST, moneyness=_MONEYNESS_ST, tenor=_TENOR_ST, rate=_RATE_ST, vol=_VOL_ST)
def test_prop_black76_put_call_parity_and_no_arbitrage_bounds(
    fwd: float,
    moneyness: float,
    tenor: float,
    rate: float,
    vol: float,
) -> None:
    """Black-76 satisfies discounted put-call parity and intrinsic/upper price bounds."""
    strike = fwd * moneyness
    df = math.exp(-rate * tenor)

    c_px = float(black76_price(fwd, strike, tenor, rate, vol, True).item())
    p_px = float(black76_price(fwd, strike, tenor, rate, vol, False).item())

    # 1. Exact put-call parity
    parity_lhs = c_px - p_px
    parity_rhs = df * (fwd - strike)
    assert math.isclose(parity_lhs, parity_rhs, rel_tol=1e-10, abs_tol=1e-8)

    # 2. No-arbitrage bounds for calls and puts on futures
    call_lower = max(0.0, df * (fwd - strike))
    put_lower = max(0.0, df * (strike - fwd))
    assert call_lower - 1e-8 <= c_px <= df * fwd + 1e-8
    assert put_lower - 1e-8 <= p_px <= df * strike + 1e-8


@settings(max_examples=80, deadline=None)
@given(
    fwd=_FWD_ST,
    moneyness=_MONEYNESS_ST,
    tenor=_TENOR_ST,
    rate=_RATE_ST,
    vol=_VOL_ST,
    is_call=st.booleans(),
)
def test_prop_black76_greek_signs_and_bounds(
    fwd: float,
    moneyness: float,
    tenor: float,
    rate: float,
    vol: float,
    is_call: bool,
) -> None:
    """Call/put deltas respect discounted [0, df] / [-df, 0], gamma >= 0, and vega >= 0."""
    strike = fwd * moneyness
    df = math.exp(-rate * tenor)
    grk = black76_greeks(fwd, strike, tenor, rate, vol, is_call)

    delta = float(grk.delta.item())
    gamma = float(grk.gamma.item())
    vega = float(grk.vega.item())
    theta = float(grk.theta.item())

    assert math.isfinite(delta)
    assert math.isfinite(gamma)
    assert math.isfinite(vega)
    assert math.isfinite(theta)

    if is_call:
        assert -1e-12 <= delta <= df + 1e-12
    else:
        assert -df - 1e-12 <= delta <= 1e-12
    assert gamma >= -1e-15
    assert vega >= -1e-15


@settings(max_examples=60, deadline=None)
@given(
    fwd=_FWD_ST,
    moneyness=st.floats(min_value=0.82, max_value=1.18, allow_nan=False, allow_infinity=False),
    tenor=st.floats(min_value=10.0 / 365.0, max_value=1.5, allow_nan=False, allow_infinity=False),
    rate=_RATE_ST,
    vol=st.floats(min_value=0.08, max_value=1.00, allow_nan=False, allow_infinity=False),
    is_call=st.booleans(),
)
def test_prop_black76_iv_solver_round_trip(
    fwd: float,
    moneyness: float,
    tenor: float,
    rate: float,
    vol: float,
    is_call: bool,
) -> None:
    """Vectorized IV solver recovers input vol cleanly on liquid non-degenerate options."""
    strike = fwd * moneyness
    px = float(black76_price(fwd, strike, tenor, rate, vol, is_call).item())
    vega = float(black76_greeks(fwd, strike, tenor, rate, vol, is_call).vega.item())
    df = math.exp(-rate * tenor)
    intrinsic = df * max(fwd - strike if is_call else strike - fwd, 0.0)
    # Require exchange-tradable time value (>= 0.05 tick) and non-degenerate vega (>= 1.0)
    assume((px - intrinsic) >= 0.05 and vega >= 1.0)

    recovered = float(
        implied_volatility_black76(px, fwd, strike, tenor, rate, is_call).item()
    )

    assert math.isfinite(recovered)
    assert math.isclose(recovered, vol, rel_tol=1e-4, abs_tol=1e-4)
    reprice = float(black76_price(fwd, strike, tenor, rate, recovered, is_call).item())
    assert math.isclose(reprice, px, rel_tol=0.0, abs_tol=1e-5)


@settings(max_examples=80, deadline=None)
@given(
    returns_list=st.lists(
        st.floats(min_value=-0.15, max_value=0.15, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=120,
    ),
    scale=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_prop_metrics_drawdown_and_sharpe_scale_invariance(
    returns_list: list[float],
    scale: float,
) -> None:
    """Drawdowns lie in [0, 1], monotonic equity has 0 DD, Sharpe is scale-invariant (rf=0)."""
    r = np.asarray(returns_list, dtype=np.float64)
    eq = np.concatenate([np.array([1_000_000.0]), 1_000_000.0 * np.cumprod(1.0 + r)])

    max_dd, peak_i, trough_i, duration = compute_max_drawdown_pure(eq)
    assert 0.0 <= max_dd <= 1.0
    assert 0 <= peak_i <= trough_i < eq.size
    assert 0 <= duration <= r.size

    # Strictly non-negative increments never draw down
    pos_eq = np.concatenate([np.array([1_000_000.0]), 1_000_000.0 * np.cumprod(1.0 + np.abs(r))])
    pos_dd, _, _, pos_dur = compute_max_drawdown_pure(pos_eq)
    assert pos_dd == 0.0
    assert pos_dur == 0

    # Sharpe ratio with zero risk-free rate is invariant to positive return scaling
    if float(np.std(r, ddof=1)) > 1e-10 and float(np.max(np.abs(scale * r))) < 0.99:
        s1 = compute_sharpe_ratio_pure(r, risk_free_rate_annual=0.0, trading_days_per_year=252)
        s2 = compute_sharpe_ratio_pure(
            r * scale, risk_free_rate_annual=0.0, trading_days_per_year=252
        )
        assert math.isclose(s1, s2, rel_tol=1e-9, abs_tol=1e-9)


@settings(max_examples=80, deadline=None)
@given(
    trade_pnls=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=100,
    )
)
def test_prop_trade_metrics_consistency(trade_pnls: list[float]) -> None:
    """Trade counts partition cleanly, win_rate in [0, 1], profit_factor >= 0."""
    arr = np.asarray(trade_pnls, dtype=np.float64)
    tm = compute_trade_metrics_pure(arr)

    assert tm.num_trades == len(trade_pnls)
    assert tm.winning_trades + tm.losing_trades <= tm.num_trades
    assert 0.0 <= tm.win_rate <= 1.0
    assert tm.profit_factor >= 0.0
    assert tm.avg_win_inr >= 0.0
    assert tm.avg_loss_inr <= 0.0
    assert math.isclose(tm.expectancy_inr, float(np.mean(arr)), rel_tol=1e-9, abs_tol=1e-9)
