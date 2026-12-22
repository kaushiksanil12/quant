"""Step 2: 1-day intraday HAR-RV model (har_rv_h1) and ATM IV ratio filter.

Uses 5-minute log returns within a session to compute daily realized variance:
    RV_t = sum(r_{t, i}^2)
Annualized realized volatility matches ATM IV units:
    RV_ann_t = sqrt(RV_t * trading_days_per_year)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import log, sqrt

import numpy as np

TRADING_DAYS_PER_YEAR: float = 252.0


@dataclass(frozen=True, slots=True)
class HarRvH1Params:
    """OLS coefficients for HAR-RV-h1: RV_{t+1} = b0 + b_d*RV_d + b_w*RV_w + b_m*RV_m."""

    intercept: float
    beta_daily: float
    beta_weekly: float
    beta_monthly: float
    n_obs: int


@dataclass(frozen=True, slots=True)
class VolGateDecision:
    """Decision from the weekly ATM IV cheapness gate."""

    allow_entry: bool
    rv_h1_forecast_ann: float
    weekly_atm_iv: float
    rv_to_iv_ratio: float
    reason: str


def realized_variance_from_5m_prices(prices: Sequence[float]) -> float:
    """Compute session realized variance RV_t = sum(log(P_i / P_{i-1})^2)."""
    if len(prices) < 2:
        return 0.0
    rv = 0.0
    for prev, curr in pairwise(prices):
        if prev > 0.0 and curr > 0.0:
            r = log(curr / prev)
            rv += r * r
    return rv


def annualize_rv(rv_daily: float, trading_days: float = TRADING_DAYS_PER_YEAR) -> float:
    """Convert daily realized variance to annualized volatility decimal (e.g. 0.16)."""
    if rv_daily <= 0.0:
        return 0.0
    return sqrt(rv_daily * trading_days)


def _build_har_matrix(rv_series: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) for HAR-RV-h1 with strict causal lags (no look-ahead)."""
    arr = np.asarray(rv_series, dtype=np.float64)
    if arr.size < 24:
        raise ValueError("Need at least 24 daily RV observations to fit har_rv_h1.")

    rows_x: list[list[float]] = []
    rows_y: list[float] = []
    for t in range(21, arr.size - 1):
        rv_d = float(arr[t])
        rv_w = float(np.mean(arr[t - 4 : t + 1]))
        rv_m = float(np.mean(arr[t - 21 : t + 1]))
        rows_x.append([1.0, rv_d, rv_w, rv_m])
        rows_y.append(float(arr[t + 1]))
    return np.asarray(rows_x, dtype=np.float64), np.asarray(rows_y, dtype=np.float64)


def fit_har_rv_h1(daily_rv_series: Sequence[float]) -> HarRvH1Params:
    """Fit har_rv_h1 via ordinary least squares on historical daily RV."""
    x, y = _build_har_matrix(daily_rv_series)
    coefs, *_ = np.linalg.lstsq(x, y, rcond=None)
    return HarRvH1Params(
        intercept=float(coefs[0]),
        beta_daily=float(coefs[1]),
        beta_weekly=float(coefs[2]),
        beta_monthly=float(coefs[3]),
        n_obs=int(y.size),
    )


def predict_har_rv_h1_ann(
    params: HarRvH1Params,
    recent_daily_rv: Sequence[float],
    trading_days: float = TRADING_DAYS_PER_YEAR,
) -> float:
    """Predict next-day annualized volatility from the latest 22 daily RV values."""
    if len(recent_daily_rv) < 22:
        raise ValueError("Need at least 22 trailing daily RV observations to predict.")
    arr = np.asarray(recent_daily_rv[-22:], dtype=np.float64)
    rv_d = float(arr[-1])
    rv_w = float(np.mean(arr[-5:]))
    rv_m = float(np.mean(arr))
    pred_rv = (
        params.intercept
        + params.beta_daily * rv_d
        + params.beta_weekly * rv_w
        + params.beta_monthly * rv_m
    )
    return annualize_rv(max(pred_rv, 0.0), trading_days=trading_days)


def evaluate_vol_cheapness_gate(
    rv_h1_forecast_ann: float,
    weekly_atm_iv: float,
    min_ratio: float = 1.0,
) -> VolGateDecision:
    """Allow long-option entries only when RV_hat_h1 / weekly_ATM_IV > min_ratio."""
    if weekly_atm_iv <= 0.0:
        return VolGateDecision(
            allow_entry=False,
            rv_h1_forecast_ann=rv_h1_forecast_ann,
            weekly_atm_iv=weekly_atm_iv,
            rv_to_iv_ratio=0.0,
            reason="invalid_weekly_atm_iv",
        )
    ratio = rv_h1_forecast_ann / weekly_atm_iv
    allow = ratio > min_ratio
    return VolGateDecision(
        allow_entry=allow,
        rv_h1_forecast_ann=round(rv_h1_forecast_ann, 6),
        weekly_atm_iv=round(weekly_atm_iv, 6),
        rv_to_iv_ratio=round(ratio, 6),
        reason="vol_cheap_pass" if allow else "iv_expensive_block",
    )
