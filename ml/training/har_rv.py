"""HAR-RV volatility forecasting model (Corsi 2009) over daily, weekly, and monthly lags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

HAR_FEATURE_NAMES: tuple[str, str, str] = ("rv_daily", "rv_weekly", "rv_monthly")
_DEFAULT_STD_FLOOR: float = 1e-12


@dataclass(frozen=True, slots=True)
class HarRvConfig:
    """Configuration for HAR-RV feature lags, target horizon, and in-fold fitting."""

    weekly_lag: int = 5
    monthly_lag: int = 21
    horizon_days: int = 21
    ridge_alpha: float = 1e-6
    standardize: bool = True
    fit_in_log_space: bool = False
    min_forecast_vol: float = 1e-4

    def __post_init__(self) -> None:
        if self.weekly_lag < 2:
            raise ValueError("weekly_lag must be >= 2.")
        if self.monthly_lag <= self.weekly_lag:
            raise ValueError("monthly_lag must be > weekly_lag.")
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be >= 1.")
        if self.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative.")
        if self.min_forecast_vol <= 0.0:
            raise ValueError("min_forecast_vol must be positive.")


@dataclass(frozen=True, slots=True)
class FittedHarRvModel:
    """Immutable fitted HAR-RV parameters (scaler + regression coefficients) for a single fold."""

    intercept: float
    coefficients: npt.NDArray[np.float64]
    scaler_mean: npt.NDArray[np.float64]
    scaler_std: npt.NDArray[np.float64]
    standardize: bool
    fit_in_log_space: bool
    min_forecast_vol: float
    horizon_days: int


def build_har_features_pure(
    daily_rv: npt.ArrayLike,
    *,
    weekly_lag: int = 5,
    monthly_lag: int = 21,
) -> npt.NDArray[np.float64]:
    """Build strictly causal HAR-RV feature matrix ``[rv_daily, rv_weekly, rv_monthly]``.

    At index ``t``, uses ONLY ``daily_rv[t - monthly_lag + 1 : t + 1]``. Rows prior to
    having ``monthly_lag`` finite observations contain ``NaN``.
    """
    if weekly_lag < 2 or monthly_lag <= weekly_lag:
        raise ValueError("Require 2 <= weekly_lag < monthly_lag.")

    rv = np.asarray(daily_rv, dtype=np.float64)
    if rv.ndim != 1:
        raise ValueError(f"daily_rv must be 1D, got shape {rv.shape}.")

    n = rv.shape[0]
    features = np.full((n, 3), np.nan, dtype=np.float64)

    for t in range(monthly_lag - 1, n):
        m_win = rv[t - monthly_lag + 1 : t + 1]
        if not np.all(np.isfinite(m_win)):
            continue
        w_win = rv[t - weekly_lag + 1 : t + 1]
        features[t, 0] = float(rv[t])
        features[t, 1] = float(np.mean(w_win))
        features[t, 2] = float(np.mean(m_win))

    return features


def build_forward_rv_target_pure(
    daily_rv: npt.ArrayLike,
    horizon_days: int = 21,
) -> npt.NDArray[np.float64]:
    """Build forward ``horizon_days`` average realized volatility label ``y[t]``.

    At index ``t``, ``y[t] = mean(daily_rv[t + 1 : t + horizon_days + 1])``.
    Returns ``NaN`` when fewer than ``horizon_days`` future bars exist or any entry is non-finite.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")

    rv = np.asarray(daily_rv, dtype=np.float64)
    if rv.ndim != 1:
        raise ValueError(f"daily_rv must be 1D, got shape {rv.shape}.")

    n = rv.shape[0]
    target = np.full(n, np.nan, dtype=np.float64)
    for t in range(0, n - horizon_days):
        fut_win = rv[t + 1 : t + horizon_days + 1]
        if np.all(np.isfinite(fut_win)):
            target[t] = float(np.mean(fut_win))
    return target


def fit_har_rv_fold(
    x_train: npt.NDArray[np.float64],
    y_train: npt.NDArray[np.float64],
    config: HarRvConfig | None = None,
) -> FittedHarRvModel:
    """Fit HAR-RV parameters and optional feature scaler strictly on ``(x_train, y_train)``."""
    cfg = config if config is not None else HarRvConfig()
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)

    if x_arr.ndim != 2 or x_arr.shape[1] != 3:
        raise ValueError(f"x_train must have shape (N, 3), got {x_arr.shape}.")
    if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError(f"y_train shape {y_arr.shape} must match x_train rows {x_arr.shape[0]}.")

    valid = np.all(np.isfinite(x_arr), axis=1) & np.isfinite(y_arr) & (y_arr > 0.0)
    n_valid = int(np.sum(valid))
    if n_valid < 10:
        raise ValueError(f"Insufficient valid training samples for HAR-RV fit: {n_valid}.")

    xv = x_arr[valid]
    yv = y_arr[valid]
    if cfg.fit_in_log_space:
        xv = np.log(np.maximum(xv, cfg.min_forecast_vol))
        yv = np.log(np.maximum(yv, cfg.min_forecast_vol))

    if cfg.standardize:
        mean = np.mean(xv, axis=0)
        std = np.maximum(np.std(xv, axis=0, ddof=0), _DEFAULT_STD_FLOOR)
        x_scaled = (xv - mean) / std
    else:
        mean = np.zeros(3, dtype=np.float64)
        std = np.ones(3, dtype=np.float64)
        x_scaled = xv

    # Augmented ridge regression with unpenalized intercept
    n_obs = x_scaled.shape[0]
    design = np.column_stack([np.ones(n_obs, dtype=np.float64), x_scaled])
    if cfg.ridge_alpha > 0.0:
        reg = np.diag([0.0, cfg.ridge_alpha, cfg.ridge_alpha, cfg.ridge_alpha])
        gram = design.T @ design + reg
        rhs = design.T @ yv
        params = np.linalg.solve(gram, rhs)
    else:
        params, _, _, _ = np.linalg.lstsq(design, yv, rcond=None)

    return FittedHarRvModel(
        intercept=float(params[0]),
        coefficients=np.asarray(params[1:], dtype=np.float64),
        scaler_mean=np.asarray(mean, dtype=np.float64),
        scaler_std=np.asarray(std, dtype=np.float64),
        standardize=cfg.standardize,
        fit_in_log_space=cfg.fit_in_log_space,
        min_forecast_vol=cfg.min_forecast_vol,
        horizon_days=cfg.horizon_days,
    )


def predict_har_rv_fold(
    model: FittedHarRvModel,
    x_eval: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Generate causal out-of-sample RV forecasts using a fitted fold model."""
    x_arr = np.asarray(x_eval, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[1] != 3:
        raise ValueError(f"x_eval must have shape (N, 3), got {x_arr.shape}.")

    out = np.full(x_arr.shape[0], np.nan, dtype=np.float64)
    valid = np.all(np.isfinite(x_arr), axis=1)
    if not np.any(valid):
        return out

    xv = x_arr[valid]
    if model.fit_in_log_space:
        xv = np.log(np.maximum(xv, model.min_forecast_vol))

    if model.standardize:
        xv = (xv - model.scaler_mean) / model.scaler_std

    raw_pred = model.intercept + xv @ model.coefficients
    pred = np.exp(raw_pred) if model.fit_in_log_space else raw_pred
    out[valid] = np.maximum(pred, model.min_forecast_vol)
    return out
