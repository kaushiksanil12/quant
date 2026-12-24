"""Baseline realized volatility forecasting models (Naive Last-RV and EWMA)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_DEFAULT_LAMBDA_GRID: tuple[float, ...] = (0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98)


@dataclass(frozen=True, slots=True)
class NaiveLastRvModel:
    """Naive random-walk volatility baseline predicting the latest observed RV."""

    feature_col_index: int = 2
    min_forecast_vol: float = 1e-4

    def predict(self, har_features: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return causal forecast equal to column ``feature_col_index`` of ``har_features``."""
        x_arr = np.asarray(har_features, dtype=np.float64)
        if x_arr.ndim != 2 or not (0 <= self.feature_col_index < x_arr.shape[1]):
            raise ValueError(
                f"Invalid har_features shape {x_arr.shape} for col {self.feature_col_index}."
            )
        vals = x_arr[:, self.feature_col_index]
        out = np.full(vals.shape, np.nan, dtype=np.float64)
        valid = np.isfinite(vals)
        out[valid] = np.maximum(vals[valid], self.min_forecast_vol)
        return out


@dataclass(frozen=True, slots=True)
class FittedEwmaModel:
    """EWMA volatility model fitted strictly inside a training fold."""

    decay_lambda: float
    min_forecast_vol: float = 1e-4


def compute_causal_ewma_vol_series(
    daily_rv: npt.ArrayLike,
    decay_lambda: float,
    *,
    min_forecast_vol: float = 1e-4,
) -> npt.NDArray[np.float64]:
    """Compute strictly causal EWMA volatility series ``sqrt(ewma_var[t])``.

    At index ``t``, ``ewma_var[t] = lambda * ewma_var[t-1] + (1 - lambda) * daily_rv[t]^2``,
    depending solely on ``daily_rv[:t + 1]``.
    """
    if not (0.0 < decay_lambda < 1.0):
        raise ValueError("decay_lambda must be in (0, 1).")

    rv = np.asarray(daily_rv, dtype=np.float64)
    if rv.ndim != 1:
        raise ValueError(f"daily_rv must be 1D, got shape {rv.shape}.")

    n = rv.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    running_var: float | None = None

    for t in range(n):
        val = rv[t]
        if not np.isfinite(val):
            continue
        obs_var = float(val * val)
        if running_var is None:
            running_var = obs_var
        else:
            running_var = decay_lambda * running_var + (1.0 - decay_lambda) * obs_var
        out[t] = max(float(np.sqrt(max(running_var, 0.0))), min_forecast_vol)

    return out


def fit_ewma_rv_fold(
    daily_rv_prefix: npt.ArrayLike,
    train_indices: npt.NDArray[np.int64],
    y_train: npt.NDArray[np.float64],
    *,
    lambda_grid: tuple[float, ...] = _DEFAULT_LAMBDA_GRID,
    min_forecast_vol: float = 1e-4,
) -> FittedEwmaModel:
    """Select optimal EWMA decay ``lambda`` strictly on training fold indices.

    Note:
        ``daily_rv_prefix`` should contain no indices beyond ``max(train_indices)``
        when optimizing to enforce strict causality inside the fold.
    """
    rv_arr = np.asarray(daily_rv_prefix, dtype=np.float64)
    max_train = int(np.max(train_indices))
    causal_rv = rv_arr[: max_train + 1]
    y_tr = np.asarray(y_train, dtype=np.float64)

    best_lambda = 0.94
    best_mse = float("inf")
    for lam in lambda_grid:
        ewma_series = compute_causal_ewma_vol_series(
            causal_rv, lam, min_forecast_vol=min_forecast_vol
        )
        preds = ewma_series[train_indices]
        valid = np.isfinite(preds) & np.isfinite(y_tr)
        if int(np.sum(valid)) < 5:
            continue
        mse = float(np.mean((preds[valid] - y_tr[valid]) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_lambda = lam

    return FittedEwmaModel(decay_lambda=best_lambda, min_forecast_vol=min_forecast_vol)


def predict_ewma_rv_fold(
    model: FittedEwmaModel,
    daily_rv_through_test: npt.ArrayLike,
    eval_indices: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Generate causal EWMA forecasts at ``eval_indices`` through ``max(eval_indices)``."""
    rv_arr = np.asarray(daily_rv_through_test, dtype=np.float64)
    max_eval = int(np.max(eval_indices))
    causal_series = compute_causal_ewma_vol_series(
        rv_arr[: max_eval + 1],
        model.decay_lambda,
        min_forecast_vol=model.min_forecast_vol,
    )
    return np.asarray(causal_series[eval_indices], dtype=np.float64)
