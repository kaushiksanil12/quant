"""Volatility forecast evaluation (RMSE, QLIKE, Mincer-Zarnowitz) and OOS Parquet I/O."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa
from scipy.stats import f as f_dist

from ml.training.baselines import NaiveLastRvModel, fit_ewma_rv_fold, predict_ewma_rv_fold
from ml.training.har_rv import (
    HAR_FEATURE_NAMES,
    HarRvConfig,
    build_forward_rv_target_pure,
    build_har_features_pure,
    fit_har_rv_fold,
    predict_har_rv_fold,
)
from ml.training.walk_forward import (
    PurgedWalkForwardConfig,
    WalkForwardFold,
    detect_target_leakage_in_features,
    generate_purged_walk_forward_folds,
    verify_fold_no_leakage,
)

logger = logging.getLogger(__name__)

_MIN_EVAL_VOL: float = 1e-6

OOS_FORECAST_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("date", pa.date32(), nullable=False),
        pa.field("rv_forecast", pa.float64(), nullable=False),
        pa.field("fold_id", pa.int32(), nullable=False),
    ]
)

OOS_FORECAST_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "date": pl.Date(),
        "rv_forecast": pl.Float64(),
        "fold_id": pl.Int32(),
    }
)


@dataclass(frozen=True, slots=True)
class MincerZarnowitzResult:
    """Results from Mincer-Zarnowitz regression ``y = alpha + beta * y_hat + eps``."""

    alpha: float
    beta: float
    r2: float
    alpha_se: float
    beta_se: float
    wald_stat: float
    wald_pvalue: float
    n_obs: int


@dataclass(frozen=True, slots=True)
class WalkForwardEvaluationOutput:
    """Outputs of a complete purged walk-forward volatility experiment."""

    folds: tuple[WalkForwardFold, ...]
    raw_oos_predictions: pl.DataFrame
    oos_forecast_table: pl.DataFrame
    metrics_table: pl.DataFrame


def compute_rmse(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Compute Root Mean Squared Error over finite paired observations."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal shape.")
    valid = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid):
        return float("nan")
    err = yp[valid] - yt[valid]
    return float(np.sqrt(np.mean(err * err)))


def compute_mae(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Compute Mean Absolute Error over finite paired observations."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal shape.")
    valid = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(np.abs(yp[valid] - yt[valid])))


def compute_bias(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Compute mean forecast bias ``mean(y_pred - y_true)`` over finite paired observations."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal shape.")
    valid = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(yp[valid] - yt[valid]))


def compute_qlike_variance(
    var_true: npt.ArrayLike,
    var_pred: npt.ArrayLike,
    *,
    min_var: float = _MIN_EVAL_VOL * _MIN_EVAL_VOL,
) -> float:
    """Compute Patton (2011) QLIKE directly on variance: ``mean(v/v_hat - ln(v/v_hat) - 1)``."""
    vt = np.asarray(var_true, dtype=np.float64)
    vp = np.asarray(var_pred, dtype=np.float64)
    if vt.shape != vp.shape or vt.ndim != 1:
        raise ValueError("var_true and var_pred must be 1D arrays of equal shape.")
    valid = np.isfinite(vt) & np.isfinite(vp) & (vt > 0.0) & (vp > 0.0)
    if not np.any(valid):
        return float("nan")
    safe_t = np.maximum(vt[valid], min_var)
    safe_p = np.maximum(vp[valid], min_var)
    ratio = safe_t / safe_p
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def compute_qlike(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    min_vol: float = _MIN_EVAL_VOL,
) -> float:
    """Compute Patton (2011) QLIKE variance loss: ``mean(v / v_hat - ln(v / v_hat) - 1)``."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal shape.")
    valid = np.isfinite(yt) & np.isfinite(yp) & (yt > 0.0) & (yp > 0.0)
    if not np.any(valid):
        return float("nan")

    v_true = np.maximum(yt[valid], min_vol) ** 2
    v_pred = np.maximum(yp[valid], min_vol) ** 2
    ratio = v_true / v_pred
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def mincer_zarnowitz_regression(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    hac_max_lags: int = 0,
) -> MincerZarnowitzResult:
    """Run Mincer-Zarnowitz regression ``y_true = alpha + beta * y_pred + eps``.

    Computes OLS estimates, ``R^2``, heteroskedasticity/autocorrelation-consistent
    standard errors (Newey-West when ``hac_max_lags > 0``, HC0 when ``0``), and the
    joint Wald F-test for efficiency ``H0: alpha = 0 and beta = 1``.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal shape.")

    valid = np.isfinite(yt) & np.isfinite(yp)
    n = int(np.sum(valid))
    if n < 4:
        return MincerZarnowitzResult(
            alpha=float("nan"),
            beta=float("nan"),
            r2=float("nan"),
            alpha_se=float("nan"),
            beta_se=float("nan"),
            wald_stat=float("nan"),
            wald_pvalue=float("nan"),
            n_obs=n,
        )

    yv = yt[valid]
    xv = yp[valid]
    if float(np.var(xv)) <= 1e-16:
        return MincerZarnowitzResult(
            alpha=float(np.mean(yv)),
            beta=0.0,
            r2=0.0,
            alpha_se=float("nan"),
            beta_se=float("nan"),
            wald_stat=float("nan"),
            wald_pvalue=float("nan"),
            n_obs=n,
        )

    design = np.column_stack([np.ones(n, dtype=np.float64), xv])
    theta, _, _, _ = np.linalg.lstsq(design, yv, rcond=None)
    alpha = float(theta[0])
    beta = float(theta[1])

    residuals = yv - design @ theta
    ss_res = float(np.sum(residuals * residuals))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-16 else 0.0

    xtx = design.T @ design
    inv_xtx = np.linalg.inv(xtx)
    scores = design * residuals[:, np.newaxis]
    s_hc0 = scores.T @ scores

    s_mat = s_hc0.copy()
    eff_lags = min(max(0, hac_max_lags), n - 2)
    if eff_lags > 0:
        for lag in range(1, eff_lags + 1):
            weight = 1.0 - (float(lag) / float(eff_lags + 1))
            gamma_l = scores[lag:].T @ scores[:-lag]
            s_mat += weight * (gamma_l + gamma_l.T)

    cov = inv_xtx @ s_mat @ inv_xtx
    if float(np.min(np.linalg.eigvalsh(cov))) <= 1e-16:
        cov = inv_xtx @ s_hc0 @ inv_xtx

    alpha_se = float(np.sqrt(max(cov[0, 0], 0.0)))
    beta_se = float(np.sqrt(max(cov[1, 1], 0.0)))

    diff = np.array([alpha - 0.0, beta - 1.0], dtype=np.float64)
    try:
        wald_stat = float(diff.T @ np.linalg.solve(cov, diff))
        wald_pvalue = float(f_dist.sf(wald_stat / 2.0, dfn=2, dfd=max(n - 2, 1)))
    except np.linalg.LinAlgError:
        wald_stat = float("nan")
        wald_pvalue = float("nan")

    return MincerZarnowitzResult(
        alpha=alpha,
        beta=beta,
        r2=float(r2),
        alpha_se=alpha_se,
        beta_se=beta_se,
        wald_stat=wald_stat,
        wald_pvalue=wald_pvalue,
        n_obs=n,
    )


def evaluate_predictions_frame(
    oos_predictions: pl.DataFrame,
    *,
    hac_max_lags: int = 20,
) -> pl.DataFrame:
    """Compute per-fold and aggregate RMSE, QLIKE, and Mincer-Zarnowitz metrics per model."""
    required = {"fold_id", "model_name", "y_true", "y_pred"}
    if not required.issubset(set(oos_predictions.columns)):
        raise ValueError(f"oos_predictions must contain columns {sorted(required)}.")

    rows: list[dict[str, object]] = []

    def _summarize(
        scope_label: str,
        fold_val: int | None,
        model_name: str,
        sub: pl.DataFrame,
    ) -> dict[str, object]:
        yt = sub.get_column("y_true").fill_null(np.nan).to_numpy()
        yp = sub.get_column("y_pred").fill_null(np.nan).to_numpy()
        mz = mincer_zarnowitz_regression(yt, yp, hac_max_lags=hac_max_lags)
        return {
            "scope": scope_label,
            "fold_id": fold_val,
            "model_name": model_name,
            "n_obs": mz.n_obs,
            "rmse": compute_rmse(yt, yp),
            "qlike": compute_qlike(yt, yp),
            "mz_alpha": mz.alpha,
            "mz_beta": mz.beta,
            "mz_r2": mz.r2,
            "mz_wald_stat": mz.wald_stat,
            "mz_wald_pvalue": mz.wald_pvalue,
        }

    ordered = oos_predictions.sort(["model_name", "fold_id", "date"])
    for (model_name, fold_id), grp in ordered.group_by(
        ["model_name", "fold_id"], maintain_order=True
    ):
        rows.append(_summarize("FOLD", int(fold_id), str(model_name), grp))

    for (model_name,), grp in ordered.group_by(["model_name"], maintain_order=True):
        rows.append(_summarize("AGGREGATE", None, str(model_name), grp))

    return pl.DataFrame(
        rows,
        schema={
            "scope": pl.String(),
            "fold_id": pl.Int32(),
            "model_name": pl.String(),
            "n_obs": pl.Int64(),
            "rmse": pl.Float64(),
            "qlike": pl.Float64(),
            "mz_alpha": pl.Float64(),
            "mz_beta": pl.Float64(),
            "mz_r2": pl.Float64(),
            "mz_wald_stat": pl.Float64(),
            "mz_wald_pvalue": pl.Float64(),
        },
    )


_MODEL_NAME_ALIASES: dict[str, str] = {
    "naive": "naive_last_rv",
    "ewma": "ewma_rv",
}


def build_oos_forecast_table(
    oos_predictions: pl.DataFrame,
    *,
    model_name: str = "har_rv",
    deduplicate_by_date: bool = True,
) -> pl.DataFrame:
    """Extract canonical ``(date, rv_forecast, fold_id)`` table for IV-RV consumption."""
    canonical_name = _MODEL_NAME_ALIASES.get(model_name, model_name)
    filtered = (
        oos_predictions.filter(
            (pl.col("model_name") == canonical_name) & pl.col("y_pred").is_not_null()
        )
        .select(
            pl.col("date").cast(pl.Date),
            pl.col("y_pred").cast(pl.Float64).alias("rv_forecast"),
            pl.col("fold_id").cast(pl.Int32),
        )
        .sort(["date", "fold_id"])
    )
    if deduplicate_by_date and filtered.height > 0:
        # Keep the latest fold trained prior to date when test windows overlap
        filtered = filtered.unique(subset=["date"], keep="last").sort("date")
    return filtered.cast(OOS_FORECAST_POLARS_SCHEMA)


def write_oos_forecasts_parquet(forecasts_df: pl.DataFrame, path: Path) -> Path:
    """Validate and write out-of-sample forecasts ``(date, rv_forecast, fold_id)`` to Parquet."""
    expected_cols = list(OOS_FORECAST_POLARS_SCHEMA.keys())
    if forecasts_df.columns != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {forecasts_df.columns}.")
    casted = forecasts_df.cast(OOS_FORECAST_POLARS_SCHEMA)
    for col_name in expected_cols:
        if casted.get_column(col_name).null_count() > 0:
            raise ValueError(f"OOS forecast column {col_name!r} contains nulls.")
    path.parent.mkdir(parents=True, exist_ok=True)
    casted.write_parquet(path, compression="zstd", use_pyarrow=True)
    logger.info("Wrote %d OOS forecast rows to %s", casted.height, path)
    return path


def read_oos_forecasts_parquet(path: Path) -> pl.DataFrame:
    """Read and validate an OOS forecasts Parquet file."""
    if not path.exists():
        raise FileNotFoundError(f"OOS forecast Parquet not found: {path}")
    return pl.read_parquet(path).cast(OOS_FORECAST_POLARS_SCHEMA)


def run_purged_walk_forward_rv(
    dates: Sequence[date],
    daily_rv: npt.ArrayLike,
    wf_config: PurgedWalkForwardConfig,
    *,
    har_config: HarRvConfig | None = None,
    primary_model: str = "har_rv",
    naive_feature_col: int = 2,
    allow_partial_final_test: bool = False,
    check_target_leakage: bool = True,
) -> WalkForwardEvaluationOutput:
    """Run strictly in-fold HAR-RV, Naive, and EWMA across purged walk-forward folds."""
    eff_har = (
        har_config
        if har_config is not None
        else HarRvConfig(horizon_days=wf_config.horizon_days)
    )
    if eff_har.horizon_days != wf_config.horizon_days:
        raise ValueError(
            f"HarRvConfig horizon ({eff_har.horizon_days}) must match "
            f"PurgedWalkForwardConfig horizon ({wf_config.horizon_days})."
        )

    rv_arr = np.asarray(daily_rv, dtype=np.float64)
    if len(dates) != rv_arr.shape[0]:
        raise ValueError("dates length must match daily_rv length.")

    x_all = build_har_features_pure(
        rv_arr, weekly_lag=eff_har.weekly_lag, monthly_lag=eff_har.monthly_lag
    )
    y_all = build_forward_rv_target_pure(rv_arr, horizon_days=eff_har.horizon_days)
    valid_train_eval = np.all(np.isfinite(x_all), axis=1)

    folds = generate_purged_walk_forward_folds(
        num_samples=rv_arr.shape[0],
        wf_config=wf_config,
        dates=dates,
        valid_mask=valid_train_eval,
        min_train_samples=30,
    ) if not allow_partial_final_test else _generate_folds_with_partial_tail(
        num_samples=rv_arr.shape[0],
        wf_config=wf_config,
        dates=dates,
        valid_mask=valid_train_eval,
        min_train_samples=30,
    )

    naive_model = NaiveLastRvModel(
        feature_col_index=naive_feature_col, min_forecast_vol=eff_har.min_forecast_vol
    )
    oos_rows: list[dict[str, object]] = []

    for fold in folds:
        verify_fold_no_leakage(fold, horizon_days=wf_config.horizon_days, dates=dates)

        # Restrict training target & feature access strictly to fold.train_indices
        x_tr = x_all[fold.train_indices]
        y_tr = y_all[fold.train_indices]
        if check_target_leakage:
            detect_target_leakage_in_features(
                x_all, y_all, fold.train_indices, feature_names=HAR_FEATURE_NAMES
            )

        har_fitted = fit_har_rv_fold(x_tr, y_tr, config=eff_har)
        ewma_fitted = fit_ewma_rv_fold(
            rv_arr[: int(np.max(fold.train_indices)) + 1],
            fold.train_indices,
            y_tr,
            min_forecast_vol=eff_har.min_forecast_vol,
        )

        logger.info(
            "Fold %d fitted | HAR intercept=%.5f coefs=%s | EWMA lambda=%.2f",
            fold.fold_id,
            har_fitted.intercept,
            np.round(har_fitted.coefficients, 4).tolist(),
            ewma_fitted.decay_lambda,
        )

        x_te = x_all[fold.test_indices]
        y_te = y_all[fold.test_indices]
        har_pred = predict_har_rv_fold(har_fitted, x_te)
        naive_pred = naive_model.predict(x_te)
        ewma_pred = predict_ewma_rv_fold(
            ewma_fitted,
            rv_arr[: int(np.max(fold.test_indices)) + 1],
            fold.test_indices,
        )

        model_preds = {
            "har_rv": har_pred,
            "naive_last_rv": naive_pred,
            "ewma_rv": ewma_pred,
        }
        for m_name, preds in model_preds.items():
            for idx_pos, raw_idx in enumerate(fold.test_indices):
                y_true_val = float(y_te[idx_pos])
                y_pred_val = float(preds[idx_pos])
                oos_rows.append(
                    {
                        "date": dates[int(raw_idx)],
                        "fold_id": fold.fold_id,
                        "model_name": m_name,
                        "y_true": None if np.isnan(y_true_val) else y_true_val,
                        "y_pred": None if np.isnan(y_pred_val) else y_pred_val,
                    }
                )

    raw_oos_df = pl.DataFrame(
        oos_rows,
        schema={
            "date": pl.Date(),
            "fold_id": pl.Int32(),
            "model_name": pl.String(),
            "y_true": pl.Float64(),
            "y_pred": pl.Float64(),
        },
    )
    eval_ready = raw_oos_df.filter(pl.col("y_true").is_not_null() & pl.col("y_pred").is_not_null())
    metrics_df = evaluate_predictions_frame(
        eval_ready, hac_max_lags=max(0, wf_config.horizon_days - 1)
    )
    oos_table = build_oos_forecast_table(
        raw_oos_df, model_name=primary_model, deduplicate_by_date=True
    )

    return WalkForwardEvaluationOutput(
        folds=tuple(folds),
        raw_oos_predictions=raw_oos_df,
        oos_forecast_table=oos_table,
        metrics_table=metrics_df,
    )


def _generate_folds_with_partial_tail(
    num_samples: int,
    wf_config: PurgedWalkForwardConfig,
    *,
    dates: Sequence[date] | None,
    valid_mask: npt.NDArray[np.bool_],
    min_train_samples: int,
) -> list[WalkForwardFold]:
    """Generate folds allowing the final active fold to emit causal predictions to the tail."""
    train_win = wf_config.train_window_days
    test_win = wf_config.test_window_days
    step = wf_config.step_days
    purge = wf_config.effective_purge_days
    embargo = wf_config.effective_embargo_days

    folds: list[WalkForwardFold] = []
    fold_id = 0
    cursor_train_end = train_win - 1

    while True:
        test_start = cursor_train_end + purge + 1
        if test_start >= num_samples:
            break
        test_end = min(num_samples - 1, test_start + test_win - 1)

        train_start = 0 if wf_config.expanding else cursor_train_end - train_win + 1
        raw_train = np.arange(train_start, cursor_train_end + 1, dtype=np.int64)
        raw_purge = np.arange(cursor_train_end + 1, test_start, dtype=np.int64)
        raw_test = np.arange(test_start, test_end + 1, dtype=np.int64)
        emb_end = min(num_samples - 1, test_end + embargo)
        raw_embargo = (
            np.arange(test_end + 1, emb_end + 1, dtype=np.int64)
            if emb_end >= test_end + 1
            else np.empty(0, dtype=np.int64)
        )

        train_idx = raw_train[valid_mask[raw_train]]
        test_idx = raw_test[valid_mask[raw_test]]
        if train_idx.size >= min_train_samples and test_idx.size > 0:
            fold = WalkForwardFold(
                fold_id=fold_id,
                train_indices=train_idx,
                purged_indices=raw_purge,
                test_indices=test_idx,
                embargo_indices=raw_embargo,
                train_start_date=dates[int(train_idx[0])] if dates is not None else None,
                train_end_date=dates[int(train_idx[-1])] if dates is not None else None,
                test_start_date=dates[int(test_idx[0])] if dates is not None else None,
                test_end_date=dates[int(test_idx[-1])] if dates is not None else None,
            )
            verify_fold_no_leakage(fold, horizon_days=wf_config.horizon_days, dates=dates)
            folds.append(fold)
            fold_id += 1

        cursor_train_end += step

    if not folds:
        raise ValueError("No valid walk-forward folds constructed.")
    return folds
