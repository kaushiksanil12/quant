"""Stage 1 HAR-RV training pipeline (log-space 1d/5d/22d, 1m vs 5m, expanding WF).

Reuses ``ml.training.har_rv``, ``ml.training.walk_forward``, and ``ml.training.evaluate``.
Reads ``nifty50_1min.parquet`` strictly read-only and writes deterministic artifact bundles
under ``<QUAT_DATA_ROOT>/gold/models/<model_name>/<model_id>/``.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.training.artifacts import ModelBundlePaths, write_model_artifact_bundle
from ml.training.evaluate import (
    compute_bias,
    compute_mae,
    compute_qlike_variance,
    compute_rmse,
)
from ml.training.har_rv import (
    HAR_FEATURE_NAMES,
    HarRvConfig,
    build_forward_rv_target_pure,
    build_har_features_pure,
    fit_har_rv_fold,
)
from ml.training.intraday_rv import (
    TRADING_DAYS_PER_YEAR,
    DailyRvBuildResult,
    load_daily_rv_parquet,
)
from ml.training.walk_forward import (
    PurgedWalkForwardConfig,
    generate_purged_walk_forward_folds,
    verify_fold_no_leakage,
)

MODEL_VERSION = "1.0.0"
FEATURE_VERSION = "har_rv_log_v1"
MIN_VAR_FLOOR = 1e-10


@dataclass(frozen=True, slots=True)
class HarRvStage1Config:
    """Resolved Stage 1 HAR-RV experiment configuration."""

    weekly_lag: int = 5
    monthly_lag: int = 22
    horizon_days: int = 1
    initial_train_days: int = 273  # 252 valid rows after 21-day lag warmup
    test_window_days: int = 21
    step_days: int = 21
    ridge_alpha: float = 0.0
    min_1m_bars: int = 200
    min_variance_floor: float = MIN_VAR_FLOOR


def _predict_log_har_with_jensen(
    *,
    intercept: float,
    coefficients: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    x_eval_var: np.ndarray,
    resid_var: float,
    min_var: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(log_rv_pred, bias_corrected_var_pred)`` for evaluation rows."""
    xv = np.log(np.maximum(x_eval_var, min_var))
    xs = (xv - scaler_mean) / scaler_std
    log_pred = intercept + xs @ coefficients
    var_pred = np.maximum(np.exp(log_pred + 0.5 * resid_var), min_var)
    return log_pred, var_pred


def _score_model(
    *,
    var_true: np.ndarray,
    var_pred: np.ndarray,
    min_var: float,
) -> dict[str, float]:
    vt = np.maximum(var_true, min_var)
    vp = np.maximum(var_pred, min_var)
    log_t = np.log(vt)
    log_p = np.log(vp)
    vol_t = np.sqrt(vt * TRADING_DAYS_PER_YEAR)
    vol_p = np.sqrt(vp * TRADING_DAYS_PER_YEAR)
    return {
        "qlike_var": round(compute_qlike_variance(vt, vp, min_var=min_var), 6),
        "rmse_var": float(f"{compute_rmse(vt, vp):.6e}"),
        "mae_var": float(f"{compute_mae(vt, vp):.6e}"),
        "bias_var": float(f"{compute_bias(vt, vp):.6e}"),
        "rmse_log_rv": round(compute_rmse(log_t, log_p), 6),
        "mae_log_rv": round(compute_mae(log_t, log_p), 6),
        "bias_log_rv": round(compute_bias(log_t, log_p), 6),
        "rmse_ann_vol": round(compute_rmse(vol_t, vol_p), 6),
        "mae_ann_vol": round(compute_mae(vol_t, vol_p), 6),
        "bias_ann_vol": round(compute_bias(vol_t, vol_p), 6),
    }


def _train_single_variant(
    *,
    variant: str,
    rv_col: str,
    intraday_col: str,
    rv_build: DailyRvBuildResult,
    cfg: HarRvStage1Config,
    candles_path: Path,
    models_root: Path,
    reproduce_command: str,
) -> tuple[ModelBundlePaths, dict[str, Any]]:
    daily = rv_build.daily_table
    dates = [d for d in daily.get_column("trade_date").to_list() if isinstance(d, date)]
    rv_total = daily.get_column(rv_col).to_numpy().astype(np.float64)
    rv_intra = daily.get_column(intraday_col).to_numpy().astype(np.float64)
    rv_overnight = daily.get_column("rv_overnight").to_numpy().astype(np.float64)

    x_all = build_har_features_pure(
        rv_total, weekly_lag=cfg.weekly_lag, monthly_lag=cfg.monthly_lag
    )
    y_all = build_forward_rv_target_pure(rv_total, horizon_days=cfg.horizon_days)
    valid_mask = np.all(np.isfinite(x_all), axis=1) & np.isfinite(y_all) & (y_all > 0.0)

    wf_cfg = PurgedWalkForwardConfig(
        train_window_days=cfg.initial_train_days,
        test_window_days=cfg.test_window_days,
        step_days=cfg.step_days,
        horizon_days=cfg.horizon_days,
        purge_days=cfg.horizon_days,
        embargo_days=cfg.horizon_days,
        expanding=True,
    )
    folds = generate_purged_walk_forward_folds(
        num_samples=rv_total.shape[0],
        wf_config=wf_cfg,
        dates=dates,
        valid_mask=valid_mask,
        min_train_samples=max(60, cfg.monthly_lag + 10),
    )

    har_cfg = HarRvConfig(
        weekly_lag=cfg.weekly_lag,
        monthly_lag=cfg.monthly_lag,
        horizon_days=cfg.horizon_days,
        ridge_alpha=cfg.ridge_alpha,
        standardize=True,
        fit_in_log_space=True,
        min_forecast_vol=cfg.min_variance_floor,
    )

    oos_rows: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []

    for fold in folds:
        verify_fold_no_leakage(fold, horizon_days=cfg.horizon_days, dates=dates)
        x_tr = x_all[fold.train_indices]
        y_tr = y_all[fold.train_indices]
        fitted = fit_har_rv_fold(x_tr, y_tr, config=har_cfg)

        # In-fold residual variance for Jensen bias correction in variance space.
        log_tr_pred, _ = _predict_log_har_with_jensen(
            intercept=fitted.intercept,
            coefficients=fitted.coefficients,
            scaler_mean=fitted.scaler_mean,
            scaler_std=fitted.scaler_std,
            x_eval_var=x_tr,
            resid_var=0.0,
            min_var=cfg.min_variance_floor,
        )
        log_tr_true = np.log(np.maximum(y_tr, cfg.min_variance_floor))
        resid_var = float(np.var(log_tr_true - log_tr_pred, ddof=4))

        x_te = x_all[fold.test_indices]
        y_te = y_all[fold.test_indices]
        log_te_pred, var_te_pred = _predict_log_har_with_jensen(
            intercept=fitted.intercept,
            coefficients=fitted.coefficients,
            scaler_mean=fitted.scaler_mean,
            scaler_std=fitted.scaler_std,
            x_eval_var=x_te,
            resid_var=resid_var,
            min_var=cfg.min_variance_floor,
        )
        var_te_raw = np.maximum(np.exp(log_te_pred), cfg.min_variance_floor)
        yesterday_pred = np.maximum(x_te[:, 0], cfg.min_variance_floor)
        avg22_pred = np.maximum(x_te[:, 2], cfg.min_variance_floor)

        for pos, raw_idx in enumerate(fold.test_indices):
            i = int(raw_idx)
            target_d = dates[i + cfg.horizon_days]
            oos_rows.append(
                {
                    "feature_date": dates[i],
                    "target_date": target_d,
                    "fold_id": int(fold.fold_id),
                    "y_true_var": float(y_te[pos]),
                    "har_pred_var": float(var_te_pred[pos]),
                    "har_pred_var_raw": float(var_te_raw[pos]),
                    "yesterday_pred_var": float(yesterday_pred[pos]),
                    "avg22_pred_var": float(avg22_pred[pos]),
                    "target_rv_intraday": float(rv_intra[i + cfg.horizon_days]),
                    "target_rv_overnight": float(rv_overnight[i + cfg.horizon_days]),
                }
            )

        fold_metrics.append(
            {
                "fold_id": int(fold.fold_id),
                "train_start": str(fold.train_start_date),
                "train_end": str(fold.train_end_date),
                "train_n": int(fold.train_indices.size),
                "test_start": str(fold.test_start_date),
                "test_end": str(fold.test_end_date),
                "test_n": int(fold.test_indices.size),
                "resid_var": round(resid_var, 6),
                "har_qlike": round(
                    compute_qlike_variance(y_te, var_te_pred, min_var=cfg.min_variance_floor), 6
                ),
                "yesterday_qlike": round(
                    compute_qlike_variance(y_te, yesterday_pred, min_var=cfg.min_variance_floor), 6
                ),
                "avg22_qlike": round(
                    compute_qlike_variance(y_te, avg22_pred, min_var=cfg.min_variance_floor), 6
                ),
            }
        )

    oos_df = pl.DataFrame(oos_rows).sort(["target_date", "fold_id"])
    yt = oos_df.get_column("y_true_var").to_numpy()
    har_p = oos_df.get_column("har_pred_var").to_numpy()
    har_raw_p = oos_df.get_column("har_pred_var_raw").to_numpy()
    yest_p = oos_df.get_column("yesterday_pred_var").to_numpy()
    avg22_p = oos_df.get_column("avg22_pred_var").to_numpy()

    scores = {
        "har_rv_log_jensen": _score_model(
            var_true=yt, var_pred=har_p, min_var=cfg.min_variance_floor
        ),
        "har_rv_log_raw_exp": _score_model(
            var_true=yt, var_pred=har_raw_p, min_var=cfg.min_variance_floor
        ),
        "yesterday_rv": _score_model(
            var_true=yt, var_pred=yest_p, min_var=cfg.min_variance_floor
        ),
        "avg_22d_rv": _score_model(
            var_true=yt, var_pred=avg22_p, min_var=cfg.min_variance_floor
        ),
    }

    # Final full-sample model fit on all valid observations (saved for downstream shadow use).
    full_idx = np.flatnonzero(valid_mask)
    final_model = fit_har_rv_fold(x_all[full_idx], y_all[full_idx], config=har_cfg)
    final_log_pred, _ = _predict_log_har_with_jensen(
        intercept=final_model.intercept,
        coefficients=final_model.coefficients,
        scaler_mean=final_model.scaler_mean,
        scaler_std=final_model.scaler_std,
        x_eval_var=x_all[full_idx],
        resid_var=0.0,
        min_var=cfg.min_variance_floor,
    )
    final_resid_var = float(
        np.var(np.log(np.maximum(y_all[full_idx], cfg.min_variance_floor)) - final_log_pred, ddof=4)
    )

    # Also compute unstandardized coefficients in log-RV space for interpretability.
    unstd_coefs = final_model.coefficients / final_model.scaler_std
    unstd_intercept = float(
        final_model.intercept - np.sum(unstd_coefs * final_model.scaler_mean)
    )

    # Separate intraday vs overnight variance decomposition report.
    share_col = f"overnight_share_{variant}"
    decomp = {
        "n_sessions": int(daily.height),
        "mean_rv_total": float(f"{float(np.mean(rv_total)):.6e}"),
        "mean_rv_intraday": float(f"{float(np.mean(rv_intra)):.6e}"),
        "mean_rv_overnight": float(f"{float(np.mean(rv_overnight)):.6e}"),
        "mean_ann_vol_total": round(
            float(np.mean(np.sqrt(rv_total * TRADING_DAYS_PER_YEAR))), 6
        ),
        "mean_ann_vol_intraday": round(
            float(np.mean(np.sqrt(rv_intra * TRADING_DAYS_PER_YEAR))), 6
        ),
        "mean_ann_vol_overnight": round(
            float(np.mean(np.sqrt(rv_overnight * TRADING_DAYS_PER_YEAR))), 6
        ),
        "mean_overnight_var_share": round(
            float(np.mean(daily.get_column(share_col).to_numpy())), 4
        ),
        "median_overnight_var_share": round(
            float(np.median(daily.get_column(share_col).to_numpy())), 4
        ),
        "dropped_sessions": rv_build.dropped_sessions,
        "pre_open_rows_dropped": rv_build.pre_open_rows_dropped,
        "post_close_rows_dropped": rv_build.post_close_rows_dropped,
    }

    # Latest 1-day-ahead forecast from final model using the last observed day.
    latest_x = build_har_features_pure(
        rv_total[-cfg.monthly_lag :], weekly_lag=cfg.weekly_lag, monthly_lag=cfg.monthly_lag
    )[-1:]
    latest_log_fc, latest_var_fc = _predict_log_har_with_jensen(
        intercept=final_model.intercept,
        coefficients=final_model.coefficients,
        scaler_mean=final_model.scaler_mean,
        scaler_std=final_model.scaler_std,
        x_eval_var=latest_x,
        resid_var=final_resid_var,
        min_var=cfg.min_variance_floor,
    )
    latest_ann_vol_fc = round(math.sqrt(float(latest_var_fc[0]) * TRADING_DAYS_PER_YEAR), 6)

    model_name = f"har_rv_{variant}_log_h1"
    config_payload = {
        "variant": variant,
        "rv_column": rv_col,
        "weekly_lag": cfg.weekly_lag,
        "monthly_lag": cfg.monthly_lag,
        "horizon_days": cfg.horizon_days,
        "initial_train_days": cfg.initial_train_days,
        "test_window_days": cfg.test_window_days,
        "step_days": cfg.step_days,
        "expanding": True,
        "fit_in_log_space": True,
        "ridge_alpha": cfg.ridge_alpha,
        "min_1m_bars": cfg.min_1m_bars,
        "min_variance_floor": cfg.min_variance_floor,
    }
    model_payload = {
        "feature_names": list(HAR_FEATURE_NAMES),
        "target_name": "log_next_day_total_rv",
        "scaler_mean": [float(v) for v in final_model.scaler_mean],
        "scaler_std": [float(v) for v in final_model.scaler_std],
        "standardized_intercept": float(final_model.intercept),
        "standardized_coefficients": [float(v) for v in final_model.coefficients],
        "log_space_intercept": unstd_intercept,
        "log_space_coefficients": [float(v) for v in unstd_coefs],
        "residual_variance_log_space": final_resid_var,
        "recent_daily_total_rv": [float(v) for v in rv_total[-cfg.monthly_lag :]],
        "last_feature_date": dates[-1].isoformat(),
        "latest_forecast_log_rv": float(latest_log_fc[0]),
        "latest_forecast_var": float(latest_var_fc[0]),
        "latest_forecast_ann_vol": latest_ann_vol_fc,
        "n_final_train_obs": int(full_idx.size),
    }
    data_date_range = {
        "start_date": dates[0].isoformat(),
        "end_date": dates[-1].isoformat(),
        "n_days": len(dates),
        "n_oos_rows": int(oos_df.height),
        "n_folds": len(folds),
        "first_oos_target_date": str(oos_df.get_column("target_date").min()),
        "last_oos_target_date": str(oos_df.get_column("target_date").max()),
    }
    metrics_payload = {
        "variant": variant,
        "summary": scores["har_rv_log_jensen"],
        "models": scores,
        "variance_decomposition": decomp,
        "folds": fold_metrics,
        "latest_forecast_ann_vol": latest_ann_vol_fc,
    }

    paths = write_model_artifact_bundle(
        models_root=models_root,
        model_name=model_name,
        model_version=MODEL_VERSION,
        feature_version=FEATURE_VERSION,
        data_date_range=data_date_range,
        input_files=[candles_path],
        config_payload=config_payload,
        model_payload=model_payload,
        metrics_payload=metrics_payload,
        oos_predictions=oos_df,
        reproduce_command=reproduce_command,
        trading_eligible=True,
        status_label="STAGE1_VOL_FORECAST_SHADOW",
    )
    return paths, metrics_payload


def run_stage1_har_rv(
    *,
    candles_1m_path: Path,
    models_root: Path,
    cfg: HarRvStage1Config | None = None,
    reproduce_command: str = "python scripts/train_har_rv.py",
) -> dict[str, Any]:
    """Train both 1-min and 5-min Stage 1 HAR-RV variants and write reproducible bundles."""
    eff_cfg = cfg if cfg is not None else HarRvStage1Config()
    rv_build = load_daily_rv_parquet(candles_1m_path, min_1m_bars=eff_cfg.min_1m_bars)

    results: dict[str, Any] = {}
    for variant, rv_col, intra_col in (
        ("1m", "rv_total_1m", "rv_intraday_1m"),
        ("5m", "rv_total_5m", "rv_intraday_5m"),
    ):
        paths, metrics = _train_single_variant(
            variant=variant,
            rv_col=rv_col,
            intraday_col=intra_col,
            rv_build=rv_build,
            cfg=eff_cfg,
            candles_path=candles_1m_path,
            models_root=models_root,
            reproduce_command=reproduce_command,
        )
        results[variant] = {"bundle_dir": str(paths.bundle_dir), "metrics": metrics}
    return results


def main(argv: list[str] | None = None) -> int:
    data_root = Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    default_candles = data_root / "bronze" / "kotak_candles" / "nifty50_1min.parquet"
    default_models = data_root / "gold" / "models"

    parser = argparse.ArgumentParser(description="Stage 1: Train 1m & 5m log HAR-RV models.")
    parser.add_argument("--candles-1m", type=Path, default=default_candles)
    parser.add_argument("--models-root", type=Path, default=default_models)
    parser.add_argument("--initial-train-days", type=int, default=273)
    parser.add_argument("--test-window-days", type=int, default=21)
    parser.add_argument("--step-days", type=int, default=21)
    parser.add_argument("--min-1m-bars", type=int, default=200)
    args = parser.parse_args(argv)

    cfg = HarRvStage1Config(
        initial_train_days=args.initial_train_days,
        test_window_days=args.test_window_days,
        step_days=args.step_days,
        min_1m_bars=args.min_1m_bars,
    )
    repro = (
        f".venv\\Scripts\\python.exe scripts\\train_har_rv.py "
        f"--initial-train-days {cfg.initial_train_days} "
        f"--test-window-days {cfg.test_window_days} "
        f"--step-days {cfg.step_days} "
        f"--min-1m-bars {cfg.min_1m_bars}"
    )
    results = run_stage1_har_rv(
        candles_1m_path=args.candles_1m,
        models_root=args.models_root,
        cfg=cfg,
        reproduce_command=repro,
    )
    for variant, payload in results.items():
        m = payload["metrics"]
        dec = m["variance_decomposition"]
        print(f"\n=== HAR-RV ({variant}) | bundle={payload['bundle_dir']} ===")
        print(
            f"Sessions={dec['n_sessions']} | dropped={len(dec['dropped_sessions'])} | "
            f"pre_open_dropped={dec['pre_open_rows_dropped']} | "
            f"latest_fc_ann_vol={m['latest_forecast_ann_vol']:.4%}"
        )
        print(
            f"Decomposition: total={dec['mean_ann_vol_total']:.4%} | "
            f"intraday={dec['mean_ann_vol_intraday']:.4%} | "
            f"overnight={dec['mean_ann_vol_overnight']:.4%} | "
            f"mean_overnight_var_share={dec['mean_overnight_var_share']:.2%} "
            f"(median={dec['median_overnight_var_share']:.2%})"
        )
        print(
            f"  {'model':<20} {'qlike':>9} {'rmse_log':>9} {'mae_log':>9} "
            f"{'bias_log':>10} {'rmse_vol':>9} {'mae_vol':>9} {'bias_vol':>10}"
        )
        for name, sc in m["models"].items():
            print(
                f"  {name:<20} {sc['qlike_var']:>9.5f} {sc['rmse_log_rv']:>9.5f} "
                f"{sc['mae_log_rv']:>9.5f} {sc['bias_log_rv']:>+10.5f} "
                f"{sc['rmse_ann_vol']:>9.5f} {sc['mae_ann_vol']:>9.5f} {sc['bias_ann_vol']:>+10.5f}"
            )
    return 0
