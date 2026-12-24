"""Resample 1-min NIFTY 50 spot candles to 5-min bars and train/evaluate har_rv_h1.

Strictly causal expanding-window walk-forward evaluation (no look-ahead):
  - Input : <QUAT_DATA_ROOT>/bronze/kotak_candles/nifty50_1min.parquet
  - Silver: <QUAT_DATA_ROOT>/silver/kotak_candles/nifty50_5min.parquet
  - Gold  : <QUAT_DATA_ROOT>/gold/models/har_rv_h1/{oos_forecasts.parquet, metrics.json}
"""

from __future__ import annotations

import json
import os
from math import log, sqrt
from pathlib import Path

import numpy as np
import polars as pl

from backend.paper.intraday.vol_filter import (
    annualize_rv,
    fit_har_rv_h1,
    predict_har_rv_h1_ann,
    realized_variance_from_5m_prices,
)


def _qlike(actual_var: np.ndarray, pred_var: np.ndarray) -> float:
    eps = 1e-12
    a = np.maximum(actual_var, eps)
    p = np.maximum(pred_var, eps)
    return float(np.mean(a / p - np.log(a / p) - 1.0))


def _rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(sqrt(float(np.mean((actual - pred) ** 2))))


def _mz_r2(actual_var: np.ndarray, pred_var: np.ndarray) -> float:
    if actual_var.size < 3:
        return 0.0
    corr = np.corrcoef(actual_var, pred_var)[0, 1]
    return float(corr * corr) if np.isfinite(corr) else 0.0


def main() -> int:
    data_root = Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    in_path = data_root / "bronze" / "kotak_candles" / "nifty50_1min.parquet"
    silver_path = data_root / "silver" / "kotak_candles" / "nifty50_5min.parquet"
    out_dir = data_root / "gold" / "models" / "har_rv_h1"
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_1m = (
        pl.read_parquet(in_path)
        .sort("timestamp_ist")
        .filter(
            (pl.col("timestamp_ist").dt.time() >= pl.time(9, 15))
            & (pl.col("timestamp_ist").dt.time() <= pl.time(15, 30))
        )
    )

    df_5m = (
        df_1m.group_by_dynamic(
            "timestamp_ist",
            every="5m",
            group_by="trade_date",
            closed="left",
            label="left",
        )
        .agg(
            [
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
            ]
        )
        .sort("timestamp_ist")
    )
    df_5m.write_parquet(silver_path, compression="zstd")

    # Compute daily realized variance from 5-min closes
    dates: list[str] = []
    daily_rv: list[float] = []
    for (trade_date,), grp in df_5m.group_by("trade_date", maintain_order=True):
        closes = grp["close"].to_list()
        if len(closes) < 10:
            continue
        rv = realized_variance_from_5m_prices(closes)
        if rv > 0.0:
            dates.append(str(trade_date))
            daily_rv.append(rv)

    n_days = len(daily_rv)
    min_train = 250  # ~1 trading year before first OOS prediction
    if n_days <= min_train + 5:
        raise RuntimeError(f"Need > {min_train + 5} days, got {n_days}")

    ewma_lam = 0.94
    ewma_var = float(np.mean(daily_rv[:22]))

    oos_dates: list[str] = []
    oos_actual_vol: list[float] = []
    oos_har_vol: list[float] = []
    oos_naive_vol: list[float] = []
    oos_ewma_vol: list[float] = []

    for t in range(1, n_days - 1):
        ewma_var = ewma_lam * ewma_var + (1.0 - ewma_lam) * daily_rv[t]
        if t < min_train:
            continue
        # Strictly causal: fit only on daily_rv[:t+1] to predict t+1
        params = fit_har_rv_h1(daily_rv[: t + 1])
        pred_har_ann = predict_har_rv_h1_ann(params, daily_rv[t - 21 : t + 1])
        pred_naive_ann = annualize_rv(daily_rv[t])
        pred_ewma_ann = annualize_rv(ewma_var)
        actual_next_ann = annualize_rv(daily_rv[t + 1])

        oos_dates.append(dates[t + 1])
        oos_actual_vol.append(actual_next_ann)
        oos_har_vol.append(pred_har_ann)
        oos_naive_vol.append(pred_naive_ann)
        oos_ewma_vol.append(pred_ewma_ann)

    actual_v = np.asarray(oos_actual_vol, dtype=np.float64)
    har_v = np.asarray(oos_har_vol, dtype=np.float64)
    naive_v = np.asarray(oos_naive_vol, dtype=np.float64)
    ewma_v = np.asarray(oos_ewma_vol, dtype=np.float64)

    oos_df = pl.DataFrame(
        {
            "target_date": oos_dates,
            "actual_rv_ann": actual_v,
            "har_rv_h1_pred_ann": har_v,
            "naive_pred_ann": naive_v,
            "ewma_pred_ann": ewma_v,
        }
    )
    oos_df.write_parquet(out_dir / "oos_forecasts.parquet", compression="zstd")

    final_params = fit_har_rv_h1(daily_rv)
    metrics = {
        "model": "har_rv_h1",
        "source_1m_rows": df_1m.height,
        "resampled_5m_rows": df_5m.height,
        "total_valid_sessions": n_days,
        "min_train_sessions": min_train,
        "oos_sessions": int(actual_v.size),
        "first_oos_date": oos_dates[0],
        "last_oos_date": oos_dates[-1],
        "rmse_ann_vol": {
            "har_rv_h1": round(_rmse(actual_v, har_v), 6),
            "ewma_094": round(_rmse(actual_v, ewma_v), 6),
            "naive": round(_rmse(actual_v, naive_v), 6),
        },
        "qlike_var": {
            "har_rv_h1": round(_qlike(actual_v**2, har_v**2), 6),
            "ewma_094": round(_qlike(actual_v**2, ewma_v**2), 6),
            "naive": round(_qlike(actual_v**2, naive_v**2), 6),
        },
        "mz_r2_var": {
            "har_rv_h1": round(_mz_r2(actual_v**2, har_v**2), 6),
            "ewma_094": round(_mz_r2(actual_v**2, ewma_v**2), 6),
            "naive": round(_mz_r2(actual_v**2, naive_v**2), 6),
        },
        "final_params": {
            "intercept": round(final_params.intercept, 10),
            "beta_daily": round(final_params.beta_daily, 6),
            "beta_weekly": round(final_params.beta_weekly, 6),
            "beta_monthly": round(final_params.beta_monthly, 6),
            "n_obs": final_params.n_obs,
        },
        "latest_rv_h1_forecast_ann": round(
            predict_har_rv_h1_ann(final_params, daily_rv[-22:]), 6
        ),
        "log_note": f"mean_log_rv={round(float(np.mean([log(x) for x in daily_rv])), 4)}",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
