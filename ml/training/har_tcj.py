"""HAR-TCJ (Threshold Bipower Continuous + Jump) daily RV decomposition & WF benchmark.

Implements Corsi, Pirino & Reno (2010, Journal of Econometrics) on 5-minute intraday
log returns strictly within each trading session:
  - ``rv_intraday_5m = sum(r_j^2)`` (including opening bar ``ln(close_0 / open_0)``)
  - ``bv_5m = mu1^(-2) * (M / (M - 1)) * sum(|r_j| * |r_{j-1}|)``, ``mu1 = sqrt(2 / pi)``
  - ``threshold_jump_5m``: returns exceeding ``z_thresh * sqrt(local_var)`` isolated as
    discrete jumps ``TJ_t`` while preserving exact telescoping:
    ``continuous_total_5m + jump_5m == rv_total_5m`` (where overnight gap sits inside
    ``continuous_total_5m`` identically to Stage 1 ``intraday_rv.py``).

Zero imports from ``ml.data_processing`` or ``backend`` (respects ``tach.toml``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ml.training.evaluate import compute_bias, compute_mae, compute_qlike_variance
from ml.training.intraday_rv import (
    CAS2_EFFECTIVE_DATE,
    CAS2_LAST_BAR_MIN_IST,
    OPEN_MIN_IST,
    PRE_CAS2_LAST_BAR_MIN_IST,
    TRADING_DAYS_PER_YEAR,
)

_MU1_SQ_INV: float = math.pi / 2.0  # (sqrt(2 / pi))^(-2)


@dataclass(frozen=True, slots=True)
class HarTcjBenchmarkResult:
    """Same-target expanding walk-forward comparison: HAR-TCJ vs Stage 1 HAR-RV."""

    n_days: int
    n_folds: int
    n_oos: int
    fold0_train_n: int
    jump_day_count: int
    jump_day_share: float
    mean_jump_share_of_rv: float
    har_tcj_beats_har_rv_qlike: bool
    har_tcj_fold_win_rate: float
    models: dict[str, dict[str, float]]


def _decompose_day_returns(
    log_rets: np.ndarray,
    *,
    z_threshold: float = 3.0,
) -> tuple[float, float, float, float]:
    """Return ``(rv, bv, continuous, threshold_jump)`` for one day's 5m log returns."""
    r = np.asarray(log_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    m = int(r.size)
    if m == 0:
        return 0.0, 0.0, 0.0, 0.0
    sq = r * r
    rv = float(np.sum(sq))
    if m < 3 or rv <= 0.0:
        return rv, rv, rv, 0.0

    bv_raw = float(_MU1_SQ_INV * (m / (m - 1)) * np.sum(np.abs(r[1:]) * np.abs(r[:-1])))
    bv = min(bv_raw, rv)
    # Local variance scale per bar from robust bipower variance (clipped > 0).
    local_var = max(bv / float(m), 1e-12)
    thresh_sq = (z_threshold * z_threshold) * local_var
    jump_mask = sq > thresh_sq
    raw_tj = float(np.sum(sq[jump_mask])) if np.any(jump_mask) else 0.0
    # Bound jump component cleanly by max(RV - BV, 0) to prevent stripping smooth vol bursts.
    excess = max(rv - bv, 0.0)
    tj = min(raw_tj, excess)
    continuous = max(rv - tj, 0.0)
    return rv, bv, continuous, tj


def build_daily_tcj_from_1min(
    candles_1m: pl.DataFrame,
    *,
    min_1m_bars: int = 200,
    max_flat_ratio: float = 0.50,
    z_threshold: float = 3.0,
    min_variance_floor: float = 1e-10,
) -> pl.DataFrame:
    """Build daily 5m RV, BV, continuous, threshold-jump, and overnight variance table."""
    last_bar = (
        pl.when(pl.col("trade_date") >= CAS2_EFFECTIVE_DATE)
        .then(pl.lit(CAS2_LAST_BAR_MIN_IST))
        .otherwise(pl.lit(PRE_CAS2_LAST_BAR_MIN_IST))
    )
    sess = (
        candles_1m.with_columns(
            (
                pl.col("timestamp_ist").dt.hour().cast(pl.Int32) * 60
                + pl.col("timestamp_ist").dt.minute().cast(pl.Int32)
            ).alias("_min_ist")
        )
        .filter((pl.col("_min_ist") >= OPEN_MIN_IST) & (pl.col("_min_ist") <= last_bar))
        .filter(
            (pl.col("open") > 0.0)
            & (pl.col("close") > 0.0)
            & (pl.col("high") > 0.0)
            & (pl.col("low") > 0.0)
        )
        .sort(["trade_date", "timestamp_ist"])
    )

    # Filter truncated or flat special sessions (matching Stage 1 hygiene).
    day_stats = (
        sess.group_by("trade_date")
        .agg(
            pl.len().cast(pl.Int32).alias("n_1m"),
            (pl.col("high") == pl.col("low")).mean().alias("flat_ratio"),
            pl.col("open").first().alias("day_open"),
            pl.col("close").last().alias("day_close"),
        )
        .filter((pl.col("n_1m") >= min_1m_bars) & (pl.col("flat_ratio") <= max_flat_ratio))
        .sort("trade_date")
    )
    kept_dates = day_stats["trade_date"].implode()
    bars_5m = (
        sess.filter(pl.col("trade_date").is_in(kept_dates))
        .with_columns(pl.col("timestamp_ist").dt.truncate("5m").alias("bar_5m"))
        .group_by(["trade_date", "bar_5m"])
        .agg(pl.col("open").first().alias("open"), pl.col("close").last().alias("close"))
        .sort(["trade_date", "bar_5m"])
        .with_columns(pl.col("close").shift(1).over("trade_date").alias("_prev_close"))
        .with_columns(
            pl.when(pl.col("_prev_close").is_null())
            .then((pl.col("close") / pl.col("open")).log())
            .otherwise((pl.col("close") / pl.col("_prev_close")).log())
            .alias("_log_ret")
        )
    )

    # Separate overnight squared return strictly between kept consecutive sessions.
    on_df = (
        day_stats.with_columns(pl.col("day_close").shift(1).alias("_prev_day_close"))
        .with_columns(
            pl.when(pl.col("_prev_day_close").is_null())
            .then(pl.lit(0.0))
            .otherwise((pl.col("day_open") / pl.col("_prev_day_close")).log().pow(2))
            .alias("rv_overnight")
        )
        .select(["trade_date", "rv_overnight"])
    )
    on_map = {r["trade_date"]: float(r["rv_overnight"]) for r in on_df.to_dicts()}

    rows: list[dict[str, Any]] = []
    for (td,), grp in bars_5m.group_by(["trade_date"], maintain_order=True):
        rets = grp["_log_ret"].to_numpy().astype(np.float64)
        rv_i, bv_i, cont_i, tj_i = _decompose_day_returns(rets, z_threshold=z_threshold)
        rv_on = on_map.get(td, 0.0)
        rv_total = max(rv_i + rv_on, min_variance_floor)
        cont_total = max(cont_i + rv_on, min_variance_floor)
        rows.append(
            {
                "trade_date": td,
                "rv_intraday_5m": rv_i,
                "bv_5m": bv_i,
                "continuous_5m": cont_i,
                "jump_5m": tj_i,
                "rv_overnight": rv_on,
                "rv_total_5m": rv_total,
                "continuous_total_5m": cont_total,
            }
        )
    return pl.DataFrame(rows).sort("trade_date")


def _fit_ols_predict_jensen(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Fit ridge OLS in log space and return Jensen-corrected variance predictions."""
    n_tr, p = x_tr.shape
    design_tr = np.column_stack([np.ones(n_tr), x_tr])
    reg = np.eye(p + 1, dtype=np.float64) * ridge
    reg[0, 0] = 0.0
    beta = np.linalg.solve(design_tr.T @ design_tr + reg, design_tr.T @ y_tr)
    resid = y_tr - design_tr @ beta
    resid_var = float(np.var(resid, ddof=p + 1)) if n_tr > p + 1 else float(np.var(resid))
    design_te = np.column_stack([np.ones(x_te.shape[0]), x_te])
    pred_log = design_te @ beta
    return np.exp(pred_log + 0.5 * resid_var)


def _score_var_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.maximum(np.asarray(y_true, dtype=np.float64), 1e-12)
    yp = np.maximum(np.asarray(y_pred, dtype=np.float64), 1e-12)
    yt_ann = np.sqrt(yt * TRADING_DAYS_PER_YEAR)
    yp_ann = np.sqrt(yp * TRADING_DAYS_PER_YEAR)
    return {
        "qlike_var": round(float(compute_qlike_variance(yt, yp)), 5),
        "rmse_ann_vol": round(float(np.sqrt(np.mean((yp_ann - yt_ann) ** 2))), 6),
        "mae_ann_vol": round(float(compute_mae(yt_ann, yp_ann)), 6),
        "bias_ann_vol": round(float(compute_bias(yt_ann, yp_ann)), 6),
    }


def benchmark_har_tcj_vs_har_rv(
    daily_tcj: pl.DataFrame,
    *,
    initial_train_days: int = 273,
    test_window_days: int = 21,
    step_days: int = 21,
    min_variance_floor: float = 1e-10,
) -> HarTcjBenchmarkResult:
    """Expanding walk-forward benchmark comparing HAR-TCJ vs Stage 1 HAR-RV on 5m RV."""
    df = daily_tcj.sort("trade_date")
    rv = np.maximum(df["rv_total_5m"].to_numpy().astype(np.float64), min_variance_floor)
    cont = np.maximum(df["continuous_total_5m"].to_numpy().astype(np.float64), min_variance_floor)
    jump = np.maximum(df["jump_5m"].to_numpy().astype(np.float64), 0.0)
    n = rv.size

    # Full-window causal 1d/5d/22d lags (first valid index is 21).
    start_idx = 21
    idx_list = np.arange(start_idx, n - 1, dtype=np.int64)
    x_har = np.empty((idx_list.size, 3), dtype=np.float64)
    x_tcj = np.empty((idx_list.size, 4), dtype=np.float64)
    y_next = np.empty(idx_list.size, dtype=np.float64)
    yday_pred = np.empty(idx_list.size, dtype=np.float64)
    avg22_pred = np.empty(idx_list.size, dtype=np.float64)

    for k, i in enumerate(idx_list):
        rv_d = rv[i]
        rv_w = float(np.mean(rv[i - 4 : i + 1]))
        rv_m = float(np.mean(rv[i - 21 : i + 1]))
        c_d = cont[i]
        c_w = float(np.mean(cont[i - 4 : i + 1]))
        c_m = float(np.mean(cont[i - 21 : i + 1]))
        x_har[k] = [math.log(rv_d), math.log(rv_w), math.log(rv_m)]
        # Scale jump ratio cleanly inside log1p so zero-jump days stay exactly 0.0.
        j_ratio = jump[i] / max(rv_m, min_variance_floor)
        x_tcj[k] = [math.log(c_d), math.log(c_w), math.log(c_m), math.log1p(j_ratio)]
        y_next[k] = rv[i + 1]
        yday_pred[k] = rv_d
        avg22_pred[k] = rv_m

    y_log = np.log(y_next)
    # Match Stage 1 fold 0 train_n == 252 after 21-day lag warmup.
    train_start_offset = max(24, initial_train_days - start_idx)
    oos_y: list[np.ndarray] = []
    oos_har: list[np.ndarray] = []
    oos_tcj: list[np.ndarray] = []
    oos_yday: list[np.ndarray] = []
    oos_avg22: list[np.ndarray] = []
    fold_wins = 0
    n_folds = 0
    fold0_train_n = 0

    pos = train_start_offset
    while pos + test_window_days <= idx_list.size:
        tr_end = pos - 1  # 1-day purge so label y_next[tr_end-1] does not touch test_start.
        if n_folds == 0:
            fold0_train_n = tr_end
        p_har = _fit_ols_predict_jensen(
            x_har[:tr_end], y_log[:tr_end], x_har[pos : pos + test_window_days]
        )
        p_tcj = _fit_ols_predict_jensen(
            x_tcj[:tr_end], y_log[:tr_end], x_tcj[pos : pos + test_window_days]
        )
        yt = y_next[pos : pos + test_window_days]
        if compute_qlike_variance(yt, p_tcj) < compute_qlike_variance(yt, p_har):
            fold_wins += 1
        oos_y.append(yt)
        oos_har.append(p_har)
        oos_tcj.append(p_tcj)
        oos_yday.append(yday_pred[pos : pos + test_window_days])
        oos_avg22.append(avg22_pred[pos : pos + test_window_days])
        n_folds += 1
        pos += step_days

    yt_all = np.concatenate(oos_y)
    har_all = np.concatenate(oos_har)
    tcj_all = np.concatenate(oos_tcj)
    models = {
        "yesterday_rv": _score_var_preds(yt_all, np.concatenate(oos_yday)),
        "avg_22d_rv": _score_var_preds(yt_all, np.concatenate(oos_avg22)),
        "har_rv_5m_log": _score_var_preds(yt_all, har_all),
        "har_tcj_5m_log": _score_var_preds(yt_all, tcj_all),
    }
    jump_days = int(np.sum(jump > 0.0))
    return HarTcjBenchmarkResult(
        n_days=int(n),
        n_folds=n_folds,
        n_oos=int(yt_all.size),
        fold0_train_n=int(fold0_train_n),
        jump_day_count=jump_days,
        jump_day_share=round(jump_days / float(n), 4),
        mean_jump_share_of_rv=round(float(np.mean(jump / rv)), 4),
        har_tcj_beats_har_rv_qlike=(
            models["har_tcj_5m_log"]["qlike_var"] < models["har_rv_5m_log"]["qlike_var"]
        ),
        har_tcj_fold_win_rate=round(fold_wins / float(max(1, n_folds)), 4),
        models=models,
    )
