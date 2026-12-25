"""Stage 3 multinomial L2 Logistic Regression entry model (separate CE & PE).

- Optimizer: ``sklearn.linear_model.LogisticRegression`` (``l1_ratio=0.0``, ``solver="lbfgs"``)
- Temperature scaling: ``scipy.optimize.minimize_scalar`` on a later calibration date slice
- Splitting: purged walk-forward by ``trade_date`` with embargo; every trade & day in 1 fold
- Final test guard: held-out final test slice can be consumed exactly once per run
- Safety gate: below ``125`` usable trading days, automatically runs in ``pipeline_test``
  mode and stamps ``trading_eligible=False`` / ``PIPELINE_TEST_NOT_FOR_TRADING``
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.training.artifacts import ModelBundlePaths, write_model_artifact_bundle

MODEL_VERSION = "1.0.0"
FEATURE_VERSION = "intraday_v2"
CLASS_IDS: tuple[int, int, int] = (0, 1, 2)  # STOP, TIMEOUT, TARGET
CLASS_NAMES: tuple[str, str, str] = ("STOP", "TIMEOUT", "TARGET")
INTRADAY_V2_FEATURES: tuple[str, ...] = (
    "opening_momentum_30m",
    "spot_return_15m",
    "spot_return_30m",
    "vwap_distance_atr",
    "order_flow_imbalance",
    "book_pressure",
    "session_time_bucket",
    "trading_days_to_expiry",
)
MIN_USABLE_DAYS_FOR_TRADING = 125


@dataclass(frozen=True, slots=True)
class EntryLogRegConfig:
    """Configuration for Stage 3 CE/PE multinomial L2 Logistic Regression."""

    l2_alpha: float = 1.0
    max_iter: int = 1000
    seed: int = 42
    min_usable_days: int = MIN_USABLE_DAYS_FOR_TRADING
    purge_days: int = 1
    embargo_days: int = 1
    n_cal_days: int = 15
    n_final_test_days: int = 20
    n_wf_folds: int = 3
    ece_bins: int = 10
    random_entry_trials: int = 500


@dataclass(frozen=True, slots=True)
class DateSplits:
    """Date-level strictly ordered train / calibration / final-test split."""

    mode: str  # "full_validation" | "pipeline_test"
    wf_folds: list[tuple[list[date], list[date]]]  # (train_dates, val_dates)
    full_train_dates: list[date]
    cal_dates: list[date]
    final_test_dates: list[date]
    notes: list[str]


class FinalTestGuard:
    """Enforces single-use access to the held-out final test slice."""

    def __init__(self, final_test_dates: list[date]) -> None:
        self._dates = list(final_test_dates)
        self._consumed = False

    def consume(self) -> list[date]:
        if self._consumed:
            raise RuntimeError("Final test slice has already been consumed; reuse forbidden.")
        self._consumed = True
        return list(self._dates)


@dataclass(frozen=True, slots=True)
class FittedPreprocess:
    """In-fold median imputer + StandardScaler fitted strictly on training dates."""

    medians: np.ndarray
    scaler: StandardScaler


@dataclass(frozen=True, slots=True)
class FittedEntryModel:
    """Serializable parameters of a single CE or PE multinomial L2 LogisticRegression."""

    option_type: str
    classes_present: list[int]
    preprocess: FittedPreprocess
    coef: np.ndarray  # shape (3, n_features)
    intercept: np.ndarray  # shape (3,)
    temperature: float
    class_priors: np.ndarray  # shape (3,)
    class_mean_pnl_base: np.ndarray  # shape (3,)
    class_mean_pnl_stress: np.ndarray  # shape (3,)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return np.asarray(exp_l / np.sum(exp_l, axis=1, keepdims=True), dtype=np.float64)


def weighted_log_loss(
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    eps: float = 1e-15,
) -> float:
    p = np.clip(probs, eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    chosen = p[np.arange(y_true.size), y_true.astype(np.int64)]
    losses = -np.log(chosen)
    if weights is None:
        return float(np.mean(losses))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.sum(w * losses) / np.maximum(np.sum(w), 1e-12))


def multiclass_brier(
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(y_true.size), y_true.astype(np.int64)] = 1.0
    sq = np.sum((probs - one_hot) ** 2, axis=1)
    if weights is None:
        return float(np.mean(sq))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.sum(w * sq) / np.maximum(np.sum(w), 1e-12))


def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute top-class Expected Calibration Error (ECE) and reliability bins."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float | int]] = []
    n = float(max(1, y_true.size))
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(conf[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bins_out.append(
            {
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "count": cnt,
                "mean_conf": round(avg_conf, 4),
                "mean_acc": round(avg_acc, 4),
            }
        )
    return float(ece), bins_out


def compute_confusion_matrix_3x3(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    cm = np.zeros((3, 3), dtype=np.int64)
    for yt, yp in zip(y_true.astype(np.int64), y_pred.astype(np.int64), strict=True):
        if 0 <= yt < 3 and 0 <= yp < 3:
            cm[yt, yp] += 1
    return [[int(v) for v in row] for row in cm]


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Fit positive scalar temperature ``T`` minimizing weighted multinomial NLL."""
    if y_true.size < 5 or np.unique(y_true).size < 2:
        return 1.0

    def _obj(temp: float) -> float:
        return weighted_log_loss(y_true, softmax_rows(logits / temp), weights)

    res = minimize_scalar(_obj, bounds=(0.05, 20.0), method="bounded")
    if not res.success or not np.isfinite(res.x):
        return 1.0
    return float(np.clip(float(res.x), 0.05, 20.0))


def fit_preprocess_strict(x_train_raw: np.ndarray) -> FittedPreprocess:
    """Fit median imputer and StandardScaler strictly on training rows."""
    x = np.asarray(x_train_raw, dtype=np.float64)
    medians = np.zeros(x.shape[1], dtype=np.float64)
    for j in range(x.shape[1]):
        col = x[:, j]
        finite = col[np.isfinite(col)]
        medians[j] = float(np.median(finite)) if finite.size > 0 else 0.0
    imputed = np.where(np.isfinite(x), x, medians[None, :])
    scaler = StandardScaler()
    scaler.fit(imputed)
    return FittedPreprocess(medians=medians, scaler=scaler)


def transform_preprocess(prep: FittedPreprocess, x_raw: np.ndarray) -> np.ndarray:
    x = np.asarray(x_raw, dtype=np.float64)
    imputed = np.where(np.isfinite(x), x, prep.medians[None, :])
    return np.asarray(prep.scaler.transform(imputed), dtype=np.float64)


def fit_entry_logreg(
    *,
    option_type: str,
    x_train_raw: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    pnl_base_train: np.ndarray,
    pnl_stress_train: np.ndarray,
    cfg: EntryLogRegConfig,
    temperature: float = 1.0,
) -> FittedEntryModel:
    """Fit standardized multinomial L2 LogisticRegression strictly on training rows."""
    prep = fit_preprocess_strict(x_train_raw)
    x_tr = transform_preprocess(prep, x_train_raw)
    present = sorted(int(c) for c in np.unique(y_train))
    if len(present) < 2:
        raise ValueError(f"{option_type}: need >= 2 classes in training fold, got {present}")

    clf = LogisticRegression(
        alpha=cfg.l2_alpha,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=cfg.max_iter,
        random_state=cfg.seed,
    )
    clf.fit(x_tr, y_train.astype(np.int64), sample_weight=w_train)

    # Expand coefficients to full 3-class [STOP=0, TIMEOUT=1, TARGET=2] layout.
    n_feat = x_tr.shape[1]
    coef_full = np.full((3, n_feat), 0.0, dtype=np.float64)
    intercept_full = np.full(3, -30.0, dtype=np.float64)
    if len(present) == 2:
        # Binary sklearn LogisticRegression stores a single row for classes_[1].
        c_pos = int(clf.classes_[1])
        c_neg = int(clf.classes_[0])
        coef_full[c_pos] = 0.5 * clf.coef_[0]
        coef_full[c_neg] = -0.5 * clf.coef_[0]
        intercept_full[c_pos] = 0.5 * float(clf.intercept_[0])
        intercept_full[c_neg] = -0.5 * float(clf.intercept_[0])
    else:
        for row_i, cls_id in enumerate(clf.classes_):
            coef_full[int(cls_id)] = clf.coef_[row_i]
            intercept_full[int(cls_id)] = float(clf.intercept_[row_i])

    # Training-fold class priors and class-conditional mean net P&L (strictly causal).
    w_sum = float(np.maximum(np.sum(w_train), 1e-12))
    priors = np.zeros(3, dtype=np.float64)
    mean_base = np.zeros(3, dtype=np.float64)
    mean_stress = np.zeros(3, dtype=np.float64)
    overall_base = float(np.sum(w_train * pnl_base_train) / w_sum)
    overall_stress = float(np.sum(w_train * pnl_stress_train) / w_sum)
    for c in CLASS_IDS:
        mask = y_train == c
        if np.any(mask):
            wc = w_train[mask]
            wc_sum = float(np.maximum(np.sum(wc), 1e-12))
            priors[c] = float(np.sum(wc) / w_sum)
            mean_base[c] = float(np.sum(wc * pnl_base_train[mask]) / wc_sum)
            mean_stress[c] = float(np.sum(wc * pnl_stress_train[mask]) / wc_sum)
        else:
            priors[c] = 0.0
            mean_base[c] = overall_base
            mean_stress[c] = overall_stress

    return FittedEntryModel(
        option_type=option_type,
        classes_present=present,
        preprocess=prep,
        coef=coef_full,
        intercept=intercept_full,
        temperature=temperature,
        class_priors=priors,
        class_mean_pnl_base=mean_base,
        class_mean_pnl_stress=mean_stress,
    )


def predict_logits(model: FittedEntryModel, x_raw: np.ndarray) -> np.ndarray:
    xs = transform_preprocess(model.preprocess, x_raw)
    return np.asarray(xs @ model.coef.T + model.intercept[None, :], dtype=np.float64)


def predict_proba_calibrated(
    model: FittedEntryModel,
    x_raw: np.ndarray,
    *,
    temperature: float | None = None,
) -> np.ndarray:
    eff_t = model.temperature if temperature is None else temperature
    return softmax_rows(predict_logits(model, x_raw) / eff_t)


def build_date_purged_splits(
    unique_dates: list[date],
    cfg: EntryLogRegConfig,
) -> DateSplits:
    """Build strictly chronological, purged & embargoed date-level splits."""
    dates = sorted(unique_dates)
    n = len(dates)
    notes: list[str] = []
    if n < 2:
        raise ValueError(f"Need at least 2 unique trading dates to split, got {n}.")

    mode = "full_validation" if n >= cfg.min_usable_days else "pipeline_test"
    if mode == "pipeline_test":
        notes.append(
            f"Only {n} usable day(s) < {cfg.min_usable_days}; running in pipeline_test mode "
            "(NOT FOR TRADING)."
        )

    # Small-sample fallback for pipeline verification (e.g. 2-day local capture).
    min_needed_for_full = (
        cfg.n_final_test_days + cfg.n_cal_days + 2 * (cfg.purge_days + cfg.embargo_days) + 20
    )
    if n < min_needed_for_full:
        if n >= 5:
            p = 1 if n >= 7 else 0
            test_len = max(1, n // 5)
            cal_len = max(1, n // 5)
            test_dates = dates[-test_len:]
            cal_end = n - test_len - p
            cal_start = max(1 + p, cal_end - cal_len)
            cal_dates = dates[cal_start:cal_end]
            train_end = max(1, cal_start - p)
            train_dates = dates[:train_end]
            wf_folds: list[tuple[list[date], list[date]]] = []
            if len(train_dates) >= 3:
                split_pt = len(train_dates) // 2
                wf_folds.append((train_dates[:split_pt], train_dates[split_pt + p :]))
            notes.append(
                f"Compact split used ({len(train_dates)} train / {len(cal_dates)} cal / "
                f"{len(test_dates)} final test, purge={p})."
            )
            return DateSplits(
                mode=mode,
                wf_folds=wf_folds,
                full_train_dates=train_dates,
                cal_dates=cal_dates,
                final_test_dates=test_dates,
                notes=notes,
            )
        # Ultra-small (< 5 days, e.g. current 2-day local dataset): Day 1..N-1 train, Day N test.
        train_dates = dates[:-1]
        test_dates = dates[-1:]
        notes.append(
            f"insufficient_days_for_separate_cal ({n} day(s)); "
            f"using {len(train_dates)} train / 0 cal / {len(test_dates)} test."
        )
        return DateSplits(
            mode=mode,
            wf_folds=[],
            full_train_dates=train_dates,
            cal_dates=[],
            final_test_dates=test_dates,
            notes=notes,
        )

    # Full production-grade purged & embargoed chronological split.
    p_gap = max(1, cfg.purge_days)
    e_gap = max(1, cfg.embargo_days)
    final_test_dates = dates[-cfg.n_final_test_days :]
    cal_end = n - cfg.n_final_test_days - p_gap
    cal_start = cal_end - cfg.n_cal_days
    cal_dates = dates[cal_start:cal_end]
    train_pool_end = cal_start - e_gap
    train_pool = dates[:train_pool_end]

    # Expanding purged walk-forward folds strictly inside train_pool.
    wf_folds = []
    n_pool = len(train_pool)
    val_size = max(5, n_pool // (cfg.n_wf_folds + 2))
    for k in range(cfg.n_wf_folds):
        val_end = n_pool - (cfg.n_wf_folds - 1 - k) * val_size
        val_start = val_end - val_size
        tr_end = val_start - p_gap
        if tr_end >= 20 and val_end > val_start:
            wf_folds.append((train_pool[:tr_end], train_pool[val_start:val_end]))

    return DateSplits(
        mode=mode,
        wf_folds=wf_folds,
        full_train_dates=train_pool,
        cal_dates=cal_dates,
        final_test_dates=final_test_dates,
        notes=notes,
    )


def _eval_ev_metrics(
    *,
    probs: np.ndarray,
    pnl_base: np.ndarray,
    pnl_stress: np.ndarray,
    class_mean_base: np.ndarray,
    class_mean_stress: np.ndarray,
    seed: int,
    n_trials: int,
) -> dict[str, Any]:
    exp_base = probs @ class_mean_base
    exp_stress = probs @ class_mean_stress
    enter_base = exp_base > 0.0
    enter_stress = exp_stress > 0.0

    def _summarize(enter: np.ndarray, pnl: np.ndarray) -> dict[str, Any]:
        n_ent = int(np.sum(enter))
        n_tot = int(pnl.size)
        tot_pnl = float(np.sum(pnl[enter])) if n_ent > 0 else 0.0
        mean_trade = float(np.mean(pnl[enter])) if n_ent > 0 else 0.0
        mean_row = float(tot_pnl / max(1, n_tot))
        # Analytic + Monte Carlo random-entry baseline matching exact entry count.
        rand_analytic_total = float(n_ent * float(np.mean(pnl))) if n_ent > 0 else 0.0
        rng = np.random.default_rng(seed)
        if 0 < n_ent < n_tot:
            mc_totals = np.array(
                [
                    float(np.sum(pnl[rng.choice(n_tot, size=n_ent, replace=False)]))
                    for _ in range(n_trials)
                ]
            )
            mc_mean = float(np.mean(mc_totals))
            mc_p95 = float(np.quantile(mc_totals, 0.95))
        else:
            mc_mean = rand_analytic_total
            mc_p95 = rand_analytic_total
        return {
            "entries": n_ent,
            "entry_rate": round(n_ent / max(1, n_tot), 4),
            "total_net_pnl_inr": round(tot_pnl, 2),
            "mean_net_pnl_per_trade_inr": round(mean_trade, 2),
            "mean_net_pnl_per_row_inr": round(mean_row, 2),
            "random_baseline_expected_total_inr": round(rand_analytic_total, 2),
            "random_baseline_mc_mean_total_inr": round(mc_mean, 2),
            "random_baseline_mc_p95_total_inr": round(mc_p95, 2),
        }

    return {
        "brokerage_0_base": _summarize(enter_base, pnl_base),
        "brokerage_20_stress": _summarize(enter_stress, pnl_stress),
    }


def _score_predictions(
    *,
    y_true: np.ndarray,
    weights: np.ndarray,
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    pnl_base: np.ndarray,
    pnl_stress: np.ndarray,
    model: FittedEntryModel,
    cfg: EntryLogRegConfig,
) -> dict[str, Any]:
    pred_cls = np.argmax(probs_cal, axis=1)
    ece_raw, _ = compute_ece(y_true, probs_raw, n_bins=cfg.ece_bins)
    ece_cal, bins_cal = compute_ece(y_true, probs_cal, n_bins=cfg.ece_bins)

    # Class-frequency baseline (training priors repeated for every row)
    prior_probs = np.tile(model.class_priors[None, :], (y_true.size, 1))
    ece_prior, _ = compute_ece(y_true, prior_probs, n_bins=cfg.ece_bins)

    return {
        "n_rows": int(y_true.size),
        "class_names": list(CLASS_NAMES),
        "temperature": round(model.temperature, 6),
        "logreg_raw": {
            "log_loss": round(weighted_log_loss(y_true, probs_raw, weights), 6),
            "brier": round(multiclass_brier(y_true, probs_raw, weights), 6),
            "ece": round(ece_raw, 6),
        },
        "logreg_calibrated": {
            "log_loss": round(weighted_log_loss(y_true, probs_cal, weights), 6),
            "brier": round(multiclass_brier(y_true, probs_cal, weights), 6),
            "ece": round(ece_cal, 6),
            "reliability_bins": bins_cal,
            "confusion_matrix": compute_confusion_matrix_3x3(y_true, pred_cls),
            "net_ev": _eval_ev_metrics(
                probs=probs_cal,
                pnl_base=pnl_base,
                pnl_stress=pnl_stress,
                class_mean_base=model.class_mean_pnl_base,
                class_mean_stress=model.class_mean_pnl_stress,
                seed=cfg.seed,
                n_trials=cfg.random_entry_trials,
            ),
        },
        "class_frequency_baseline": {
            "log_loss": round(weighted_log_loss(y_true, prior_probs, weights), 6),
            "brier": round(multiclass_brier(y_true, prior_probs, weights), 6),
            "ece": round(ece_prior, 6),
            "net_ev": _eval_ev_metrics(
                probs=prior_probs,
                pnl_base=pnl_base,
                pnl_stress=pnl_stress,
                class_mean_base=model.class_mean_pnl_base,
                class_mean_stress=model.class_mean_pnl_stress,
                seed=cfg.seed,
                n_trials=cfg.random_entry_trials,
            ),
        },
    }


def _extract_arrays(
    sub: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.column_stack(
        [sub[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in INTRADAY_V2_FEATURES]
    )
    y = sub["label"].to_numpy().astype(np.int64)
    w = sub["sample_weight"].to_numpy().astype(np.float64)
    pnl_b = sub["net_pnl_base_inr"].to_numpy().astype(np.float64)
    pnl_s = sub["net_pnl_stress_inr"].to_numpy().astype(np.float64)
    return x, y, w, pnl_b, pnl_s


def _train_one_option_type(
    *,
    df_all: pl.DataFrame,
    option_type: str,
    dataset_path: Path,
    models_root: Path,
    cfg: EntryLogRegConfig,
    reproduce_command: str,
) -> tuple[ModelBundlePaths, dict[str, Any]]:
    sub = df_all.filter(pl.col("option_type") == option_type).sort(
        ["trade_date", "decision_time_ist", "trading_symbol"]
    )
    unique_dates = sorted(d for d in sub["trade_date"].unique().to_list() if isinstance(d, date))
    splits = build_date_purged_splits(unique_dates, cfg)
    test_guard = FinalTestGuard(splits.final_test_dates)

    # Walk-forward evaluation inside training pool.
    wf_metrics: list[dict[str, Any]] = []
    for f_idx, (tr_dates, val_dates) in enumerate(splits.wf_folds):
        tr_df = sub.filter(pl.col("trade_date").is_in(tr_dates))
        val_df = sub.filter(pl.col("trade_date").is_in(val_dates))
        if tr_df.is_empty() or val_df.is_empty() or tr_df["label"].n_unique() < 2:
            continue
        x_tr, y_tr, w_tr, pb_tr, ps_tr = _extract_arrays(tr_df)
        x_val, y_val, w_val, _pb_v, _ps_v = _extract_arrays(val_df)
        f_model = fit_entry_logreg(
            option_type=option_type,
            x_train_raw=x_tr,
            y_train=y_tr,
            w_train=w_tr,
            pnl_base_train=pb_tr,
            pnl_stress_train=ps_tr,
            cfg=cfg,
        )
        probs_v = predict_proba_calibrated(f_model, x_val, temperature=1.0)
        wf_metrics.append(
            {
                "fold_id": f_idx,
                "train_dates": [str(tr_dates[0]), str(tr_dates[-1])],
                "val_dates": [str(val_dates[0]), str(val_dates[-1])],
                "train_rows": int(tr_df.height),
                "val_rows": int(val_df.height),
                "val_log_loss": round(weighted_log_loss(y_val, probs_v, w_val), 6),
                "val_brier": round(multiclass_brier(y_val, probs_v, w_val), 6),
            }
        )

    # Fit main model strictly on full_train_dates.
    train_df = sub.filter(pl.col("trade_date").is_in(splits.full_train_dates))
    x_tr, y_tr, w_tr, pb_tr, ps_tr = _extract_arrays(train_df)
    model = fit_entry_logreg(
        option_type=option_type,
        x_train_raw=x_tr,
        y_train=y_tr,
        w_train=w_tr,
        pnl_base_train=pb_tr,
        pnl_stress_train=ps_tr,
        cfg=cfg,
        temperature=1.0,
    )

    # Fit temperature strictly on later calibration date slice (if available).
    temperature = 1.0
    if splits.cal_dates:
        cal_df = sub.filter(pl.col("trade_date").is_in(splits.cal_dates))
        if not cal_df.is_empty():
            x_cal, y_cal, w_cal, _pb_c, _ps_c = _extract_arrays(cal_df)
            logits_cal = predict_logits(model, x_cal)
            temperature = fit_temperature_scaling(logits_cal, y_cal, w_cal)
    model = FittedEntryModel(
        option_type=model.option_type,
        classes_present=model.classes_present,
        preprocess=model.preprocess,
        coef=model.coef,
        intercept=model.intercept,
        temperature=temperature,
        class_priors=model.class_priors,
        class_mean_pnl_base=model.class_mean_pnl_base,
        class_mean_pnl_stress=model.class_mean_pnl_stress,
    )

    # Evaluate final held-out test slice EXACTLY ONCE via FinalTestGuard.
    final_test_dates = test_guard.consume()
    test_df = sub.filter(pl.col("trade_date").is_in(final_test_dates))
    x_te, y_te, w_te, pb_te, ps_te = _extract_arrays(test_df)
    probs_raw = predict_proba_calibrated(model, x_te, temperature=1.0)
    probs_cal = predict_proba_calibrated(model, x_te, temperature=model.temperature)
    test_scores = _score_predictions(
        y_true=y_te,
        weights=w_te,
        probs_raw=probs_raw,
        probs_cal=probs_cal,
        pnl_base=pb_te,
        pnl_stress=ps_te,
        model=model,
        cfg=cfg,
    )

    trading_eligible = splits.mode == "full_validation"
    status_label = "SHADOW_ELIGIBLE" if trading_eligible else "PIPELINE_TEST_NOT_FOR_TRADING"
    model_name = f"entry_logreg_{option_type.lower()}"

    oos_df = test_df.select(
        "trade_date",
        "decision_time_ist",
        "trading_symbol",
        "option_type",
        "label",
        "exit_reason",
        "sample_weight",
        "net_pnl_base_inr",
        "net_pnl_stress_inr",
    ).with_columns(
        pl.Series("p_stop_raw", probs_raw[:, 0]),
        pl.Series("p_timeout_raw", probs_raw[:, 1]),
        pl.Series("p_target_raw", probs_raw[:, 2]),
        pl.Series("p_stop_cal", probs_cal[:, 0]),
        pl.Series("p_timeout_cal", probs_cal[:, 1]),
        pl.Series("p_target_cal", probs_cal[:, 2]),
        pl.Series("expected_pnl_base_inr", probs_cal @ model.class_mean_pnl_base),
        pl.Series("expected_pnl_stress_inr", probs_cal @ model.class_mean_pnl_stress),
    )

    config_payload = {
        "option_type": option_type,
        "l2_alpha": cfg.l2_alpha,
        "l1_ratio": 0.0,
        "solver": "lbfgs",
        "max_iter": cfg.max_iter,
        "seed": cfg.seed,
        "min_usable_days": cfg.min_usable_days,
        "purge_days": cfg.purge_days,
        "embargo_days": cfg.embargo_days,
        "n_cal_days": cfg.n_cal_days,
        "n_final_test_days": cfg.n_final_test_days,
        "n_wf_folds": cfg.n_wf_folds,
        "ece_bins": cfg.ece_bins,
        "random_entry_trials": cfg.random_entry_trials,
    }
    model_payload = {
        "option_type": option_type,
        "classes": list(CLASS_IDS),
        "class_names": list(CLASS_NAMES),
        "classes_present_in_train": model.classes_present,
        "feature_names": list(INTRADAY_V2_FEATURES),
        "imputer_medians": [float(v) for v in model.preprocess.medians],
        "scaler_mean": [float(v) for v in model.preprocess.scaler.mean_],
        "scaler_scale": [float(v) for v in model.preprocess.scaler.scale_],
        "coef": [[float(v) for v in row] for row in model.coef],
        "intercept": [float(v) for v in model.intercept],
        "temperature": float(model.temperature),
        "class_priors": [float(v) for v in model.class_priors],
        "class_mean_pnl_base_inr": [float(v) for v in model.class_mean_pnl_base],
        "class_mean_pnl_stress_inr": [float(v) for v in model.class_mean_pnl_stress],
    }
    data_date_range = {
        "start_date": unique_dates[0].isoformat(),
        "end_date": unique_dates[-1].isoformat(),
        "n_usable_days": len(unique_dates),
        "train_dates": [str(splits.full_train_dates[0]), str(splits.full_train_dates[-1])],
        "train_n_days": len(splits.full_train_dates),
        "cal_dates": (
            [str(splits.cal_dates[0]), str(splits.cal_dates[-1])] if splits.cal_dates else []
        ),
        "cal_n_days": len(splits.cal_dates),
        "final_test_dates": [str(final_test_dates[0]), str(final_test_dates[-1])],
        "final_test_n_days": len(final_test_dates),
        "total_rows": int(sub.height),
    }
    metrics_payload = {
        "mode": splits.mode,
        "trading_eligible": trading_eligible,
        "status_label": status_label,
        "notes": splits.notes,
        "summary": {
            "log_loss_cal": test_scores["logreg_calibrated"]["log_loss"],
            "brier_cal": test_scores["logreg_calibrated"]["brier"],
            "ece_cal": test_scores["logreg_calibrated"]["ece"],
            "prior_log_loss": test_scores["class_frequency_baseline"]["log_loss"],
            "net_pnl_base_inr": test_scores["logreg_calibrated"]["net_ev"]["brokerage_0_base"][
                "total_net_pnl_inr"
            ],
            "net_pnl_stress_inr": test_scores["logreg_calibrated"]["net_ev"]["brokerage_20_stress"][
                "total_net_pnl_inr"
            ],
        },
        "walk_forward_folds": wf_metrics,
        "final_test": test_scores,
    }

    paths = write_model_artifact_bundle(
        models_root=models_root,
        model_name=model_name,
        model_version=MODEL_VERSION,
        feature_version=FEATURE_VERSION,
        data_date_range=data_date_range,
        input_files=[dataset_path],
        config_payload=config_payload,
        model_payload=model_payload,
        metrics_payload=metrics_payload,
        oos_predictions=oos_df,
        reproduce_command=reproduce_command,
        trading_eligible=trading_eligible,
        status_label=status_label,
    )
    return paths, metrics_payload


def run_stage3_entry_logreg(
    *,
    dataset_path: Path,
    models_root: Path,
    cfg: EntryLogRegConfig | None = None,
    reproduce_command: str = "python scripts/train_entry_logreg.py",
) -> dict[str, Any]:
    """Train/test separate CE and PE multinomial L2 Logistic Regression models."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset Parquet not found: {dataset_path}")
    eff_cfg = cfg if cfg is not None else EntryLogRegConfig()
    df_all = pl.read_parquet(dataset_path)

    results: dict[str, Any] = {}
    for ot in ("CE", "PE"):
        paths, metrics = _train_one_option_type(
            df_all=df_all,
            option_type=ot,
            dataset_path=dataset_path,
            models_root=models_root,
            cfg=eff_cfg,
            reproduce_command=reproduce_command,
        )
        results[ot] = {"bundle_dir": str(paths.bundle_dir), "metrics": metrics}
    return results


def main(argv: list[str] | None = None) -> int:
    data_root = Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    parser = argparse.ArgumentParser(
        description="Stage 3: Train/test separate CE & PE multinomial L2 LogisticRegression."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=data_root / "silver" / "datasets" / "intraday_v2" / "dataset.parquet",
    )
    parser.add_argument("--models-root", type=Path, default=data_root / "gold" / "models")
    parser.add_argument("--l2-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = EntryLogRegConfig(l2_alpha=args.l2_alpha, seed=args.seed)
    repro = (
        f".venv\\Scripts\\python.exe scripts\\train_entry_logreg.py "
        f"--l2-alpha {cfg.l2_alpha} --seed {cfg.seed}"
    )
    results = run_stage3_entry_logreg(
        dataset_path=args.dataset,
        models_root=args.models_root,
        cfg=cfg,
        reproduce_command=repro,
    )
    for ot, payload in results.items():
        m = payload["metrics"]
        ft = m["final_test"]
        print(f"\n=== ENTRY LOGREG ({ot}) | {m['status_label']} ===")
        print(f"Bundle: {payload['bundle_dir']}")
        if m["notes"]:
            for note in m["notes"]:
                print(f"  NOTE: {note}")
        print(
            f"  rows={ft['n_rows']} | T={ft['temperature']} | "
            f"logloss(raw/cal/prior)="
            f"{ft['logreg_raw']['log_loss']}/"
            f"{ft['logreg_calibrated']['log_loss']}/"
            f"{ft['class_frequency_baseline']['log_loss']} | "
            f"brier(cal/prior)="
            f"{ft['logreg_calibrated']['brier']}/"
            f"{ft['class_frequency_baseline']['brier']} | "
            f"ece={ft['logreg_calibrated']['ece']}"
        )
        cm = ft["logreg_calibrated"]["confusion_matrix"]
        print(f"  confusion_matrix (rows=true STOP/TO/TGT): {cm}")
        ev = ft["logreg_calibrated"]["net_ev"]
        print(
            f"  Net EV Rs0 : total={ev['brokerage_0_base']['total_net_pnl_inr']} "
            f"(entries={ev['brokerage_0_base']['entries']}, "
            f"rand_exp={ev['brokerage_0_base']['random_baseline_expected_total_inr']})"
        )
        print(
            f"  Net EV Rs20: total={ev['brokerage_20_stress']['total_net_pnl_inr']} "
            f"(entries={ev['brokerage_20_stress']['entries']}, "
            f"rand_exp={ev['brokerage_20_stress']['random_baseline_expected_total_inr']})"
        )
    return 0
