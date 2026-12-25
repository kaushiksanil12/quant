"""Single-feature candidate ablation & Deflated Sharpe Ratio (DSR) harness.

Evaluates each candidate feature ONE AT A TIME added to the 8 baseline ``intraday_v2``
features strictly on purged walk-forward train/val folds. NEVER touches the held-out
final test slice. Every trial is logged to ``trial_log.jsonl`` so DSR accounts for
multiple testing (Bailey & Lopez de Prado 2014).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm

from ml.training.entry_logreg import (
    INTRADAY_V2_FEATURES,
    EntryLogRegConfig,
    build_date_purged_splits,
    fit_entry_logreg,
    predict_proba_calibrated,
    weighted_log_loss,
)

CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "iv_change_5m",
    "india_vix_level",
    "basis_pts",
    "oi_change_5m",
    "spread_bps",
)
_EULER_GAMMA = 0.5772156649015329


@dataclass(frozen=True, slots=True)
class DsrResult:
    """Deflated Sharpe Ratio calculation output."""

    observed_sharpe: float
    expected_max_null_sharpe: float
    dsr_probability: float
    n_obs: int
    n_trials: int
    skewness: float
    kurtosis: float


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int,
    trials_sharpe_std: float | None = None,
) -> DsrResult:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (per-period SR)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = int(r.size)
    k = max(1, int(n_trials))
    if n < 5 or float(np.std(r, ddof=1)) <= 1e-12:
        return DsrResult(
            observed_sharpe=0.0,
            expected_max_null_sharpe=0.0,
            dsr_probability=0.0,
            n_obs=n,
            n_trials=k,
            skewness=0.0,
            kurtosis=3.0,
        )

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))  # non-excess kurtosis (normal = 3.0)

    # Approximate variance of null Sharpe estimates when cross-trial std is unavailable.
    sr_std = (
        float(trials_sharpe_std)
        if trials_sharpe_std is not None and trials_sharpe_std > 0.0
        else math.sqrt(1.0 / max(1, n - 1))
    )
    if k == 1:
        sr_star = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / k))
        z2 = float(norm.ppf(1.0 - 1.0 / (k * math.e)))
        sr_star = sr_std * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(denom_sq, 1e-8))
    z_stat = ((sr - sr_star) * math.sqrt(max(1, n - 1))) / denom
    dsr_prob = float(norm.cdf(z_stat))
    return DsrResult(
        observed_sharpe=round(sr, 6),
        expected_max_null_sharpe=round(sr_star, 6),
        dsr_probability=round(dsr_prob, 6),
        n_obs=n,
        n_trials=k,
        skewness=round(skew, 4),
        kurtosis=round(kurt, 4),
    )


def count_trials_in_ledger(trial_log_path: Path) -> int:
    """Count total recorded model/ablation trials in an append-only ``trial_log.jsonl``."""
    if not trial_log_path.exists():
        return 0
    return sum(
        1
        for line in trial_log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _extract_feature_matrix(df: pl.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    return np.column_stack(
        [df[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in feature_names]
    )


def run_candidate_ablation(
    *,
    dataset: pl.DataFrame,
    option_type: str,
    cfg: EntryLogRegConfig | None = None,
    candidates: tuple[str, ...] = CANDIDATE_FEATURE_NAMES,
    trial_log_path: Path | None = None,
    min_fold_win_frac: float = 0.75,
) -> dict[str, Any]:
    """Compare baseline (8 features) vs baseline + 1 candidate strictly on train/val folds.

    NEVER reads or evaluates the held-out final test slice.
    """
    eff_cfg = cfg if cfg is not None else EntryLogRegConfig()
    sub = dataset.filter(pl.col("option_type") == option_type).sort(
        ["trade_date", "decision_time_ist", "trading_symbol"]
    )
    unique_dates = sorted(d for d in sub["trade_date"].unique().to_list() if isinstance(d, date))
    splits = build_date_purged_splits(unique_dates, eff_cfg)

    # Strictly use walk-forward folds inside full_train_dates — NEVER splits.final_test_dates!
    if not splits.wf_folds:
        return {
            "option_type": option_type,
            "status": "insufficient_days_for_ablation",
            "n_usable_days": len(unique_dates),
            "n_wf_folds": 0,
            "candidates": {},
        }

    def _eval_feature_set(feats: tuple[str, ...]) -> tuple[list[dict[str, Any]], np.ndarray]:
        fold_rows: list[dict[str, Any]] = []
        all_trade_returns: list[float] = []
        for f_idx, (tr_dates, val_dates) in enumerate(splits.wf_folds):
            tr_df = sub.filter(pl.col("trade_date").is_in(tr_dates))
            val_df = sub.filter(pl.col("trade_date").is_in(val_dates))
            if tr_df.is_empty() or val_df.is_empty() or tr_df["label"].n_unique() < 2:
                continue
            x_tr = _extract_feature_matrix(tr_df, feats)
            y_tr = tr_df["label"].to_numpy().astype(np.int64)
            w_tr = tr_df["sample_weight"].to_numpy().astype(np.float64)
            pb_tr = tr_df["net_pnl_base_inr"].to_numpy().astype(np.float64)
            ps_tr = tr_df["net_pnl_stress_inr"].to_numpy().astype(np.float64)

            x_val = _extract_feature_matrix(val_df, feats)
            y_val = val_df["label"].to_numpy().astype(np.int64)
            w_val = val_df["sample_weight"].to_numpy().astype(np.float64)
            pb_val = val_df["net_pnl_base_inr"].to_numpy().astype(np.float64)

            model = fit_entry_logreg(
                option_type=option_type,
                x_train_raw=x_tr,
                y_train=y_tr,
                w_train=w_tr,
                pnl_base_train=pb_tr,
                pnl_stress_train=ps_tr,
                cfg=eff_cfg,
            )
            probs = predict_proba_calibrated(model, x_val, temperature=1.0)
            ll = weighted_log_loss(y_val, probs, w_val)
            exp_pnl = probs @ model.class_mean_pnl_base
            enter = exp_pnl > 0.0
            realized = np.where(enter, pb_val, 0.0)
            all_trade_returns.extend(float(v) for v in realized)
            net_ev_per_row = float(np.mean(realized))
            fold_rows.append(
                {
                    "fold_id": f_idx,
                    "log_loss": round(ll, 6),
                    "net_ev_base_per_row_inr": round(net_ev_per_row, 4),
                    "entries": int(np.sum(enter)),
                }
            )
        return fold_rows, np.array(all_trade_returns, dtype=np.float64)

    base_folds, base_rets = _eval_feature_set(INTRADAY_V2_FEATURES)
    base_map = {r["fold_id"]: r for r in base_folds}
    prior_trials = count_trials_in_ledger(trial_log_path) if trial_log_path is not None else 0
    total_trials = prior_trials + 1 + len(candidates)

    cand_results: dict[str, Any] = {}
    for cand in candidates:
        if cand not in sub.columns:
            cand_results[cand] = {"status": "missing_column", "keep": False}
            continue
        c_folds, c_rets = _eval_feature_set((*INTRADAY_V2_FEATURES, cand))
        wins_ll = 0
        wins_ev = 0
        wins_both = 0
        n_cmp = 0
        deltas_ll: list[float] = []
        deltas_ev: list[float] = []
        for row in c_folds:
            b = base_map.get(row["fold_id"])
            if b is None:
                continue
            n_cmp += 1
            d_ll = float(row["log_loss"]) - float(b["log_loss"])
            d_ev = float(row["net_ev_base_per_row_inr"]) - float(b["net_ev_base_per_row_inr"])
            deltas_ll.append(d_ll)
            deltas_ev.append(d_ev)
            if d_ll < 0.0:
                wins_ll += 1
            if d_ev > 0.0:
                wins_ev += 1
            if d_ll < 0.0 and d_ev > 0.0:
                wins_both += 1

        dsr = compute_deflated_sharpe_ratio(c_rets, n_trials=total_trials)
        keep = n_cmp > 0 and (wins_both / n_cmp) >= min_fold_win_frac
        cand_results[cand] = {
            "status": "evaluated",
            "folds_compared": n_cmp,
            "wins_log_loss": wins_ll,
            "wins_net_ev": wins_ev,
            "wins_both": wins_both,
            "mean_delta_log_loss": round(float(np.mean(deltas_ll)), 6) if deltas_ll else 0.0,
            "mean_delta_net_ev_inr": round(float(np.mean(deltas_ev)), 4) if deltas_ev else 0.0,
            "dsr": {
                "observed_sharpe": dsr.observed_sharpe,
                "expected_max_null_sharpe": dsr.expected_max_null_sharpe,
                "dsr_probability": dsr.dsr_probability,
                "n_trials": dsr.n_trials,
            },
            "keep": keep,
        }

        if trial_log_path is not None:
            trial_log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "trial_type": "candidate_ablation",
                "option_type": option_type,
                "candidate_feature": cand,
                "folds_compared": n_cmp,
                "wins_both": wins_both,
                "mean_delta_log_loss": cand_results[cand]["mean_delta_log_loss"],
                "mean_delta_net_ev_inr": cand_results[cand]["mean_delta_net_ev_inr"],
                "dsr_probability": dsr.dsr_probability,
                "keep": keep,
            }
            with trial_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

    base_dsr = compute_deflated_sharpe_ratio(base_rets, n_trials=total_trials)
    return {
        "option_type": option_type,
        "status": "ok",
        "mode": splits.mode,
        "final_test_touched": False,
        "n_wf_folds": len(base_folds),
        "n_trials_for_dsr": total_trials,
        "baseline_folds": base_folds,
        "baseline_dsr": {
            "observed_sharpe": base_dsr.observed_sharpe,
            "expected_max_null_sharpe": base_dsr.expected_max_null_sharpe,
            "dsr_probability": base_dsr.dsr_probability,
        },
        "candidates": cand_results,
    }
