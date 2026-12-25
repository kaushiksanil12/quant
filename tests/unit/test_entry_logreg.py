"""Unit tests for Stage 3 CE/PE multinomial L2 LogisticRegression & safety guards."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from ml.data_processing.intraday_v2_features import BASELINE_FEATURE_NAMES
from ml.training.entry_logreg import (
    INTRADAY_V2_FEATURES,
    EntryLogRegConfig,
    FinalTestGuard,
    build_date_purged_splits,
    fit_preprocess_strict,
    fit_temperature_scaling,
    run_stage3_entry_logreg,
    softmax_rows,
    weighted_log_loss,
)


def _make_synthetic_dataset(
    n_days: int = 12,
    rows_per_day_per_side: int = 24,
    *,
    seed: int = 7,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    cur = date(2026, 6, 1)
    days_written = 0
    while days_written < n_days:
        if cur.weekday() >= 5:
            cur += timedelta(days=1)
            continue
        for ot in ("CE", "PE"):
            for i in range(rows_per_day_per_side):
                # Separable signal in opening_momentum_30m & book_pressure
                z = float(rng.normal(0.0, 1.5))
                if z < -0.6:
                    lbl, reason, pb = 0, "STOP", -350.0
                elif z > 0.6:
                    lbl, reason, pb = 2, "TARGET", 650.0
                else:
                    lbl, reason, pb = 1, "TIMEOUT", 25.0
                rows.append(
                    {
                        "trade_date": cur,
                        "decision_time_ist": f"{cur} 10:{i % 60:02d}:00",
                        "trading_symbol": f"NIFTY26JUN25000{ot}",
                        "option_type": ot,
                        "opening_momentum_30m": z * 0.01 + float(rng.normal(0, 0.002)),
                        "spot_return_15m": z * 0.005,
                        "spot_return_30m": float(rng.normal(0, 0.004)),
                        "vwap_distance_atr": float(rng.normal(0, 1.0)),
                        "order_flow_imbalance": z * 100.0,
                        "book_pressure": z * 0.25 if ot == "CE" else -z * 0.25,
                        "session_time_bucket": i % 10,
                        "trading_days_to_expiry": 3,
                        "label": lbl,
                        "exit_reason": reason,
                        "sample_weight": 1.0,
                        "net_pnl_base_inr": pb,
                        "net_pnl_stress_inr": pb - 47.20,
                    }
                )
        days_written += 1
        cur += timedelta(days=1)
    return pl.DataFrame(rows)


def test_feature_list_parity_with_stage2() -> None:
    assert INTRADAY_V2_FEATURES == BASELINE_FEATURE_NAMES


def test_final_test_guard_single_use_only() -> None:
    guard = FinalTestGuard([date(2026, 6, 10)])
    assert guard.consume() == [date(2026, 6, 10)]
    with pytest.raises(RuntimeError, match="already been consumed"):
        guard.consume()


def test_temperature_scaling_reduces_nll_on_overconfident_logits() -> None:
    rng = np.random.default_rng(11)
    y = rng.integers(0, 3, size=300)
    logits = rng.normal(0.0, 1.0, size=(300, 3))
    logits[np.arange(300), y] += 1.0
    # Artificially sharpen logits by 5x (overconfident!).
    sharp_logits = logits * 5.0
    raw_nll = weighted_log_loss(y, softmax_rows(sharp_logits))
    temp = fit_temperature_scaling(sharp_logits, y)
    cal_nll = weighted_log_loss(y, softmax_rows(sharp_logits / temp))
    assert temp > 1.5
    assert cal_nll < raw_nll


def test_purged_date_splits_have_zero_overlap() -> None:
    dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(160)]
    splits = build_date_purged_splits(dates, EntryLogRegConfig())
    assert splits.mode == "full_validation"
    assert max(splits.full_train_dates) < min(splits.cal_dates)
    assert max(splits.cal_dates) < min(splits.final_test_dates)
    assert set(splits.full_train_dates).isdisjoint(splits.cal_dates)
    assert set(splits.cal_dates).isdisjoint(splits.final_test_dates)
    for tr, va in splits.wf_folds:
        assert max(tr) < min(va)


def test_scaler_and_imputer_fit_strictly_on_train() -> None:
    x_tr = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    prep = fit_preprocess_strict(x_tr)
    assert prep.medians[0] == 3.0
    assert prep.medians[1] == 3.0
    assert np.allclose(prep.scaler.mean_, [3.0, 3.0])


def test_stage3_pipeline_test_flag_and_reproducibility(tmp_path: Path) -> None:
    ds_path = tmp_path / "dataset.parquet"
    _make_synthetic_dataset(n_days=12, rows_per_day_per_side=24).write_parquet(ds_path)

    cfg = EntryLogRegConfig(l2_alpha=1.0, seed=42, min_usable_days=125)
    out_a = tmp_path / "models_a"
    out_b = tmp_path / "models_b"
    res_a = run_stage3_entry_logreg(
        dataset_path=ds_path, models_root=out_a, cfg=cfg, reproduce_command="test"
    )
    res_b = run_stage3_entry_logreg(
        dataset_path=ds_path, models_root=out_b, cfg=cfg, reproduce_command="test"
    )

    for ot in ("CE", "PE"):
        dir_a = Path(res_a[ot]["bundle_dir"])
        dir_b = Path(res_b[ot]["bundle_dir"])
        assert dir_a.name == dir_b.name  # identical model_id
        for fname in ("model.json", "manifest.json", "config.json", "metrics.json"):
            assert (dir_a / fname).read_bytes() == (dir_b / fname).read_bytes()

        manifest = json.loads((dir_a / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((dir_a / "metrics.json").read_text(encoding="utf-8"))
        assert manifest["trading_eligible"] is False
        assert manifest["status_label"] == "PIPELINE_TEST_NOT_FOR_TRADING"
        assert metrics["mode"] == "pipeline_test"
        # Separable synthetic dataset should beat class-frequency baseline log loss.
        assert (
            metrics["final_test"]["logreg_calibrated"]["log_loss"]
            < metrics["final_test"]["class_frequency_baseline"]["log_loss"]
        )
