"""Unit tests for ml.training.ablation_dsr (DSR math, multiple testing, no final-test leak)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.training.ablation_dsr import (
    CANDIDATE_FEATURE_NAMES,
    compute_deflated_sharpe_ratio,
    count_trials_in_ledger,
    run_candidate_ablation,
)
from ml.training.entry_logreg import EntryLogRegConfig


def test_dsr_penalizes_multiple_testing() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.08, 0.5, size=250)
    dsr_1 = compute_deflated_sharpe_ratio(rets, n_trials=1)
    dsr_50 = compute_deflated_sharpe_ratio(rets, n_trials=50)
    assert dsr_50.expected_max_null_sharpe > dsr_1.expected_max_null_sharpe
    assert dsr_50.dsr_probability < dsr_1.dsr_probability


def test_ablation_evaluates_candidates_and_logs_trials(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    rows: list[dict[str, Any]] = []
    cur = date(2026, 6, 1)
    written = 0
    while written < 18:
        if cur.weekday() >= 5:
            cur += timedelta(days=1)
            continue
        for i in range(20):
            sig = float(rng.normal(0.0, 1.5))
            # Make final test day wildly corrupted — ablation MUST never touch it!
            is_final = written >= 15
            lbl = 2 if sig > 0.5 else (0 if sig < -0.5 else 1)
            pb = 500.0 if lbl == 2 else (-300.0 if lbl == 0 else 10.0)
            rows.append(
                {
                    "trade_date": cur,
                    "decision_time_ist": f"{cur} 10:{i % 60:02d}:00",
                    "trading_symbol": "NIFTY26JUN25000CE",
                    "option_type": "CE",
                    "opening_momentum_30m": float(rng.normal(0, 0.01)),
                    "spot_return_15m": float(rng.normal(0, 0.005)),
                    "spot_return_30m": float(rng.normal(0, 0.005)),
                    "vwap_distance_atr": float(rng.normal(0, 1.0)),
                    "order_flow_imbalance": float(rng.normal(0, 100.0)),
                    "book_pressure": float(rng.normal(0, 0.2)),
                    "session_time_bucket": i % 8,
                    "trading_days_to_expiry": 3,
                    # Strong candidate signal strictly in spread_bps
                    "iv_change_5m": float(rng.normal(0, 0.01)),
                    "india_vix_level": float(rng.normal(13, 1)),
                    "basis_pts": float(rng.normal(40, 5)),
                    "oi_change_5m": float(rng.normal(0, 500)),
                    "spread_bps": 1e9 if is_final else (sig * 5.0 + float(rng.normal(0, 0.2))),
                    "label": lbl,
                    "sample_weight": 1.0,
                    "net_pnl_base_inr": pb,
                    "net_pnl_stress_inr": pb - 47.20,
                }
            )
        written += 1
        cur += timedelta(days=1)

    ledger = tmp_path / "trial_log.jsonl"
    res = run_candidate_ablation(
        dataset=pl.DataFrame(rows),
        option_type="CE",
        cfg=EntryLogRegConfig(min_usable_days=125),
        trial_log_path=ledger,
    )
    assert res["status"] == "ok"
    assert res["final_test_touched"] is False
    assert count_trials_in_ledger(ledger) == len(CANDIDATE_FEATURE_NAMES)
    assert res["candidates"]["spread_bps"]["status"] == "evaluated"
    assert res["candidates"]["spread_bps"]["mean_delta_log_loss"] < 0.0
