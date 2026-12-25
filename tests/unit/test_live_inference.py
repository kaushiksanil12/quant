"""Unit tests for backend.paper.live_inference (fail-closed, idempotency, skip scoring)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.paper.live_inference import LiveEntryInferenceLogger


def _write_fake_bundle(
    bundle_dir: Path,
    *,
    option_type: str = "CE",
    trading_eligible: bool = True,
    intercept: list[float] | None = None,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    feats = [
        "opening_momentum_30m",
        "spot_return_15m",
        "spot_return_30m",
        "vwap_distance_atr",
        "order_flow_imbalance",
        "book_pressure",
        "session_time_bucket",
        "trading_days_to_expiry",
    ]
    model = {
        "model_id": f"entry_logreg_{option_type.lower()}__1.0.0__abc123",
        "version": "1.0.0",
        "feature_version": "intraday_v2",
        "option_type": option_type,
        "feature_names": feats,
        "imputer_medians": [0.0] * 8,
        "scaler_mean": [0.0] * 8,
        "scaler_scale": [1.0] * 8,
        "coef": [[0.0] * 8, [0.0] * 8, [0.0] * 8],
        "intercept": intercept if intercept is not None else [0.0, 0.0, 2.0],
        "temperature": 1.0,
        "class_mean_pnl_base_inr": [-300.0, 10.0, 700.0],
        "class_mean_pnl_stress_inr": [-347.2, -37.2, 652.8],
    }
    manifest = {
        "model_id": model["model_id"],
        "trading_eligible": trading_eligible,
        "status_label": "SHADOW_ELIGIBLE" if trading_eligible else "PIPELINE_TEST_NOT_FOR_TRADING",
    }
    (bundle_dir / "model.json").write_text(json.dumps(model), encoding="utf-8")
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir


def test_fails_closed_when_missing_or_not_for_trading(tmp_path: Path) -> None:
    pe_ineligible = _write_fake_bundle(
        tmp_path / "pe_bad", option_type="PE", trading_eligible=False
    )
    engine = LiveEntryInferenceLogger(
        ce_bundle_dir=None,
        pe_bundle_dir=pe_ineligible,
        predictions_log_path=tmp_path / "preds.jsonl",
        outcomes_log_path=tmp_path / "outcomes.jsonl",
        require_trading_eligible=True,
    )
    st = engine.status()
    assert st["ce_status"] == "no_model"
    assert st["pe_status"] == "no_model"
    assert st["pe_reason"] == "not_for_trading"

    out_ce = engine.predict_and_log(
        trade_date="2026-12-24",
        bar_close_ist="2026-12-24T10:05:00",
        option_type="CE",
        trading_symbol="NIFTY26DEC25500CE",
        strike_price=25500.0,
        expiry_date="2026-12-29",
        features={},
    )
    assert out_ce["status"] == "no_model"
    assert out_ce["probabilities"] is None
    assert out_ce["enter_decision_base"] is None
    assert not (tmp_path / "preds.jsonl").exists()


def test_deterministic_id_restart_dedup_and_scores_skipped(tmp_path: Path) -> None:
    ce_dir = _write_fake_bundle(
        tmp_path / "ce_ok", option_type="CE", trading_eligible=True, intercept=[2.0, 0.0, 0.0]
    )
    preds_log = tmp_path / "preds.jsonl"
    outs_log = tmp_path / "outcomes.jsonl"

    e1 = LiveEntryInferenceLogger(
        ce_bundle_dir=ce_dir,
        pe_bundle_dir=None,
        predictions_log_path=preds_log,
        outcomes_log_path=outs_log,
    )
    rec = e1.predict_and_log(
        trade_date="2026-12-24",
        bar_close_ist="2026-12-24T10:05:00",
        option_type="CE",
        trading_symbol="NIFTY26DEC25500CE",
        strike_price=25500.0,
        expiry_date="2026-12-29",
        features={"session_time_bucket": 1, "trading_days_to_expiry": 2},
    )
    assert rec["mode"] == "shadow"
    assert rec["enter_decision_base"] is False  # high STOP prob => skipped!
    assert rec["skip_reason_base"] == "negative_expected_ev"

    # Simulate restart — same bar MUST be deduplicated by prediction_id!
    e2 = LiveEntryInferenceLogger(
        ce_bundle_dir=ce_dir,
        pe_bundle_dir=None,
        predictions_log_path=preds_log,
        outcomes_log_path=outs_log,
    )
    dup = e2.predict_and_log(
        trade_date="2026-12-24",
        bar_close_ist="2026-12-24T10:05:00",
        option_type="CE",
        trading_symbol="NIFTY26DEC25500CE",
        strike_price=25500.0,
        expiry_date="2026-12-29",
        features={"session_time_bucket": 1, "trading_days_to_expiry": 2},
    )
    assert dup["status"] == "duplicate_skipped"
    assert len(preds_log.read_text(encoding="utf-8").splitlines()) == 1

    # Score the SKIPPED prediction — must be logged cleanly!
    sc = e2.score_prediction_outcome(
        prediction_id=rec["prediction_id"],
        option_type="CE",
        trading_symbol="NIFTY26DEC25500CE",
        was_entered=False,
        actual_exit_reason="STOP",
        actual_net_pnl_base_inr=-320.0,
        actual_net_pnl_stress_inr=-367.2,
    )
    assert sc["decision_bucket"] == "SKIPPED"
    assert sc["was_entered"] is False
    assert len(outs_log.read_text(encoding="utf-8").splitlines()) == 1
