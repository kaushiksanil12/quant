"""Read-only live paper inference & append-only prediction scoring (zero order APIs).

Rules enforced:
  - Loads CE and PE ``entry_logreg`` artifact bundles (``model.json`` + ``manifest.json``).
  - Fails closed to ``status="no_model"`` when an artifact is missing, invalid, or
    marked ``trading_eligible=False`` (e.g. ``PIPELINE_TEST_NOT_FOR_TRADING``).
    In ``no_model`` mode, logs ZERO probabilities or entry decisions.
  - Uses deterministic ``prediction_id`` so restarts never double-log the same bar.
  - Appends every prediction to JSONL (never overwrites).
  - Scores EVERY prediction (including skipped ones where ``enter=False``).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


@dataclass(frozen=True, slots=True)
class LoadedEntryArtifact:
    """Validated JSON artifact for one option side (CE or PE)."""

    model_id: str
    model_version: str
    feature_version: str
    option_type: str
    feature_names: tuple[str, ...]
    imputer_medians: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    temperature: float
    class_mean_pnl_base: np.ndarray
    class_mean_pnl_stress: np.ndarray
    trading_eligible: bool
    status_label: str


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_l = np.exp(shifted)
    return np.asarray(exp_l / np.sum(exp_l), dtype=np.float64)


def make_prediction_id(
    *,
    trade_date: str,
    bar_close_ist: str,
    option_type: str,
    trading_symbol: str,
    model_id: str,
) -> str:
    """Deterministic ID preventing duplicate predictions across process restarts."""
    raw = f"{trade_date}|{bar_close_ist}|{option_type}|{trading_symbol}|{model_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def load_entry_artifact_bundle(
    bundle_dir: Path | None,
    *,
    expected_option_type: str,
    require_trading_eligible: bool = True,
) -> tuple[LoadedEntryArtifact | None, str]:
    """Load & validate a CE/PE ``entry_logreg`` bundle; fail closed to ``(None, reason)``."""
    if bundle_dir is None:
        return None, "no_model"
    model_path = bundle_dir / "model.json"
    manifest_path = bundle_dir / "manifest.json"
    if not model_path.exists() or not manifest_path.exists():
        return None, "no_model"
    try:
        model_data = json.loads(model_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, "artifact_unreadable"

    opt_type = str(model_data.get("option_type") or "").upper()
    if opt_type != expected_option_type.upper():
        return None, f"option_type_mismatch:{opt_type}"

    eligible = bool(manifest.get("trading_eligible", False))
    status_label = str(manifest.get("status_label") or "UNKNOWN")
    if require_trading_eligible and not eligible:
        return None, "not_for_trading"

    try:
        feat_names = tuple(str(f) for f in model_data["feature_names"])
        medians = np.asarray(model_data["imputer_medians"], dtype=np.float64)
        mean = np.asarray(model_data["scaler_mean"], dtype=np.float64)
        scale = np.asarray(model_data["scaler_scale"], dtype=np.float64)
        coef = np.asarray(model_data["coef"], dtype=np.float64)
        intercept = np.asarray(model_data["intercept"], dtype=np.float64)
        temperature = float(model_data["temperature"])
        pnl_base = np.asarray(model_data["class_mean_pnl_base_inr"], dtype=np.float64)
        pnl_stress = np.asarray(model_data["class_mean_pnl_stress_inr"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None, "invalid_model_schema"

    if coef.shape != (3, len(feat_names)) or intercept.shape != (3,) or temperature <= 0.0:
        return None, "invalid_model_shapes"
    if not np.all(np.isfinite(coef)) or not np.all(np.isfinite(intercept)):
        return None, "non_finite_parameters"

    return (
        LoadedEntryArtifact(
            model_id=str(model_data["model_id"]),
            model_version=str(model_data["version"]),
            feature_version=str(model_data["feature_version"]),
            option_type=opt_type,
            feature_names=feat_names,
            imputer_medians=medians,
            scaler_mean=mean,
            scaler_scale=np.maximum(scale, 1e-12),
            coef=coef,
            intercept=intercept,
            temperature=temperature,
            class_mean_pnl_base=pnl_base,
            class_mean_pnl_stress=pnl_stress,
            trading_eligible=eligible,
            status_label=status_label,
        ),
        "ok",
    )


def _load_existing_ids(path: Path, id_key: str) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            val = obj.get(id_key)
            if isinstance(val, str) and val:
                ids.add(val)
        except json.JSONDecodeError:
            continue
    return ids


class LiveEntryInferenceLogger:
    """Append-only shadow inference & outcome scorer for CE/PE entry models."""

    def __init__(
        self,
        *,
        ce_bundle_dir: Path | None,
        pe_bundle_dir: Path | None,
        predictions_log_path: Path,
        outcomes_log_path: Path,
        require_trading_eligible: bool = True,
        mode: str = "shadow",
    ) -> None:
        self._predictions_log = predictions_log_path
        self._outcomes_log = outcomes_log_path
        self._mode = mode

        self._ce, self._ce_reason = load_entry_artifact_bundle(
            ce_bundle_dir,
            expected_option_type="CE",
            require_trading_eligible=require_trading_eligible,
        )
        self._pe, self._pe_reason = load_entry_artifact_bundle(
            pe_bundle_dir,
            expected_option_type="PE",
            require_trading_eligible=require_trading_eligible,
        )
        self._seen_pred_ids = _load_existing_ids(predictions_log_path, "prediction_id")
        self._seen_scored_ids = _load_existing_ids(outcomes_log_path, "prediction_id")

    def status(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "ce_status": self._mode if self._ce is not None else "no_model",
            "ce_reason": self._ce_reason,
            "ce_model_id": self._ce.model_id if self._ce is not None else None,
            "pe_status": self._mode if self._pe is not None else "no_model",
            "pe_reason": self._pe_reason,
            "pe_model_id": self._pe.model_id if self._pe is not None else None,
            "logged_predictions": len(self._seen_pred_ids),
            "scored_outcomes": len(self._seen_scored_ids),
        }

    def predict_and_log(
        self,
        *,
        trade_date: str,
        bar_close_ist: str,
        option_type: str,
        trading_symbol: str,
        strike_price: float,
        expiry_date: str,
        features: dict[str, Any],
    ) -> dict[str, Any]:
        """Run inference for one closed bar; fail closed to ``no_model`` with zero probs."""
        ot = option_type.upper()
        artifact = self._ce if ot == "CE" else self._pe
        reason = self._ce_reason if ot == "CE" else self._pe_reason
        if artifact is None:
            # Fail closed: emit NO probabilities or entry decisions!
            return {
                "status": "no_model",
                "reason": reason,
                "option_type": ot,
                "trading_symbol": trading_symbol,
                "probabilities": None,
                "enter_decision_base": None,
                "enter_decision_stress": None,
            }

        pred_id = make_prediction_id(
            trade_date=trade_date,
            bar_close_ist=bar_close_ist,
            option_type=ot,
            trading_symbol=trading_symbol,
            model_id=artifact.model_id,
        )
        if pred_id in self._seen_pred_ids:
            return {
                "status": "duplicate_skipped",
                "prediction_id": pred_id,
                "option_type": ot,
                "trading_symbol": trading_symbol,
            }

        t0 = time.perf_counter()
        raw_vals = np.array(
            [
                float(features[f])
                if isinstance(features.get(f), (int, float))
                and np.isfinite(float(features[f]))
                else np.nan
                for f in artifact.feature_names
            ],
            dtype=np.float64,
        )
        imputed = np.where(np.isfinite(raw_vals), raw_vals, artifact.imputer_medians)
        scaled = (imputed - artifact.scaler_mean) / artifact.scaler_scale
        logits = artifact.coef @ scaled + artifact.intercept
        probs = _softmax_1d(logits / artifact.temperature)
        exp_base = float(np.dot(probs, artifact.class_mean_pnl_base))
        exp_stress = float(np.dot(probs, artifact.class_mean_pnl_stress))
        enter_base = exp_base > 0.0
        enter_stress = exp_stress > 0.0
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        record: dict[str, Any] = {
            "prediction_id": pred_id,
            "logged_at_ist": datetime.now(IST).isoformat(),
            "mode": self._mode,
            "status": self._mode,
            "model_id": artifact.model_id,
            "model_version": artifact.model_version,
            "feature_version": artifact.feature_version,
            "trade_date": trade_date,
            "bar_close_ist": bar_close_ist,
            "option_type": ot,
            "trading_symbol": trading_symbol,
            "strike_price": float(strike_price),
            "expiry_date": expiry_date,
            "inputs": {
                f: (
                    None
                    if features.get(f) is None
                    or (isinstance(features.get(f), float) and not np.isfinite(features[f]))
                    else features.get(f)
                )
                for f in artifact.feature_names
            },
            "probabilities": {
                "STOP": round(float(probs[0]), 6),
                "TIMEOUT": round(float(probs[1]), 6),
                "TARGET": round(float(probs[2]), 6),
            },
            "expected_pnl_base_inr": round(exp_base, 2),
            "expected_pnl_stress_inr": round(exp_stress, 2),
            "enter_decision_base": enter_base,
            "enter_decision_stress": enter_stress,
            "skip_reason_base": None if enter_base else "negative_expected_ev",
            "latency_ms": latency_ms,
        }
        self._predictions_log.parent.mkdir(parents=True, exist_ok=True)
        with self._predictions_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        self._seen_pred_ids.add(pred_id)
        return record

    def score_prediction_outcome(
        self,
        *,
        prediction_id: str,
        option_type: str,
        trading_symbol: str,
        was_entered: bool,
        actual_exit_reason: str,
        actual_net_pnl_base_inr: float,
        actual_net_pnl_stress_inr: float,
        scored_at_ist: str | None = None,
    ) -> dict[str, Any]:
        """Append outcome score for ANY prediction — INCLUDING skipped (``was_entered=False``)."""
        if prediction_id in self._seen_scored_ids:
            return {"status": "duplicate_skipped", "prediction_id": prediction_id}

        record = {
            "prediction_id": prediction_id,
            "scored_at_ist": scored_at_ist or datetime.now(IST).isoformat(),
            "option_type": option_type.upper(),
            "trading_symbol": trading_symbol,
            "was_entered": bool(was_entered),
            "decision_bucket": "ENTERED" if was_entered else "SKIPPED",
            "actual_exit_reason": actual_exit_reason,
            "actual_net_pnl_base_inr": round(float(actual_net_pnl_base_inr), 2),
            "actual_net_pnl_stress_inr": round(float(actual_net_pnl_stress_inr), 2),
        }
        self._outcomes_log.parent.mkdir(parents=True, exist_ok=True)
        with self._outcomes_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        self._seen_scored_ids.add(prediction_id)
        return record
