"""Deterministic, pickle-free model artifact bundle writer and append-only trial log.

Every trained model (HAR-RV, Logistic Regression, future models) writes the same
reproducible layout:
  - ``model.json``             : fitted parameters, scalers, feature/class metadata
  - ``manifest.json``          : model_id, version, feature_version, data_date_range,
                                 input SHA-256s, code_commit, trading_eligible flag,
                                 reproduce_command
  - ``config.json``            : exact resolved configuration snapshot
  - ``metrics.json``           : aggregate, per-fold, and baseline metrics
  - ``oos_predictions.parquet``: causal out-of-sample predictions
  - ``trial_log.jsonl``        : append-only trial ledger (global + bundle copy)

Wall-clock timestamps are intentionally excluded from ``model_id`` and ``model.json``
so identical command + data produce byte-for-byte identical model and manifest hashes.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


@dataclass(frozen=True, slots=True)
class ModelBundlePaths:
    """Filesystem paths of a written reproducible model artifact bundle."""

    bundle_dir: Path
    model_path: Path
    manifest_path: Path
    config_path: Path
    metrics_path: Path
    oos_predictions_path: Path
    bundle_trial_log_path: Path
    global_trial_log_path: Path


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON deterministically with sorted keys and compact separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> tuple[str, int]:
    """Return ``(hex_sha256, size_bytes)`` for an input file without loading it all at once."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def get_git_commit_info(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return ``(commit_sha, is_dirty)`` cleanly, falling back to ``('unknown', False)``."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown", False
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        return commit, bool(status)
    except Exception:
        return commit, False


def compute_model_id(
    *,
    model_name: str,
    model_version: str,
    feature_version: str,
    config_payload: dict[str, Any],
    input_hashes: list[dict[str, Any]],
    code_commit: str,
) -> str:
    """Compute deterministic 12-hex-char ``model_id`` scoped to model/data/config/commit."""
    digest_payload = {
        "model_name": model_name,
        "model_version": model_version,
        "feature_version": feature_version,
        "config": config_payload,
        "input_hashes": sorted(
            [{"path": str(x["name"]), "sha256": str(x["sha256"])} for x in input_hashes],
            key=lambda item: item["path"],
        ),
        "code_commit": code_commit,
    }
    short_hash = hashlib.sha256(canonical_json_bytes(digest_payload)).hexdigest()[:12]
    return f"{model_name}__{model_version}__{short_hash}"


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def write_model_artifact_bundle(
    *,
    models_root: Path,
    model_name: str,
    model_version: str,
    feature_version: str,
    data_date_range: dict[str, Any],
    input_files: list[Path],
    config_payload: dict[str, Any],
    model_payload: dict[str, Any],
    metrics_payload: dict[str, Any],
    oos_predictions: pl.DataFrame,
    reproduce_command: str,
    trading_eligible: bool,
    status_label: str,
    code_commit: str | None = None,
    git_dirty: bool | None = None,
    repo_root: Path | None = None,
    append_trial_log: bool = True,
) -> ModelBundlePaths:
    """Write a complete deterministic model artifact bundle and append to ``trial_log.jsonl``."""
    if code_commit is None or git_dirty is None:
        detected_commit, detected_dirty = get_git_commit_info(repo_root)
        eff_commit = detected_commit if code_commit is None else code_commit
        eff_dirty = detected_dirty if git_dirty is None else git_dirty
    else:
        eff_commit = code_commit
        eff_dirty = git_dirty

    input_hashes: list[dict[str, Any]] = []
    for p in input_files:
        digest, size = sha256_file(p)
        input_hashes.append(
            {
                "name": p.name,
                "path": str(p),
                "size_bytes": size,
                "sha256": digest,
            }
        )

    model_id = compute_model_id(
        model_name=model_name,
        model_version=model_version,
        feature_version=feature_version,
        config_payload=config_payload,
        input_hashes=input_hashes,
        code_commit=eff_commit,
    )

    bundle_dir = models_root / model_name / model_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    full_model_payload = {
        "model_id": model_id,
        "model_name": model_name,
        "version": model_version,
        "feature_version": feature_version,
        "trading_eligible": trading_eligible,
        "status_label": status_label,
        **model_payload,
    }
    manifest_payload = {
        "model_id": model_id,
        "model_name": model_name,
        "version": model_version,
        "feature_version": feature_version,
        "trading_eligible": trading_eligible,
        "status_label": status_label,
        "data_date_range": data_date_range,
        "input_files": input_hashes,
        "code_commit": eff_commit,
        "git_dirty": eff_dirty,
        "reproduce_command": reproduce_command,
        "artifacts": {
            "model": "model.json",
            "config": "config.json",
            "metrics": "metrics.json",
            "oos_predictions": "oos_predictions.parquet",
            "trial_log": "trial_log.jsonl",
        },
    }

    model_path = bundle_dir / "model.json"
    manifest_path = bundle_dir / "manifest.json"
    config_path = bundle_dir / "config.json"
    metrics_path = bundle_dir / "metrics.json"
    oos_path = bundle_dir / "oos_predictions.parquet"
    bundle_trial_path = bundle_dir / "trial_log.jsonl"
    global_trial_path = models_root / "trial_log.jsonl"

    _write_json_atomic(model_path, full_model_payload)
    _write_json_atomic(config_path, config_payload)
    _write_json_atomic(metrics_path, metrics_payload)
    _write_json_atomic(manifest_path, manifest_payload)

    oos_tmp = oos_path.with_suffix(".parquet.tmp")
    oos_predictions.write_parquet(oos_tmp, compression="zstd")
    oos_tmp.replace(oos_path)

    trial_record = {
        "model_id": model_id,
        "model_name": model_name,
        "version": model_version,
        "feature_version": feature_version,
        "code_commit": eff_commit,
        "git_dirty": eff_dirty,
        "trading_eligible": trading_eligible,
        "status_label": status_label,
        "data_date_range": data_date_range,
        "config_sha256": hashlib.sha256(canonical_json_bytes(config_payload)).hexdigest()[:16],
        "metrics_summary": metrics_payload.get("summary", {}),
        "reproduce_command": reproduce_command,
    }
    trial_line = json.dumps(trial_record, sort_keys=True, ensure_ascii=False) + "\n"
    _write_text_atomic(bundle_trial_path, trial_line)
    if append_trial_log:
        global_trial_path.parent.mkdir(parents=True, exist_ok=True)
        with global_trial_path.open("a", encoding="utf-8") as fh:
            fh.write(trial_line)

    return ModelBundlePaths(
        bundle_dir=bundle_dir,
        model_path=model_path,
        manifest_path=manifest_path,
        config_path=config_path,
        metrics_path=metrics_path,
        oos_predictions_path=oos_path,
        bundle_trial_log_path=bundle_trial_path,
        global_trial_log_path=global_trial_path,
    )


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
