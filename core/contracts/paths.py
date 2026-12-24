"""Canonical repository configuration paths and external ``QUAT_DATA_ROOT`` resolver.

Keeping mutable market data, Parquet lakes, secrets, session tokens, operational state,
and immutable run outputs outside the Git/OneDrive repository eliminates sync locks and
prevents accidental credential exposure.

Defaults:
- ``QUAT_DATA_ROOT`` env var when set (recommended locally: ``C:\\quat_data``).
- ``<repo>/var`` when unset (safe fallback for fresh CI clones and tests).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ENV_QUAT_DATA_ROOT = "QUAT_DATA_ROOT"
_DATA_ROOT_TOKEN = "${QUAT_DATA_ROOT}"

REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR: Path = REPO_ROOT / "configs"
CONFIGS_REFERENCE_DIR: Path = CONFIGS_DIR / "reference"
CONFIGS_DOMAIN_DIR: Path = CONFIGS_DIR / "domain"
CONFIGS_STRATEGIES_DIR: Path = CONFIGS_DIR / "strategies"
CONFIGS_MODELS_DIR: Path = CONFIGS_DIR / "models"
CONFIGS_ADAPTERS_DIR: Path = CONFIGS_DIR / "adapters"
CONFIGS_DASHBOARD_DIR: Path = CONFIGS_DIR / "dashboard"


def resolve_data_root(environ: Mapping[str, str] | None = None) -> Path:
    """Resolve external runtime root from ``QUAT_DATA_ROOT`` (defaults to ``<repo>/var``)."""
    source = os.environ if environ is None else environ
    raw = source.get(ENV_QUAT_DATA_ROOT, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (REPO_ROOT / "var").resolve()


def expand_data_root_template(
    raw: str | Path,
    *,
    data_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Expand ``${QUAT_DATA_ROOT}`` placeholder inside YAML paths."""
    root = resolve_data_root(environ) if data_root is None else data_root.resolve()
    text = str(raw)
    if _DATA_ROOT_TOKEN in text:
        text = text.replace(_DATA_ROOT_TOKEN, root.as_posix())
    path = Path(text)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


# ---------------------------------------------------------------------------
# Secrets (ACL-restricted, never synced to OneDrive or committed to Git)
# ---------------------------------------------------------------------------
def secrets_dir(data_root: Path | None = None) -> Path:
    return (data_root or resolve_data_root()) / "secrets"


def kotak_env_path(data_root: Path | None = None) -> Path:
    return secrets_dir(data_root) / "kotak_neo.env"


def kotak_session_path(data_root: Path | None = None) -> Path:
    return secrets_dir(data_root) / "kotak_session.json"


# ---------------------------------------------------------------------------
# Mutable operational state
# ---------------------------------------------------------------------------
def state_dir(data_root: Path | None = None) -> Path:
    return (data_root or resolve_data_root()) / "state"


def kotak_paper_state_dir(data_root: Path | None = None) -> Path:
    return state_dir(data_root) / "kotak_paper"


# ---------------------------------------------------------------------------
# Bronze layer: immutable raw vendor downloads & live captures
# ---------------------------------------------------------------------------
def bronze_dir(data_root: Path | None = None) -> Path:
    return (data_root or resolve_data_root()) / "bronze"


def nse_fo_bronze_dir(data_root: Path | None = None) -> Path:
    return bronze_dir(data_root) / "nse_fo_bhavcopy"


def nse_indices_bronze_dir(data_root: Path | None = None) -> Path:
    return bronze_dir(data_root) / "nse_indices_spot"


def nse_indices_daily_bronze_dir(data_root: Path | None = None) -> Path:
    return nse_indices_bronze_dir(data_root) / "daily"


def nifty_spot_csv_path(data_root: Path | None = None) -> Path:
    return nse_indices_bronze_dir(data_root) / "nifty_spot.csv"


def india_vix_csv_path(data_root: Path | None = None) -> Path:
    return nse_indices_bronze_dir(data_root) / "india_vix.csv"


def kotak_scrip_master_dir(data_root: Path | None = None) -> Path:
    return bronze_dir(data_root) / "kotak_scrip_master"


def kotak_ticks_dir(data_root: Path | None = None) -> Path:
    return bronze_dir(data_root) / "kotak_ticks"


# ---------------------------------------------------------------------------
# Silver layer: cleansed typed Parquet & data-quality audits
# ---------------------------------------------------------------------------
def silver_dir(data_root: Path | None = None) -> Path:
    return (data_root or resolve_data_root()) / "silver"


def nse_fo_silver_dir(data_root: Path | None = None) -> Path:
    return silver_dir(data_root) / "nse_fo_chain"


def daily_features_silver_dir(data_root: Path | None = None) -> Path:
    return silver_dir(data_root) / "daily_features"


def spread_samples_silver_dir(data_root: Path | None = None) -> Path:
    return silver_dir(data_root) / "spread_samples"


def quality_silver_dir(data_root: Path | None = None) -> Path:
    return silver_dir(data_root) / "quality"


# ---------------------------------------------------------------------------
# Gold layer: immutable hash-addressed model/run outputs & dashboard exports
# ---------------------------------------------------------------------------
def gold_dir(data_root: Path | None = None) -> Path:
    return (data_root or resolve_data_root()) / "gold"


def gold_models_dir(data_root: Path | None = None) -> Path:
    return gold_dir(data_root) / "models"


def gold_spreads_dir(data_root: Path | None = None) -> Path:
    return gold_dir(data_root) / "spreads"


def gold_runs_dir(data_root: Path | None = None) -> Path:
    return gold_dir(data_root) / "runs"


def gold_paper_live_dir(data_root: Path | None = None) -> Path:
    return gold_runs_dir(data_root) / "paper_live"


# ---------------------------------------------------------------------------
# Reproducible hash-addressed run directories
# ---------------------------------------------------------------------------
def compute_config_hash(payload: Mapping[str, Any] | str | bytes, *, length: int = 8) -> str:
    """Compute deterministic SHA-256 prefix over canonical JSON/text/bytes config payload."""
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode(
            "utf-8"
        )
    return hashlib.sha256(raw).hexdigest()[:length]


def build_hashed_run_dir(
    label: str,
    config_payload: Mapping[str, Any] | str | bytes,
    *,
    parent: Path | None = None,
    data_root: Path | None = None,
) -> tuple[Path, str]:
    """Return ``(<parent>/<label>__<sha256[:8]>, config_hash)`` without creating directories."""
    safe_label = "".join(ch if (ch.isalnum() or ch in {"_", "-"}) else "_" for ch in label).strip(
        "_"
    )
    if not safe_label:
        raise ValueError("Run label must contain at least one alphanumeric character.")
    cfg_hash = compute_config_hash(config_payload)
    base = gold_runs_dir(data_root) if parent is None else parent
    return base / f"{safe_label}__{cfg_hash}", cfg_hash


def _safe_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    return commit or None


def write_run_manifest(
    run_dir: Path,
    *,
    run_id: str,
    label: str,
    config_hash: str,
    frozen_config_yaml: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``manifest.json`` (and optional frozen ``config.yaml``) in ``run_dir``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if frozen_config_yaml is not None:
        cfg_path = run_dir / "config.yaml"
        cfg_tmp = cfg_path.with_suffix(".yaml.tmp")
        cfg_tmp.write_text(frozen_config_yaml, encoding="utf-8")
        os.replace(cfg_tmp, cfg_path)

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "label": label,
        "config_hash": config_hash,
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "git_commit": _safe_git_commit(),
        "python_version": platform.python_version(),
    }
    if extra:
        manifest.update(dict(extra))

    manifest_path = run_dir / "manifest.json"
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return manifest_path
