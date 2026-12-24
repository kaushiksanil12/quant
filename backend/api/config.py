"""Run-registry YAML loader and run metadata/cost-placeholder flag resolution."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.contracts.config_base import ConfigLoadError, read_yaml_mapping
from core.contracts.paths import (
    CONFIGS_DASHBOARD_DIR,
    REPO_ROOT,
    expand_data_root_template,
    resolve_data_root,
)

logger = logging.getLogger(__name__)

REPO_ROOT_DIR = REPO_ROOT
DEFAULT_RUNS_CONFIG_PATH = CONFIGS_DASHBOARD_DIR / "runs.yaml"


class RunEntryConfig(BaseModel):
    """Configuration mapping a dashboard run identifier to its artifact folder and files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=1)
    description: str = ""
    kind: Literal["backtest", "paper"] = "backtest"
    folder: Path
    equity_curve_file: str = "equity_curve.parquet"
    trade_log_file: str = "trade_log.parquet"
    cost_breakdown_file: str = "cost_breakdown.parquet"
    metrics_file: str = "metrics.parquet"
    rejected_orders_file: str = "rejected_orders.parquet"
    stress_scenarios_file: str = "stress_scenarios.parquet"
    cost_sensitivity_file: str = "cost_sensitivity.parquet"
    parameter_grid_file: str = "is_param_grid.parquet"
    paper_trades_file: str = "trades.parquet"
    metadata_file: str = "run_metadata.json"

    # Cross-folder optional paths (shared forecasts, features, quality report, cost YAML)
    forecasts_dir: Path | None = None
    forecasts_file: str = "oos_rv_forecasts.parquet"
    raw_predictions_file: str = "raw_oos_predictions.parquet"
    walk_forward_metrics_file: str = "walk_forward_metrics.parquet"
    features_path: Path | None = None
    quality_path: Path | None = None
    costs_yaml_path: Path | None = Path("configs/domain/costs.yaml")

    # Optional explicit metadata overrides when run_metadata.json is absent
    is_synthetic: bool | None = None
    sample_status: str = "HISTORICAL_ARCHIVE_EXPLORATORY"
    in_sample_note: str | None = None
    holdout_start: str | None = None
    holdout_end: str | None = None
    label_horizon_days: int | None = Field(default=None, ge=1)
    purge_days: int | None = Field(default=None, ge=0)
    embargo_days: int | None = Field(default=None, ge=0)
    equity_curve_matches_trade_log: bool = True
    empty_state_hint: str | None = None


class DashboardRunsConfig(BaseModel):
    """Top-level validated dashboard API run registry configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0.0", min_length=1)
    default_run_id: str | None = None
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )
    cache_max_entries: int = Field(default=128, ge=1, le=2048)
    runs: list[RunEntryConfig] = Field(min_length=1)


@dataclass(frozen=True)
class ResolvedRunPaths:
    """Absolute resolved paths for every artifact table associated with a run."""

    entry: RunEntryConfig
    base_dir: Path
    folder: Path
    equity_curve: Path
    trade_log: Path
    cost_breakdown: Path
    metrics: Path
    rejected_orders: Path
    stress_scenarios: Path
    cost_sensitivity: Path
    parameter_grid: Path
    paper_trades: Path
    metadata_json: Path
    forecasts: Path | None
    raw_predictions: Path | None
    walk_forward_metrics: Path | None
    features: Path | None
    quality: Path | None
    costs_yaml: Path | None


def _resolve_path(
    raw: Path | None,
    base_dir: Path,
    *,
    data_root: Path | None = None,
) -> Path | None:
    if raw is None:
        return None
    raw_str = str(raw)
    if "${QUAT_DATA_ROOT}" in raw_str:
        return expand_data_root_template(raw_str, data_root=data_root)
    return raw if raw.is_absolute() else (base_dir / raw).resolve()


def load_dashboard_config(
    path: Path = DEFAULT_RUNS_CONFIG_PATH,
    *,
    base_dir: Path | None = None,
) -> tuple[DashboardRunsConfig, dict[str, ResolvedRunPaths]]:
    """Load and validate ``runs.yaml`` and resolve every run's artifact paths."""
    raw = read_yaml_mapping(path)
    try:
        cfg = DashboardRunsConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid dashboard runs config in {path}: {exc}") from exc

    seen_ids: set[str] = set()
    for entry in cfg.runs:
        if entry.id in seen_ids:
            raise ConfigLoadError(f"Duplicate run id {entry.id!r} in {path}.")
        seen_ids.add(entry.id)

    root = REPO_ROOT_DIR if base_dir is None else base_dir.resolve()
    data_root = resolve_data_root()
    resolved: dict[str, ResolvedRunPaths] = {}
    for entry in cfg.runs:
        folder = _resolve_path(entry.folder, root, data_root=data_root)
        assert folder is not None
        fc_dir = _resolve_path(entry.forecasts_dir, root, data_root=data_root)
        resolved[entry.id] = ResolvedRunPaths(
            entry=entry,
            base_dir=root,
            folder=folder,
            equity_curve=folder / entry.equity_curve_file,
            trade_log=folder / entry.trade_log_file,
            cost_breakdown=folder / entry.cost_breakdown_file,
            metrics=folder / entry.metrics_file,
            rejected_orders=folder / entry.rejected_orders_file,
            stress_scenarios=folder / entry.stress_scenarios_file,
            cost_sensitivity=folder / entry.cost_sensitivity_file,
            parameter_grid=folder / entry.parameter_grid_file,
            paper_trades=folder / entry.paper_trades_file,
            metadata_json=folder / entry.metadata_file,
            forecasts=(fc_dir / entry.forecasts_file) if fc_dir is not None else None,
            raw_predictions=(fc_dir / entry.raw_predictions_file) if fc_dir is not None else None,
            walk_forward_metrics=(
                (fc_dir / entry.walk_forward_metrics_file) if fc_dir is not None else None
            ),
            features=_resolve_path(entry.features_path, root, data_root=data_root),
            quality=_resolve_path(entry.quality_path, root, data_root=data_root),
            costs_yaml=_resolve_path(entry.costs_yaml_path, root, data_root=data_root),
        )

    logger.info("Loaded dashboard config with %d configured runs from %s.", len(resolved), path)
    return cfg, resolved


def read_run_metadata_json(path: Path) -> dict[str, Any]:
    """Read optional ``run_metadata.json`` if present."""
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse run metadata %s: %s", path, exc)
        return {}
    return payload if isinstance(payload, dict) else {}


def inspect_costs_yaml_placeholders(path: Path | None) -> tuple[bool, list[str]]:
    """Inspect ``costs.yaml`` for any version marked ``is_placeholder: true``."""
    if path is None or not path.exists():
        return False, []
    try:
        raw = read_yaml_mapping(path)
    except ConfigLoadError as exc:
        logger.warning("Could not read costs YAML %s: %s", path, exc)
        return False, []
    versions = raw.get("versions")
    if not isinstance(versions, list):
        return False, []
    flagged: list[str] = []
    for item in versions:
        if isinstance(item, dict) and item.get("is_placeholder") is True:
            ver = str(item.get("version") or "unknown")
            flagged.append(ver)
    return bool(flagged), flagged
