"""YAML loaders and effective-date resolvers for strategy and cost configurations."""

from __future__ import annotations

import logging
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from configs.schemas import BhavcopyConfig, CostConfig, CostScheduleVersion, StrategyConfig

logger = logging.getLogger(__name__)

DEFAULT_CONFIGS_DIR = Path(__file__).resolve().parent
DEFAULT_STRATEGY_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "strategy.yaml"
DEFAULT_COSTS_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "costs.yaml"
DEFAULT_BHAVCOPY_CONFIG_PATH = DEFAULT_CONFIGS_DIR / "bhavcopy.yaml"


class ConfigLoadError(RuntimeError):
    """Raised when a YAML configuration file cannot be read or fails validation."""


class PlaceholderCostWarning(UserWarning):
    """Warning emitted when a cost schedule contains unverified placeholder rates."""


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file and return its top-level mapping."""
    if not path.exists():
        raise ConfigLoadError(f"Configuration file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigLoadError(f"Malformed YAML in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigLoadError(f"Expected top-level YAML mapping in {path}, got {type(payload)}.")
    return payload


def load_strategy_config(path: Path = DEFAULT_STRATEGY_CONFIG_PATH) -> StrategyConfig:
    """Load and validate the baseline strategy configuration YAML."""
    raw = _read_yaml_mapping(path)
    try:
        cfg = StrategyConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid strategy configuration in {path}: {exc}") from exc
    logger.info("Loaded strategy config v%s from %s", cfg.config_version, path)
    return cfg


def load_cost_config(
    path: Path = DEFAULT_COSTS_CONFIG_PATH,
    *,
    warn_on_placeholder: bool = True,
) -> CostConfig:
    """Load and validate the versioned cost & slippage YAML configuration."""
    raw = _read_yaml_mapping(path)
    try:
        cfg = CostConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid cost configuration in {path}: {exc}") from exc

    placeholder_versions = [v.version for v in cfg.versions if v.is_placeholder]
    if placeholder_versions and warn_on_placeholder:
        msg = (
            f"Loaded placeholder cost schedule(s) {placeholder_versions} from {path}. "
            "TODO: Verify STT, NSE exchange charges, SEBI turnover fee, stamp duty, GST, "
            "brokerage, and slippage against official circulars before production research."
        )
        logger.warning(msg)
        warnings.warn(msg, PlaceholderCostWarning, stacklevel=2)

    return cfg


def resolve_cost_schedule(cost_config: CostConfig, as_of_date: date) -> CostScheduleVersion:
    """Resolve the unique cost schedule version active on ``as_of_date``."""
    matches = [version for version in cost_config.versions if version.applies_on(as_of_date)]
    if not matches:
        raise ConfigLoadError(
            f"No cost schedule version covers trade date {as_of_date.isoformat()}."
        )
    if len(matches) > 1:
        names = [m.version for m in matches]
        raise ConfigLoadError(
            f"Multiple cost schedule versions match {as_of_date.isoformat()}: {names}"
        )
    return matches[0]


def load_bhavcopy_config(path: Path = DEFAULT_BHAVCOPY_CONFIG_PATH) -> BhavcopyConfig:
    """Load and validate the NSE bhavcopy ingestion and quality configuration YAML."""
    raw = _read_yaml_mapping(path)
    try:
        cfg = BhavcopyConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid bhavcopy configuration in {path}: {exc}") from exc
    logger.info(
        "Loaded bhavcopy config v%s (symbols=%s, cutover=%s)",
        cfg.schema_version,
        cfg.symbols,
        cfg.udiff_cutover_date.isoformat(),
    )
    return cfg
