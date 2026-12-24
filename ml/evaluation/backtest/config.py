"""Cost YAML loader and effective-date resolver for the backtest microservice."""

from __future__ import annotations

import logging
import warnings
from datetime import date
from pathlib import Path

from core.contracts.config_base import ConfigLoadError, PlaceholderCostWarning, read_yaml_mapping
from core.contracts.execution import CostConfig, CostScheduleVersion
from core.contracts.paths import CONFIGS_DOMAIN_DIR

logger = logging.getLogger(__name__)

DEFAULT_COSTS_CONFIG_PATH = CONFIGS_DOMAIN_DIR / "costs.yaml"


def load_cost_config(
    path: Path = DEFAULT_COSTS_CONFIG_PATH,
    *,
    warn_on_placeholder: bool = True,
) -> CostConfig:
    """Load and validate the versioned cost & slippage YAML under ``configs/domain/``."""
    raw = read_yaml_mapping(path)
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
