"""Configuration paths and YAML loaders for the forecasting models microservice."""

from __future__ import annotations

import logging
from pathlib import Path

from core.contracts.config_base import ConfigLoadError, read_yaml_mapping
from core.contracts.models import ModelConfigBundle, StrategyConfig
from core.contracts.paths import CONFIGS_DOMAIN_DIR, CONFIGS_MODELS_DIR, CONFIGS_STRATEGIES_DIR

logger = logging.getLogger(__name__)

DEFAULT_PRICING_CONFIG_PATH = CONFIGS_DOMAIN_DIR / "pricing.yaml"
DEFAULT_STRATEGY_CONFIG_PATH = CONFIGS_STRATEGIES_DIR / "monthly_baseline.yaml"
DEFAULT_MODEL_CONFIG_PATH = CONFIGS_MODELS_DIR / "har_rv_h21.yaml"
DEFAULT_MODEL_H5_CONFIG_PATH = CONFIGS_MODELS_DIR / "har_rv_h5.yaml"


def load_strategy_config(
    path: Path = DEFAULT_STRATEGY_CONFIG_PATH,
    *,
    pricing_path: Path = DEFAULT_PRICING_CONFIG_PATH,
) -> StrategyConfig:
    """Load and validate a strategy YAML under ``configs/strategies/``.

    If ``pricing`` is omitted from the strategy YAML, the canonical block from
    ``configs/domain/pricing.yaml`` is merged automatically (single owner).
    """
    raw = read_yaml_mapping(path)
    if "pricing" not in raw:
        pricing_raw = read_yaml_mapping(pricing_path)
        pricing_block = pricing_raw.get("pricing")
        if not isinstance(pricing_block, dict):
            raise ConfigLoadError(f"Expected 'pricing' mapping in {pricing_path}.")
        raw = {**raw, "pricing": pricing_block}
    try:
        cfg = StrategyConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid strategy configuration in {path}: {exc}") from exc
    logger.info("Loaded strategy config v%s from %s", cfg.config_version, path)
    return cfg


def load_model_config(path: Path = DEFAULT_MODEL_CONFIG_PATH) -> ModelConfigBundle:
    """Load and validate a volatility model YAML under ``configs/models/``."""
    raw = read_yaml_mapping(path)
    try:
        cfg = ModelConfigBundle.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid model configuration in {path}: {exc}") from exc
    logger.info("Loaded model config v%s from %s", cfg.schema_version, path)
    return cfg
