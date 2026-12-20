"""Configuration paths and YAML loaders for the forecasting models microservice."""

from __future__ import annotations

import logging
from pathlib import Path

from contracts.config_base import ConfigLoadError, read_yaml_mapping
from contracts.models import ModelConfigBundle, StrategyConfig

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent
MODELS_CONFIGS_DIR = MODELS_DIR / "configs"
DEFAULT_STRATEGY_CONFIG_PATH = MODELS_CONFIGS_DIR / "strategy.yaml"
DEFAULT_MODEL_CONFIG_PATH = MODELS_CONFIGS_DIR / "model.yaml"


def load_strategy_config(path: Path = DEFAULT_STRATEGY_CONFIG_PATH) -> StrategyConfig:
    """Load and validate the strategy configuration YAML stored under ``models/configs/``."""
    raw = read_yaml_mapping(path)
    try:
        cfg = StrategyConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid strategy configuration in {path}: {exc}") from exc
    logger.info("Loaded strategy config v%s from %s", cfg.config_version, path)
    return cfg


def load_model_config(path: Path = DEFAULT_MODEL_CONFIG_PATH) -> ModelConfigBundle:
    """Load and validate the volatility model configuration YAML under ``models/configs/``."""
    raw = read_yaml_mapping(path)
    try:
        cfg = ModelConfigBundle.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid model configuration in {path}: {exc}") from exc
    logger.info("Loaded model config v%s from %s", cfg.schema_version, path)
    return cfg
