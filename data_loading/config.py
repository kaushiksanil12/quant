"""Configuration paths and YAML loader for the data-loading microservice."""

from __future__ import annotations

import logging
from pathlib import Path

from contracts.config_base import ConfigLoadError, read_yaml_mapping
from contracts.paths import CONFIGS_DOMAIN_DIR, CONFIGS_REFERENCE_DIR
from contracts.processing import BhavcopyConfig

logger = logging.getLogger(__name__)

DEFAULT_BHAVCOPY_CONFIG_PATH = CONFIGS_DOMAIN_DIR / "market_data.yaml"
DEFAULT_REFERENCE_DIR = CONFIGS_REFERENCE_DIR


def load_bhavcopy_config(path: Path = DEFAULT_BHAVCOPY_CONFIG_PATH) -> BhavcopyConfig:
    """Load and validate the NSE bhavcopy ingestion configuration YAML."""
    raw = read_yaml_mapping(path)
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
