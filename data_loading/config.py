"""Configuration paths and YAML loader for the data-loading microservice."""

from __future__ import annotations

import logging
from pathlib import Path

from contracts.config_base import ConfigLoadError, read_yaml_mapping
from contracts.processing import BhavcopyConfig

logger = logging.getLogger(__name__)

DATA_LOADING_DIR = Path(__file__).resolve().parent
DEFAULT_BHAVCOPY_CONFIG_PATH = DATA_LOADING_DIR / "configs" / "bhavcopy.yaml"
DEFAULT_REFERENCE_DIR = DATA_LOADING_DIR / "reference"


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
