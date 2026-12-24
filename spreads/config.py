"""Unified configuration loader for L1 spread sampling and calibration."""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from core.contracts.config_base import ConfigLoadError, read_yaml_mapping
from core.contracts.paths import (
    CONFIGS_DOMAIN_DIR,
    expand_data_root_template,
    gold_spreads_dir,
    spread_samples_silver_dir,
)

logger = logging.getLogger(__name__)

DEFAULT_SPREADS_CONFIG_PATH = CONFIGS_DOMAIN_DIR / "spreads.yaml"


class SpreadBucketsConfig(BaseModel):
    """Moneyness and staleness buckets shared by tick sampler and file-drop calibrator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    atm_option_band_points: float = Field(default=75.0, gt=0.0)
    near_option_band_points: float = Field(default=250.0, gt=0.0)
    atm_moneyness_band_pct: float = Field(default=2.0, gt=0.0)
    max_quote_age_sec: float = Field(default=15.0, gt=0.0)


class SpreadCalibrationThresholdsConfig(BaseModel):
    """Minimum sample sufficiency thresholds before updating ``costs.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_trading_days: int = Field(default=15, ge=1)
    min_samples_per_bucket: int = Field(default=30, ge=1)
    min_total_valid_quotes: int = Field(default=100, ge=1)
    recommended_percentile: str = Field(default="p75_spread_bps", min_length=1)


class SpreadInstrumentsConfig(BaseModel):
    """Instrument universe spec for scheduled L1 spread capture."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    futures: dict[str, list[str]] = Field(default_factory=dict)
    options: dict[str, object] = Field(default_factory=dict)


class SpreadsConfig(BaseModel):
    """Validated top-level configuration for the unified ``spreads/`` service."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default="1.0.0", min_length=1)
    capture_schedule_ist: list[str] = Field(default_factory=list)
    instruments: SpreadInstrumentsConfig = Field(default_factory=SpreadInstrumentsConfig)
    buckets: SpreadBucketsConfig = Field(default_factory=SpreadBucketsConfig)
    calibration_thresholds: SpreadCalibrationThresholdsConfig = Field(
        default_factory=SpreadCalibrationThresholdsConfig
    )
    silver_samples_dir: str = "${QUAT_DATA_ROOT}/silver/spread_samples"
    gold_spreads_dir: str = "${QUAT_DATA_ROOT}/gold/spreads"

    def resolved_silver_samples_dir(self) -> Path:
        """Resolve silver spread-samples directory against ``QUAT_DATA_ROOT``."""
        raw = self.silver_samples_dir
        return (
            expand_data_root_template(raw)
            if "${QUAT_DATA_ROOT}" in raw
            else (spread_samples_silver_dir() if not raw else Path(raw))
        )

    def resolved_gold_spreads_dir(self) -> Path:
        """Resolve gold spread-summary directory against ``QUAT_DATA_ROOT``."""
        raw = self.gold_spreads_dir
        return (
            expand_data_root_template(raw)
            if "${QUAT_DATA_ROOT}" in raw
            else (gold_spreads_dir() if not raw else Path(raw))
        )


def load_spreads_config(path: Path = DEFAULT_SPREADS_CONFIG_PATH) -> SpreadsConfig:
    """Load and validate ``configs/domain/spreads.yaml``."""
    raw = read_yaml_mapping(path)
    try:
        cfg = SpreadsConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid spreads config in {path}: {exc}") from exc
    logger.info("Loaded spreads config v%s from %s", cfg.schema_version, path)
    return cfg
