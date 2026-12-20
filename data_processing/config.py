"""Configuration schemas and YAML loader for the data-processing microservice."""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from contracts.config_base import ConfigLoadError, read_yaml_mapping
from contracts.processing import LiquidityFilterConfig, PricingConfig

logger = logging.getLogger(__name__)

DATA_PROCESSING_DIR = Path(__file__).resolve().parent
DEFAULT_PROCESSING_CONFIG_PATH = DATA_PROCESSING_DIR / "configs" / "processing.yaml"


class LiquidityFilterSchema(BaseModel):
    """Pydantic schema mirror for ``LiquidityFilterConfig`` loaded from YAML."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_dte: int = Field(default=1, ge=0)
    min_price_inr: float = Field(default=0.50, ge=0.0)
    min_volume_contracts: int = Field(default=1, ge=0)
    min_open_interest_contracts: int = Field(default=1, ge=0)
    max_relative_spread: float = Field(default=0.35, gt=0.0, le=5.0)
    require_valid_quote: bool = True

    def to_dataclass(self) -> LiquidityFilterConfig:
        """Convert validated YAML config into lightweight dataclass kernel parameter."""
        return LiquidityFilterConfig(
            min_dte=self.min_dte,
            min_price_inr=self.min_price_inr,
            min_volume_contracts=self.min_volume_contracts,
            min_open_interest_contracts=self.min_open_interest_contracts,
            max_relative_spread=self.max_relative_spread,
            require_valid_quote=self.require_valid_quote,
        )


class ProcessingServiceConfig(BaseModel):
    """Validated top-level configuration for ``DataProcessingService``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    constant_maturity_days: float = Field(default=30.0, gt=0.0)
    min_iv_rank_history_days: int = Field(default=20, ge=1)
    max_calendar_gap_days: int = Field(default=5, ge=1)
    liquidity_filter: LiquidityFilterSchema = Field(default_factory=LiquidityFilterSchema)
    pricing: PricingConfig


def load_processing_config(
    path: Path = DEFAULT_PROCESSING_CONFIG_PATH,
) -> ProcessingServiceConfig:
    """Load and validate ``data_processing/configs/processing.yaml``."""
    raw = read_yaml_mapping(path)
    try:
        cfg = ProcessingServiceConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigLoadError(f"Invalid processing configuration in {path}: {exc}") from exc
    logger.info("Loaded processing config v%s from %s", cfg.schema_version, path)
    return cfg
