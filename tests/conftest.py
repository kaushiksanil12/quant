"""Shared pytest fixtures for Pass 1 schema, config, and synthetic data tests."""

from __future__ import annotations

import pytest

from core.contracts.models import StrategyConfig
from ml.training.config import load_strategy_config


@pytest.fixture(scope="session")
def default_strategy_config() -> StrategyConfig:
    """Load the repository default strategy configuration."""
    return load_strategy_config()


@pytest.fixture()
def compact_strategy_config(default_strategy_config: StrategyConfig) -> StrategyConfig:
    """Fast 45-day synthetic config for unit tests."""
    compact_synthetic = default_strategy_config.synthetic.model_copy(
        update={"num_trading_days": 45, "num_strikes_each_side": 6}
    )
    return default_strategy_config.model_copy(update={"synthetic": compact_synthetic})
