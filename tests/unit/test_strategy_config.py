"""Tests for strategy YAML configuration validation and cross-field invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from core.contracts.config_base import ConfigLoadError
from core.contracts.models import StrategyConfig
from ml.training.config import load_model_config, load_strategy_config


def test_load_default_strategy_config() -> None:
    cfg = load_strategy_config()
    assert cfg.universe.symbol == "NIFTY"
    assert cfg.universe.exchange == "NSE"
    assert cfg.capital_margin.starting_capital_inr == 2_500_000.0
    assert cfg.pricing.model == "black76"
    assert cfg.strategy.iv_rank_entry_threshold == 70.0
    assert cfg.exit_rules.profit_target_pct_of_credit == 0.50
    assert cfg.exit_rules.exit_dte == 21
    assert cfg.exit_rules.stop_loss_credit_multiple == 2.0
    assert cfg.walk_forward.embargo_days == cfg.walk_forward.label_horizon_days
    assert cfg.walk_forward.purge_days >= cfg.walk_forward.label_horizon_days

    mcfg = load_model_config()
    assert mcfg.primary_model == "har_rv"
    assert mcfg.horizon_days == 21
    assert mcfg.walk_forward.embargo_days == mcfg.walk_forward.label_horizon_days


def test_reject_entry_dte_not_greater_than_exit_dte(
    default_strategy_config: StrategyConfig,
) -> None:
    bad_strategy = default_strategy_config.strategy.model_copy(
        update={"target_entry_dte_min": 21}
    )
    with pytest.raises(ValueError, match="target_entry_dte_min"):
        StrategyConfig.model_validate(
            {
                **default_strategy_config.model_dump(mode="python"),
                "strategy": bad_strategy.model_dump(mode="python"),
            }
        )


def test_reject_walk_forward_embargo_mismatch(
    default_strategy_config: StrategyConfig,
) -> None:
    raw = default_strategy_config.model_dump(mode="python")
    raw["walk_forward"]["embargo_days"] = raw["walk_forward"]["label_horizon_days"] + 1
    with pytest.raises(ValueError, match="embargo_days"):
        StrategyConfig.model_validate(raw)


def test_reject_extra_yaml_keys(
    tmp_path: Path,
    default_strategy_config: StrategyConfig,
) -> None:
    raw = default_strategy_config.model_dump(mode="python")
    raw["unexpected_key"] = 123
    bad_yaml = tmp_path / "bad_strategy.yaml"
    bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigLoadError, match="Invalid strategy configuration"):
        load_strategy_config(bad_yaml)
