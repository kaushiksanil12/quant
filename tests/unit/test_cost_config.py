"""Tests for the versioned NSE transaction cost & slippage config loader."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from core.contracts.config_base import ConfigLoadError, PlaceholderCostWarning
from core.contracts.execution import CostConfig, GstComponent
from ml.evaluation.backtest.config import (
    DEFAULT_COSTS_CONFIG_PATH,
    load_cost_config,
    resolve_cost_schedule,
)


def test_load_default_cost_config_emits_placeholder_warning() -> None:
    with pytest.warns(PlaceholderCostWarning, match="TODO"):
        cfg = load_cost_config()

    assert len(cfg.versions) >= 2
    assert all(v.is_placeholder for v in cfg.versions)
    for v in cfg.versions:
        assert GstComponent.BROKERAGE in v.gst_applicable_components
        assert v.options.slippage.spread_fraction >= 0.0
        assert v.futures.slippage.reference_liquidity_contracts > 0.0


def test_effective_date_resolution_across_versions() -> None:
    cfg = load_cost_config(warn_on_placeholder=False)

    v0 = resolve_cost_schedule(cfg, date(2015, 1, 1))
    v1 = resolve_cost_schedule(cfg, date(2024, 9, 30))
    v2_boundary = resolve_cost_schedule(cfg, date(2024, 10, 1))
    v2_end = resolve_cost_schedule(cfg, date(2026, 3, 31))
    v3_budget26 = resolve_cost_schedule(cfg, date(2026, 4, 1))
    v3_later = resolve_cost_schedule(cfg, date(2026, 12, 19))

    assert v0.version == "v0-placeholder-pre-2020"
    assert v1.version == "v1-placeholder-regime-a"
    assert v2_boundary.version == "v2-placeholder-regime-b"
    assert v2_end.version == "v2-placeholder-regime-b"
    assert v3_budget26.version == "v3-placeholder-regime-c"
    assert v3_later.version == "v3-placeholder-regime-c"
    assert v1.options.stt_sell_premium_rate != v2_boundary.options.stt_sell_premium_rate
    assert v3_budget26.options.stt_sell_premium_rate == pytest.approx(0.0015)
    assert v3_budget26.options.stt_exercise_intrinsic_rate == pytest.approx(0.0015)
    assert v3_budget26.futures.stt_sell_notional_rate == pytest.approx(0.0005)


def test_resolve_date_before_earliest_schedule_raises() -> None:
    cfg = load_cost_config(warn_on_placeholder=False)
    with pytest.raises(ConfigLoadError, match="No cost schedule version covers"):
        resolve_cost_schedule(cfg, date(2014, 12, 31))


def test_reject_overlapping_effective_dates(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_COSTS_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["versions"][2]["effective_from"] = "2024-09-15"  # Overlaps v1 ending 2024-09-30
    bad_path = tmp_path / "overlap_costs.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigLoadError, match="Overlapping effective dates"):
        load_cost_config(bad_path, warn_on_placeholder=False)


def test_reject_negative_fee_rates() -> None:
    raw = yaml.safe_load(DEFAULT_COSTS_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["versions"][0]["options"]["stt_sell_premium_rate"] = -0.001
    with pytest.raises(ValueError):
        CostConfig.model_validate(raw)
