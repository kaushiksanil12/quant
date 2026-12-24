"""Architectural tests for canonical config files and Rust PyO3 swap contracts.

Layer import boundaries are enforced by ``tests/architecture/test_layer_dependencies.py``.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from core.contracts.rust_abi import RustBackendUnavailableError, verify_array_kernel_parity
from ml.data_processing.pricing import black76_price
from ml.data_processing.service import DataProcessingService
from ml.data_processing.synthetic_loading.service import DataLoadingService
from ml.evaluation.backtest.service import BacktestService
from ml.training.service import ForecastModelService

_ROOT = Path(__file__).resolve().parent.parent.parent


def test_each_microservice_owns_local_config_files() -> None:
    """All versioned YAMLs and reference CSVs live under canonical ``configs/``."""
    assert (_ROOT / "configs" / "domain" / "market_data.yaml").exists()
    assert (_ROOT / "configs" / "domain" / "processing.yaml").exists()
    assert (_ROOT / "configs" / "domain" / "pricing.yaml").exists()
    assert (_ROOT / "configs" / "domain" / "costs.yaml").exists()
    assert (_ROOT / "configs" / "domain" / "spreads.yaml").exists()
    assert (_ROOT / "configs" / "strategies" / "monthly_baseline.yaml").exists()
    assert (_ROOT / "configs" / "strategies" / "w1_systematic_weekly.yaml").exists()
    assert (_ROOT / "configs" / "strategies" / "w2_preregistered_paper.yaml").exists()
    assert (_ROOT / "configs" / "models" / "har_rv_h21.yaml").exists()
    assert (_ROOT / "configs" / "models" / "har_rv_h5.yaml").exists()
    assert (_ROOT / "configs" / "adapters" / "kotak_neo.yaml").exists()
    assert (_ROOT / "configs" / "dashboard" / "runs.yaml").exists()
    assert (_ROOT / "configs" / "reference" / "nifty_lot_sizes.csv").exists()


def test_rust_backend_modes_and_parity_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 'python'/'auto'/'rust' backend switching & golden parity harness across services."""
    loading = DataLoadingService(backend_mode="auto")
    processing = DataProcessingService(backend_mode="auto")
    modeling = ForecastModelService(backend_mode="auto")
    backtester = BacktestService(pricing_kernel=processing, backend_mode="auto")

    assert loading.backend.descriptor.active_backend == "python"
    assert processing.backend.descriptor.active_backend == "python"
    assert modeling.backend.descriptor.active_backend == "python"
    assert backtester.backend.descriptor.active_backend == "python"

    with pytest.raises(RustBackendUnavailableError, match="nse_rust_processing"):
        DataProcessingService(backend_mode="rust")

    # Simulate a compiled PyO3 Rust module dropping into sys.modules seamlessly
    mock_rust = types.ModuleType("nse_rust_processing")
    mock_rust.black76_price = black76_price  # type: ignore[attr-defined]
    mock_rust.black76_greeks = processing.backend.greeks_fn  # type: ignore[attr-defined]
    mock_rust.implied_volatility_black76 = processing.backend.implied_vol_fn  # type: ignore[attr-defined]
    mock_rust.compute_rolling_iv_rank_pure = processing.backend.rolling_ivr_fn  # type: ignore[attr-defined]
    mock_rust.compute_rolling_iv_percentile_pure = processing.backend.rolling_ivp_fn  # type: ignore[attr-defined]
    mock_rust.compute_trailing_rv_pure = processing.backend.trailing_rv_fn  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "nse_rust_processing", mock_rust)
    rust_processing = DataProcessingService(backend_mode="rust")
    assert rust_processing.backend.descriptor.active_backend == "rust"

    report = verify_array_kernel_parity(
        kernel_name="black76_price",
        python_fn=black76_price,
        candidate_fn=rust_processing.price,
        kwargs={
            "forward": np.array([24000.0, 24150.0]),
            "strike": np.array([24000.0, 24500.0]),
            "time_to_expiry_years": np.array([30.0 / 365.0, 21.0 / 365.0]),
            "risk_free_rate": np.array([0.065, 0.065]),
            "vol": np.array([0.16, 0.19]),
            "is_call": np.array([True, False]),
        },
    )
    assert report.passed
    assert report.max_abs_diff == 0.0
