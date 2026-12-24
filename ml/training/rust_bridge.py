"""Rust (PyO3) kernel swap adapter for the volatility-modeling microservice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.contracts.rust_abi import (
    BackendPreference,
    ServiceBackendDescriptor,
    resolve_rust_backend,
    select_kernel_callable,
)
from ml.training.baselines import compute_causal_ewma_vol_series
from ml.training.har_rv import build_har_features_pure
from ml.training.realized_vol import daily_garman_klass_rv, daily_parkinson_rv

RUST_MODULE_NAME = "nse_rust_models"
EXPECTED_KERNELS: tuple[str, ...] = (
    "daily_garman_klass_rv",
    "daily_parkinson_rv",
    "build_har_features_pure",
    "compute_causal_ewma_vol_series",
)


@dataclass(frozen=True, slots=True)
class ModelsBackend:
    """Bound kernel dispatcher for OHLC RV estimation and causal HAR/EWMA features."""

    descriptor: ServiceBackendDescriptor
    garman_klass_rv_fn: Any
    parkinson_rv_fn: Any
    har_features_fn: Any
    ewma_vol_series_fn: Any


def resolve_models_backend(
    mode: BackendPreference | None = None,
) -> ModelsBackend:
    """Resolve Python reference vs native Rust PyO3 kernels for ``models``."""
    desc, mod = resolve_rust_backend(
        "models",
        rust_module_name=RUST_MODULE_NAME,
        required_kernels=EXPECTED_KERNELS,
        mode=mode,
    )
    return ModelsBackend(
        descriptor=desc,
        garman_klass_rv_fn=select_kernel_callable(
            mod, "daily_garman_klass_rv", daily_garman_klass_rv
        ),
        parkinson_rv_fn=select_kernel_callable(
            mod, "daily_parkinson_rv", daily_parkinson_rv
        ),
        har_features_fn=select_kernel_callable(
            mod, "build_har_features_pure", build_har_features_pure
        ),
        ewma_vol_series_fn=select_kernel_callable(
            mod, "compute_causal_ewma_vol_series", compute_causal_ewma_vol_series
        ),
    )
