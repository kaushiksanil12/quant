"""Rust (PyO3) kernel swap adapter for the data-loading microservice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from contracts.market_data import validate_tick_batch_arrays
from contracts.rust_abi import (
    BackendPreference,
    ServiceBackendDescriptor,
    resolve_rust_backend,
    select_kernel_callable,
)

RUST_MODULE_NAME = "nse_rust_loading"
EXPECTED_KERNELS: tuple[str, ...] = ("validate_tick_batch_arrays",)


@dataclass(frozen=True, slots=True)
class DataLoadingBackend:
    """Bound kernel dispatcher for data-loading validation and parsing hot paths."""

    descriptor: ServiceBackendDescriptor
    validate_tick_batch_fn: Any


def resolve_data_loading_backend(
    mode: BackendPreference | None = None,
) -> DataLoadingBackend:
    """Resolve Python reference vs native Rust PyO3 kernels for ``data_loading``."""
    desc, mod = resolve_rust_backend(
        "data_loading",
        rust_module_name=RUST_MODULE_NAME,
        required_kernels=EXPECTED_KERNELS,
        mode=mode,
    )
    return DataLoadingBackend(
        descriptor=desc,
        validate_tick_batch_fn=select_kernel_callable(
            mod,
            "validate_tick_batch_arrays",
            validate_tick_batch_arrays,
        ),
    )
