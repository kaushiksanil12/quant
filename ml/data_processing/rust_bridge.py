"""Rust (PyO3) kernel swap adapter for the data-processing microservice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.contracts.rust_abi import (
    BackendPreference,
    ServiceBackendDescriptor,
    resolve_rust_backend,
    select_kernel_callable,
)
from ml.data_processing.chain_features import (
    compute_rolling_iv_percentile_pure,
    compute_rolling_iv_rank_pure,
    compute_trailing_rv_pure,
)
from ml.data_processing.pricing import (
    black76_greeks,
    black76_price,
    implied_volatility_black76,
)

RUST_MODULE_NAME = "nse_rust_processing"
EXPECTED_KERNELS: tuple[str, ...] = (
    "black76_price",
    "black76_greeks",
    "implied_volatility_black76",
    "compute_rolling_iv_rank_pure",
    "compute_rolling_iv_percentile_pure",
    "compute_trailing_rv_pure",
)


@dataclass(frozen=True, slots=True)
class DataProcessingBackend:
    """Bound kernel dispatch table for pricing, IV, Greeks, and rolling feature transforms."""

    descriptor: ServiceBackendDescriptor
    price_fn: Any
    greeks_fn: Any
    implied_vol_fn: Any
    rolling_ivr_fn: Any
    rolling_ivp_fn: Any
    trailing_rv_fn: Any


def resolve_data_processing_backend(
    mode: BackendPreference | None = None,
) -> DataProcessingBackend:
    """Resolve Python reference vs native Rust PyO3 kernels for ``data_processing``."""
    desc, mod = resolve_rust_backend(
        "data_processing",
        rust_module_name=RUST_MODULE_NAME,
        required_kernels=EXPECTED_KERNELS,
        mode=mode,
    )
    return DataProcessingBackend(
        descriptor=desc,
        price_fn=select_kernel_callable(mod, "black76_price", black76_price),
        greeks_fn=select_kernel_callable(mod, "black76_greeks", black76_greeks),
        implied_vol_fn=select_kernel_callable(
            mod, "implied_volatility_black76", implied_volatility_black76
        ),
        rolling_ivr_fn=select_kernel_callable(
            mod, "compute_rolling_iv_rank_pure", compute_rolling_iv_rank_pure
        ),
        rolling_ivp_fn=select_kernel_callable(
            mod, "compute_rolling_iv_percentile_pure", compute_rolling_iv_percentile_pure
        ),
        trailing_rv_fn=select_kernel_callable(
            mod, "compute_trailing_rv_pure", compute_trailing_rv_pure
        ),
    )
