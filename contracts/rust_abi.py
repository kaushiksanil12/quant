"""Rust (PyO3 / maturin) service-swap registry, FFI ABI contracts, and parity checks.

Design pattern:
    Each loosely coupled service (`data_loading`, `data_processing`, `models`,
    `backtest`) owns stateless numeric/parsing hot-path entrypoints wired through
    this module. By default (``mode="python"`` or ``"auto"`` when no native wheel is
    installed), the deterministic Python/NumPy golden reference implementation runs.
    Once verified, compiling a matching PyO3 crate (e.g. ``nse_rust_processing`` or
    ``nse_quant_rust``) lets a single config flag or env var swap that service's hot
    path to native Rust without modifying downstream callers or tests.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

BackendPreference = Literal["python", "rust", "auto"]
ActiveBackend = Literal["python", "rust"]


class RustBackendUnavailableError(RuntimeError):
    """Raised when ``mode='rust'`` is explicitly requested but no PyO3 module is loadable."""


@dataclass(frozen=True, slots=True)
class ServiceBackendDescriptor:
    """Describes the active runtime implementation for a swappable microservice."""

    service_name: str
    rust_module_name: str
    active_backend: ActiveBackend
    available_kernels: tuple[str, ...]
    fallback_reason: str | None = None


@dataclass(frozen=True, slots=True)
class KernelParityReport:
    """Numerical parity verification result between Python golden and Rust PyO3 kernels."""

    kernel_name: str
    passed: bool
    max_abs_diff: float
    max_rel_diff: float
    checked_elements: int
    detail: str


def normalize_backend_mode(
    service_name: str,
    mode: BackendPreference | None = None,
) -> BackendPreference:
    """Resolve effective backend mode from explicit argument or service env override."""
    if mode is not None:
        return mode
    service_key = f"NSE_RUST_{service_name.upper()}"
    raw = os.environ.get(service_key) or os.environ.get("NSE_RUST_BACKEND") or "python"
    cleaned = raw.strip().lower()
    if cleaned == "python":
        return "python"
    if cleaned == "rust":
        return "rust"
    if cleaned == "auto":
        return "auto"
    raise ValueError(
        f"Unsupported backend mode {raw!r} for service {service_name!r}; "
        "expected 'python', 'rust', or 'auto'."
    )


def resolve_rust_backend(
    service_name: str,
    *,
    rust_module_name: str,
    required_kernels: tuple[str, ...] = (),
    mode: BackendPreference | None = None,
) -> tuple[ServiceBackendDescriptor, ModuleType | None]:
    """Resolve whether a service runs on pure Python reference code or a PyO3 Rust module."""
    eff_mode = normalize_backend_mode(service_name, mode)
    if eff_mode == "python":
        return (
            ServiceBackendDescriptor(
                service_name=service_name,
                rust_module_name=rust_module_name,
                active_backend="python",
                available_kernels=required_kernels,
                fallback_reason="Configured for Python golden reference.",
            ),
            None,
        )

    try:
        mod = importlib.import_module(rust_module_name)
    except ImportError as exc:
        if eff_mode == "rust":
            raise RustBackendUnavailableError(
                f"Native Rust module {rust_module_name!r} requested for service "
                f"{service_name!r} (mode='rust') is not installed or importable."
            ) from exc
        return (
            ServiceBackendDescriptor(
                service_name=service_name,
                rust_module_name=rust_module_name,
                active_backend="python",
                available_kernels=required_kernels,
                fallback_reason=f"Auto-fallback to Python ({rust_module_name} not compiled).",
            ),
            None,
        )

    missing = [name for name in required_kernels if not hasattr(mod, name)]
    if missing:
        msg = (
            f"Native Rust module {rust_module_name!r} is missing kernel(s) {missing} "
            f"for service {service_name!r}."
        )
        if eff_mode == "rust":
            raise RustBackendUnavailableError(msg)
        return (
            ServiceBackendDescriptor(
                service_name=service_name,
                rust_module_name=rust_module_name,
                active_backend="python",
                available_kernels=required_kernels,
                fallback_reason=msg,
            ),
            None,
        )

    return (
        ServiceBackendDescriptor(
            service_name=service_name,
            rust_module_name=rust_module_name,
            active_backend="rust",
            available_kernels=required_kernels,
            fallback_reason=None,
        ),
        mod,
    )


def select_kernel_callable[F: Callable[..., Any]](
    rust_module: ModuleType | None,
    kernel_name: str,
    python_fallback: F,
) -> F:
    """Return compiled Rust callable when present, else the Python reference callable."""
    if rust_module is not None and hasattr(rust_module, kernel_name):
        rust_fn = getattr(rust_module, kernel_name)
        if callable(rust_fn):
            return cast(F, rust_fn)
    return python_fallback


def verify_array_kernel_parity(
    *,
    kernel_name: str,
    python_fn: Callable[..., npt.ArrayLike | Mapping[str, npt.ArrayLike]],
    candidate_fn: Callable[..., npt.ArrayLike | Mapping[str, npt.ArrayLike]],
    kwargs: Mapping[str, Any],
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> KernelParityReport:
    """Verify numerical parity between the Python golden kernel and a native Rust candidate."""
    expected_raw = python_fn(**dict(kwargs))
    actual_raw = candidate_fn(**dict(kwargs))

    if isinstance(expected_raw, Mapping) and isinstance(actual_raw, Mapping):
        if set(expected_raw.keys()) != set(actual_raw.keys()):
            return KernelParityReport(
                kernel_name=kernel_name,
                passed=False,
                max_abs_diff=float("inf"),
                max_rel_diff=float("inf"),
                checked_elements=0,
                detail=(
                    f"Output key mismatch: expected {sorted(expected_raw.keys())}, "
                    f"got {sorted(actual_raw.keys())}"
                ),
            )
        exp_vecs = [np.asarray(expected_raw[k], dtype=np.float64).ravel() for k in expected_raw]
        act_vecs = [np.asarray(actual_raw[k], dtype=np.float64).ravel() for k in expected_raw]
        exp_arr = np.concatenate(exp_vecs) if exp_vecs else np.array([], dtype=np.float64)
        act_arr = np.concatenate(act_vecs) if act_vecs else np.array([], dtype=np.float64)
    else:
        exp_arr = np.asarray(expected_raw, dtype=np.float64).ravel()
        act_arr = np.asarray(actual_raw, dtype=np.float64).ravel()

    if exp_arr.shape != act_arr.shape:
        return KernelParityReport(
            kernel_name=kernel_name,
            passed=False,
            max_abs_diff=float("inf"),
            max_rel_diff=float("inf"),
            checked_elements=0,
            detail=f"Shape mismatch: expected {exp_arr.shape}, got {act_arr.shape}",
        )

    if exp_arr.size == 0:
        return KernelParityReport(
            kernel_name=kernel_name,
            passed=True,
            max_abs_diff=0.0,
            max_rel_diff=0.0,
            checked_elements=0,
            detail="Both kernels produced empty arrays.",
        )

    nan_eq = np.isnan(exp_arr) == np.isnan(act_arr)
    finite_mask = np.isfinite(exp_arr) & np.isfinite(act_arr)
    abs_diff = np.abs(exp_arr[finite_mask] - act_arr[finite_mask])
    max_abs = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0
    denom = np.maximum(np.abs(exp_arr[finite_mask]), 1e-15)
    max_rel = float(np.max(abs_diff / denom)) if abs_diff.size > 0 else 0.0
    passed = bool(
        np.all(nan_eq)
        and np.allclose(exp_arr, act_arr, rtol=rtol, atol=atol, equal_nan=True)
    )
    return KernelParityReport(
        kernel_name=kernel_name,
        passed=passed,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        checked_elements=int(exp_arr.size),
        detail="Parity verified within tolerances." if passed else "Tolerance breach detected.",
    )
