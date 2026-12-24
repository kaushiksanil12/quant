"""Rust (PyO3) kernel swap adapter for margin, costs, delta hedging, & metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.contracts.execution import check_margin_pure
from core.contracts.rust_abi import (
    BackendPreference,
    ServiceBackendDescriptor,
    resolve_rust_backend,
    select_kernel_callable,
)
from ml.evaluation.backtest.analytics.metrics import evaluate_backtest_metrics_pure
from ml.evaluation.backtest.portfolio.hedging import compute_delta_hedge_target_pure
from ml.evaluation.backtest.risk_costs.costs import compute_fill_cost_pure
from ml.evaluation.backtest.risk_costs.margin import evaluate_position_margin_pure

RUST_MODULE_NAME = "nse_rust_execution"
EXPECTED_KERNELS: tuple[str, ...] = (
    "check_margin_pure",
    "evaluate_position_margin_pure",
    "compute_fill_cost_pure",
    "compute_delta_hedge_target_pure",
    "evaluate_backtest_metrics_pure",
)


@dataclass(frozen=True, slots=True)
class BacktestBackend:
    """Bound kernel dispatch table for risk, slippage/cost, hedging, and metric hot paths."""

    descriptor: ServiceBackendDescriptor
    check_margin_fn: Any
    evaluate_position_margin_fn: Any
    compute_fill_cost_fn: Any
    compute_delta_hedge_target_fn: Any
    evaluate_metrics_fn: Any


def resolve_backtest_backend(
    mode: BackendPreference | None = None,
) -> BacktestBackend:
    """Resolve Python reference vs native Rust PyO3 kernels for ``backtest``."""
    desc, mod = resolve_rust_backend(
        "backtest",
        rust_module_name=RUST_MODULE_NAME,
        required_kernels=EXPECTED_KERNELS,
        mode=mode,
    )
    return BacktestBackend(
        descriptor=desc,
        check_margin_fn=select_kernel_callable(mod, "check_margin_pure", check_margin_pure),
        evaluate_position_margin_fn=select_kernel_callable(
            mod, "evaluate_position_margin_pure", evaluate_position_margin_pure
        ),
        compute_fill_cost_fn=select_kernel_callable(
            mod, "compute_fill_cost_pure", compute_fill_cost_pure
        ),
        compute_delta_hedge_target_fn=select_kernel_callable(
            mod, "compute_delta_hedge_target_pure", compute_delta_hedge_target_pure
        ),
        evaluate_metrics_fn=select_kernel_callable(
            mod, "evaluate_backtest_metrics_pure", evaluate_backtest_metrics_pure
        ),
    )
