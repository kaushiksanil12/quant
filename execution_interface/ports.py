"""Stateless, pure-function execution & risk-check ports designed for Rust/C++20 porting."""

from __future__ import annotations

from typing import Protocol

from execution_interface.schemas import MarginEvaluationResult, OrderIntent, RoutingDecision


def check_margin_pure(
    *,
    required_span_inr: float,
    required_exposure_inr: float,
    available_margin_inr: float,
    max_utilization_pct: float,
    margin_buffer_inr: float = 0.0,
) -> MarginEvaluationResult:
    """Pure, stateless margin sufficiency check over scalar primitives.

    This function uses zero global state and zero pandas, serving as the exact FFI
    contract for a future Rust/C++ risk kernel.
    """
    if required_span_inr < 0.0 or required_exposure_inr < 0.0:
        raise ValueError("Required SPAN and exposure margins must be non-negative.")
    if available_margin_inr < 0.0:
        raise ValueError("available_margin_inr must be non-negative.")
    if not (0.0 < max_utilization_pct <= 1.0):
        raise ValueError("max_utilization_pct must be in (0, 1].")

    total_required = required_span_inr + required_exposure_inr
    usable_margin = max(0.0, available_margin_inr - margin_buffer_inr) * max_utilization_pct

    if available_margin_inr == 0.0:
        utilization = float("inf") if total_required > 0.0 else 0.0
    else:
        utilization = total_required / available_margin_inr

    if total_required > usable_margin:
        return MarginEvaluationResult(
            approved=False,
            required_span_inr=required_span_inr,
            required_exposure_inr=required_exposure_inr,
            total_required_margin_inr=total_required,
            available_margin_inr=available_margin_inr,
            utilization_ratio=utilization if utilization != float("inf") else 999.0,
            rejection_reason=(
                f"Required margin INR {total_required:,.2f} exceeds usable margin "
                f"INR {usable_margin:,.2f}."
            ),
        )

    return MarginEvaluationResult(
        approved=True,
        required_span_inr=required_span_inr,
        required_exposure_inr=required_exposure_inr,
        total_required_margin_inr=total_required,
        available_margin_inr=available_margin_inr,
        utilization_ratio=utilization,
        rejection_reason=None,
    )


class OrderRouter(Protocol):
    """Protocol for stateless order-intent validation and routing."""

    def route_intent(
        self,
        intent: OrderIntent,
        *,
        required_span_inr: float,
        required_exposure_inr: float,
        max_utilization_pct: float,
        margin_buffer_inr: float,
    ) -> RoutingDecision:
        """Evaluate margin and return a deterministic routing decision."""
        ...


def route_order_intent_pure(
    intent: OrderIntent,
    *,
    required_span_inr: float,
    required_exposure_inr: float,
    max_utilization_pct: float,
    margin_buffer_inr: float = 0.0,
) -> RoutingDecision:
    """Pure reference order-routing function over validated ``OrderIntent`` schemas."""
    margin_eval = check_margin_pure(
        required_span_inr=required_span_inr,
        required_exposure_inr=required_exposure_inr,
        available_margin_inr=intent.available_margin_inr,
        max_utilization_pct=max_utilization_pct,
        margin_buffer_inr=margin_buffer_inr,
    )
    if not margin_eval.approved:
        return RoutingDecision(
            intent_id=intent.intent_id,
            accepted=False,
            margin_check=margin_eval,
            routed_leg_ids=(),
            status_message=margin_eval.rejection_reason or "Rejected by margin check.",
        )

    return RoutingDecision(
        intent_id=intent.intent_id,
        accepted=True,
        margin_check=margin_eval,
        routed_leg_ids=tuple(leg.leg_id for leg in intent.legs),
        status_message=f"Routed {len(intent.legs)} leg(s) for {intent.purpose.value}.",
    )
