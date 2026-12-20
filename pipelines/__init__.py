"""Thin orchestration pipelines wiring loosely coupled microservices together."""

from pipelines.backtest_runner import (
    BacktestPipelineOutput,
    format_backtest_summary_report,
    run_backtest_pipeline,
)
from pipelines.real_data_validation import (
    RealDataValidationReport,
    StressPeriodCheck,
    VixComparisonStats,
    compute_forward_source_mix_by_year,
    validate_real_data_frame,
)
from pipelines.synthetic_rv_pipeline import run_synthetic_rv_pipeline

__all__ = [
    "BacktestPipelineOutput",
    "RealDataValidationReport",
    "StressPeriodCheck",
    "VixComparisonStats",
    "compute_forward_source_mix_by_year",
    "format_backtest_summary_report",
    "run_backtest_pipeline",
    "run_synthetic_rv_pipeline",
    "validate_real_data_frame",
]
