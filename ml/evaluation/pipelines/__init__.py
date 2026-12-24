"""Thin orchestration pipelines wiring loosely coupled microservices together."""

from ml.evaluation.pipelines.backtest_runner import (
    BacktestPipelineOutput,
    format_backtest_summary_report,
    run_backtest_pipeline,
)
from ml.evaluation.pipelines.synthetic_rv_pipeline import run_synthetic_rv_pipeline

__all__ = [
    "BacktestPipelineOutput",
    "format_backtest_summary_report",
    "run_backtest_pipeline",
    "run_synthetic_rv_pipeline",
]
