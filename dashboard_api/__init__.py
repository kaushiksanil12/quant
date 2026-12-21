"""Strictly read-only FastAPI + DuckDB research dashboard backend package."""

from dashboard_api.app import app, create_app
from dashboard_api.config import DEFAULT_RUNS_CONFIG_PATH, load_dashboard_config
from dashboard_api.db import ParquetSchemaMismatchError
from dashboard_api.downsampling import downsample_rows_minmax
from dashboard_api.service import DashboardDataService

__all__ = [
    "DEFAULT_RUNS_CONFIG_PATH",
    "DashboardDataService",
    "ParquetSchemaMismatchError",
    "app",
    "create_app",
    "downsample_rows_minmax",
    "load_dashboard_config",
]
