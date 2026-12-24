"""Strictly read-only FastAPI + DuckDB research dashboard backend package."""

from backend.api.app import app, create_app
from backend.api.config import DEFAULT_RUNS_CONFIG_PATH, load_dashboard_config
from backend.api.db import ParquetSchemaMismatchError
from backend.api.downsampling import downsample_rows_minmax
from backend.api.service import DashboardDataService

__all__ = [
    "DEFAULT_RUNS_CONFIG_PATH",
    "DashboardDataService",
    "ParquetSchemaMismatchError",
    "app",
    "create_app",
    "downsample_rows_minmax",
    "load_dashboard_config",
]
