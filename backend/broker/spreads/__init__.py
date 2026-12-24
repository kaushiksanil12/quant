"""Unified L1 spread sampling, logging, and empirical calibration microservice."""

from backend.broker.spreads.calibrator import calibrate_spreads_pure
from backend.broker.spreads.config import (
    DEFAULT_SPREADS_CONFIG_PATH,
    SpreadBucketsConfig,
    SpreadCalibrationThresholdsConfig,
    SpreadsConfig,
    load_spreads_config,
)
from backend.broker.spreads.models import (
    SPREAD_SNAPSHOT_POLARS_SCHEMA,
    BrokerL1QuoteProvider,
    FileDropL1QuoteProvider,
    KiteEnvL1QuoteProvider,
    SpreadCalibrationInsufficientError,
    SpreadSnapshotLogger,
    SpreadSnapshotRecord,
    snapshots_to_polars,
)
from backend.broker.spreads.sampler import (
    SPREAD_SAMPLE_POLARS_SCHEMA,
    SPREAD_SUMMARY_POLARS_SCHEMA,
    TickFrameLoader,
    build_spread_calibration_report,
    compute_spread_samples_frame,
    persist_spread_artifacts,
    summarize_spread_samples,
)

__all__ = [
    "DEFAULT_SPREADS_CONFIG_PATH",
    "SPREAD_SAMPLE_POLARS_SCHEMA",
    "SPREAD_SNAPSHOT_POLARS_SCHEMA",
    "SPREAD_SUMMARY_POLARS_SCHEMA",
    "BrokerL1QuoteProvider",
    "FileDropL1QuoteProvider",
    "KiteEnvL1QuoteProvider",
    "SpreadBucketsConfig",
    "SpreadCalibrationInsufficientError",
    "SpreadCalibrationThresholdsConfig",
    "SpreadSnapshotLogger",
    "SpreadSnapshotRecord",
    "SpreadsConfig",
    "TickFrameLoader",
    "build_spread_calibration_report",
    "calibrate_spreads_pure",
    "compute_spread_samples_frame",
    "load_spreads_config",
    "persist_spread_artifacts",
    "snapshots_to_polars",
    "summarize_spread_samples",
]
