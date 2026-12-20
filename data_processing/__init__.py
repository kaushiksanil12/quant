"""Data-processing microservice: Black-76 math, quality audit, & option surface features."""

from contracts.processing import (
    BhavcopyQualityReport,
    Black76Greeks,
    DataQualityGateError,
    LiquidityFilterConfig,
    SpotVsBlack76Divergence,
)
from data_processing.chain_features import (
    DEFAULT_CONSTANT_MATURITY_DAYS,
    DEFAULT_MAX_CALENDAR_GAP_DAYS,
    build_daily_features_with_report,
    build_daily_market_features,
    check_trading_day_gaps_pure,
    compute_expiry_surface_metrics,
    compute_rolling_iv_percentile_pure,
    compute_rolling_iv_rank_pure,
    compute_trailing_rv_pure,
    enrich_chain_with_black76,
    filter_liquid_options,
    interpolate_constant_maturity_total_variance,
    query_daily_features_duckdb,
    write_daily_features_parquet,
)
from data_processing.config import (
    DEFAULT_PROCESSING_CONFIG_PATH,
    LiquidityFilterSchema,
    ProcessingServiceConfig,
    load_processing_config,
)
from data_processing.pricing import (
    black76_greeks,
    black76_price,
    compare_black76_vs_spot_bs,
    implied_volatility_black76,
    implied_volatility_from_config,
)
from data_processing.quality import evaluate_bhavcopy_quality
from data_processing.rust_bridge import DataProcessingBackend, resolve_data_processing_backend
from data_processing.service import DataProcessingService

__all__ = [
    "DEFAULT_CONSTANT_MATURITY_DAYS",
    "DEFAULT_MAX_CALENDAR_GAP_DAYS",
    "DEFAULT_PROCESSING_CONFIG_PATH",
    "BhavcopyQualityReport",
    "Black76Greeks",
    "DataProcessingBackend",
    "DataProcessingService",
    "DataQualityGateError",
    "LiquidityFilterConfig",
    "LiquidityFilterSchema",
    "ProcessingServiceConfig",
    "SpotVsBlack76Divergence",
    "black76_greeks",
    "black76_price",
    "build_daily_features_with_report",
    "build_daily_market_features",
    "check_trading_day_gaps_pure",
    "compare_black76_vs_spot_bs",
    "compute_expiry_surface_metrics",
    "compute_rolling_iv_percentile_pure",
    "compute_rolling_iv_rank_pure",
    "compute_trailing_rv_pure",
    "enrich_chain_with_black76",
    "evaluate_bhavcopy_quality",
    "filter_liquid_options",
    "implied_volatility_black76",
    "implied_volatility_from_config",
    "interpolate_constant_maturity_total_variance",
    "load_processing_config",
    "query_daily_features_duckdb",
    "resolve_data_processing_backend",
    "write_daily_features_parquet",
]
