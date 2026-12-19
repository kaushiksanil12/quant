"""Market data schemas, loaders, Parquet/DuckDB helpers, and synthetic generator."""

from data.loaders import (
    DataSchemaError,
    MarketDataLoader,
    NSEBhavcopyLoader,
    ParquetDataLoader,
    SyntheticDataLoader,
    query_eod_chain_duckdb,
    read_eod_chain_parquet,
    validate_eod_chain_frame,
    write_eod_chain_parquet,
)
from data.schemas import (
    DERIVATIVE_TICK_ARROW_SCHEMA,
    DERIVATIVE_TICK_POLARS_SCHEMA,
    DerivativeTick,
    ExpiryType,
    InstrumentType,
    OptionType,
    parse_tick_record,
    ticks_to_arrow_table,
    ticks_to_polars,
    validate_tick_batch_arrays,
)
from data.synthetic import (
    SYNTHETIC_DATA_WARNING_MESSAGE,
    SyntheticDataWarning,
    SyntheticNiftyGenerator,
    generate_trading_calendar,
)

__all__ = [
    "DERIVATIVE_TICK_ARROW_SCHEMA",
    "DERIVATIVE_TICK_POLARS_SCHEMA",
    "SYNTHETIC_DATA_WARNING_MESSAGE",
    "DataSchemaError",
    "DerivativeTick",
    "ExpiryType",
    "InstrumentType",
    "MarketDataLoader",
    "NSEBhavcopyLoader",
    "OptionType",
    "ParquetDataLoader",
    "SyntheticDataLoader",
    "SyntheticDataWarning",
    "SyntheticNiftyGenerator",
    "generate_trading_calendar",
    "parse_tick_record",
    "query_eod_chain_duckdb",
    "read_eod_chain_parquet",
    "ticks_to_arrow_table",
    "ticks_to_polars",
    "validate_eod_chain_frame",
    "validate_tick_batch_arrays",
    "write_eod_chain_parquet",
]
