"""Tests for synthetic NIFTY options chain generator, loader interface, Parquet, and DuckDB."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from contracts.models import StrategyConfig
from data_loading import (
    DERIVATIVE_TICK_POLARS_SCHEMA,
    NSEBhavcopyLoader,
    ParquetDataLoader,
    SyntheticDataLoader,
    SyntheticDataWarning,
    SyntheticNiftyGenerator,
    query_eod_chain_duckdb,
    read_eod_chain_parquet,
    validate_eod_chain_frame,
    write_eod_chain_parquet,
)


def test_synthetic_generator_emits_warning_and_matches_schema(
    compact_strategy_config: StrategyConfig,
) -> None:
    gen = SyntheticNiftyGenerator(compact_strategy_config, start_date=date(2024, 1, 1))
    with pytest.warns(SyntheticDataWarning, match="NOT evidence of edge"):
        df = gen.generate()

    assert df.height > 0
    assert df.schema == DERIVATIVE_TICK_POLARS_SCHEMA
    validate_eod_chain_frame(df)

    inst_types = set(df.get_column("instrument_type").unique().to_list())
    exp_types = set(df.get_column("expiry_type").unique().to_list())
    assert inst_types == {"FUTIDX", "OPTIDX"}
    assert exp_types == {"WEEKLY", "MONTHLY"}


def test_synthetic_generator_is_deterministic(
    compact_strategy_config: StrategyConfig,
) -> None:
    gen1 = SyntheticNiftyGenerator(compact_strategy_config, start_date=date(2024, 1, 1))
    gen2 = SyntheticNiftyGenerator(compact_strategy_config, start_date=date(2024, 1, 1))

    df1 = gen1.generate(emit_warning=False)
    df2 = gen2.generate(emit_warning=False)
    assert df1.equals(df2)


def test_synthetic_chain_has_entry_dte_window_and_put_call_parity(
    compact_strategy_config: StrategyConfig,
) -> None:
    gen = SyntheticNiftyGenerator(compact_strategy_config, start_date=date(2024, 1, 1))
    df = gen.generate(emit_warning=False)

    # Every trading day must have at least one expiry inside [28, 45] DTE
    entry_candidates = (
        df.filter(
            (pl.col("instrument_type") == "OPTIDX")
            & (pl.col("dte") >= compact_strategy_config.strategy.target_entry_dte_min)
            & (pl.col("dte") <= compact_strategy_config.strategy.target_entry_dte_max)
        )
        .select("trade_date")
        .unique()
    )
    total_days = df.select("trade_date").unique().height
    assert entry_candidates.height == total_days

    # Check Black-76 put-call parity across monthly expiries where FUTIDX forward price is observed
    futs = df.filter(pl.col("instrument_type") == "FUTIDX").select(
        ["trade_date", "expiry_date", pl.col("close").alias("fut_close")]
    )
    calls = df.filter(
        (pl.col("instrument_type") == "OPTIDX") & (pl.col("option_type") == "CE")
    ).select(
        ["trade_date", "expiry_date", "dte", "strike_price", pl.col("close").alias("ce_close")]
    )
    puts = df.filter(
        (pl.col("instrument_type") == "OPTIDX") & (pl.col("option_type") == "PE")
    ).select(["trade_date", "expiry_date", "strike_price", pl.col("close").alias("pe_close")])

    joined = calls.join(puts, on=["trade_date", "expiry_date", "strike_price"]).join(
        futs, on=["trade_date", "expiry_date"]
    )
    assert joined.height > 0

    r = compact_strategy_config.pricing.risk_free_rate
    cal_days = compact_strategy_config.pricing.calendar_days_per_year
    t_years = joined.get_column("dte").to_numpy() / cal_days
    lhs = joined.get_column("ce_close").to_numpy() - joined.get_column("pe_close").to_numpy()
    rhs = np.exp(-r * t_years) * (
        joined.get_column("fut_close").to_numpy() - joined.get_column("strike_price").to_numpy()
    )
    # Discrepancy arises solely from 0.05 tick rounding on CE, PE, and FUTIDX
    max_parity_err = float(np.max(np.abs(lhs - rhs)))
    assert max_parity_err <= 0.25


def test_loader_abstraction_parquet_and_duckdb(
    tmp_path: Path,
    compact_strategy_config: StrategyConfig,
) -> None:
    syn_loader = SyntheticDataLoader(compact_strategy_config, start_date=date(2024, 1, 1))
    assert syn_loader.is_synthetic is True
    min_d, max_d = syn_loader.available_date_range("NIFTY")

    with pytest.warns(SyntheticDataWarning):
        full_df = syn_loader.load_eod_chain(min_d, max_d, symbol="NIFTY")

    parquet_path = tmp_path / "nifty_eod_synthetic.parquet"
    write_eod_chain_parquet(full_df, parquet_path)
    read_back = read_eod_chain_parquet(parquet_path)
    assert read_back.equals(full_df)

    pq_loader = ParquetDataLoader(parquet_path, is_synthetic=True)
    assert pq_loader.available_date_range("NIFTY") == (min_d, max_d)
    mid_date = syn_loader._generator.trading_days[10]
    subset = pq_loader.load_eod_chain(min_d, mid_date, symbol="NIFTY")
    assert subset.height < full_df.height
    assert subset.get_column("trade_date").max() == mid_date

    spot_df = pq_loader.load_spot_series(min_d, mid_date, symbol="NIFTY")
    assert spot_df.height == 11

    duck_summary = query_eod_chain_duckdb(
        parquet_path,
        """
        SELECT instrument_type, COUNT(*) AS row_count
        FROM eod_chain
        GROUP BY instrument_type
        ORDER BY instrument_type
        """,
    )
    assert duck_summary.get_column("instrument_type").to_list() == ["FUTIDX", "OPTIDX"]
    assert sum(duck_summary.get_column("row_count").to_list()) == full_df.height

    duck_df_summary = query_eod_chain_duckdb(
        full_df,
        "SELECT COUNT(DISTINCT trade_date) AS n_days FROM eod_chain",
    )
    assert duck_df_summary.get_column("n_days").to_list() == [45]

    bhav_loader = NSEBhavcopyLoader(tmp_path)
    assert bhav_loader.is_synthetic is False
    with pytest.raises(NotImplementedError):
        bhav_loader.load_eod_chain(min_d, max_d)
