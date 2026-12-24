"""Unit tests for live L1 spread logging/calibration, SEBI expiry-day ELM, and settle-div filter."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from backend.broker.spreads.calibrator import calibrate_spreads_pure
from backend.broker.spreads.cli import main as log_spreads_main
from backend.broker.spreads.models import (
    SpreadCalibrationInsufficientError,
    SpreadSnapshotLogger,
    SpreadSnapshotRecord,
)
from core.contracts.market_data import DERIVATIVE_TICK_POLARS_SCHEMA, InstrumentType
from core.contracts.processing import LiquidityFilterConfig
from ml.data_processing.chain_features import filter_liquid_options
from ml.evaluation.backtest.risk_costs.margin import compute_position_margin_pure
from ml.training.config import load_strategy_config

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


def test_spread_snapshot_logger_calibration_and_cli(tmp_path: Path) -> None:
    """Verify L1 spread ingestion, Parquet persistence, calibration, & sufficiency gate."""
    # Crossed quote (ask < bid) must fail loudly
    with pytest.raises(ValueError, match="Crossed/inverted L1 quote"):
        SpreadSnapshotRecord.from_raw_quote(
            captured_at_ist=datetime(2026, 12, 1, 9, 30, tzinfo=IST),
            trade_date=date(2026, 12, 1),
            contract_symbol="NIFTY26DECFUT",
            instrument_type=InstrumentType.FUTIDX,
            expiry_date=date(2026, 12, 31),
            underlying_spot=25000.0,
            bid=25105.0,
            ask=25100.0,
        )

    store_dir = tmp_path / "live_spreads"
    csv_drop = tmp_path / "broker_drop.csv"
    rows = [
        "captured_at_ist,trade_date,contract_symbol,instrument_type,expiry_date,strike_price,"
        "option_type,underlying_spot,india_vix,bid,ask,bid_qty,ask_qty,last_price,"
        "volume_contracts,open_interest_contracts"
    ]
    start_d = date(2026, 12, 1)
    for i in range(16):
        td = start_d + timedelta(days=i)
        ts = datetime(td.year, td.month, td.day, 12, 30, tzinfo=IST).isoformat()
        exp_opt = start_d + timedelta(days=20)
        exp_fut = start_d + timedelta(days=30)
        # 2 ATM CE/PE snapshots (40 bps) + 2 FUT snapshots (~1.0 bp)
        rows.append(
            f"{ts},{td.isoformat()},NIFTY_ATM_CE,OPTIDX,{exp_opt.isoformat()},25000,CE,"
            f"25000,14.5,199.60,200.40,130,130,200.0,5000,120000"
        )
        rows.append(
            f"{ts},{td.isoformat()},NIFTY_ATM_PE,OPTIDX,{exp_opt.isoformat()},25000,PE,"
            f"25000,14.5,199.60,200.40,130,130,200.0,4500,115000"
        )
        rows.append(
            f"{ts},{td.isoformat()},NIFTY_NEAR_FUT,FUTIDX,{exp_fut.isoformat()},,,"
            f"25000,14.5,25098.75,25101.25,650,650,25100.0,15000,300000"
        )
        ts2 = datetime(td.year, td.month, td.day, 15, 15, tzinfo=IST).isoformat()
        rows.append(
            f"{ts2},{td.isoformat()},NIFTY_NEAR_FUT,FUTIDX,{exp_fut.isoformat()},,,"
            f"25000,14.5,25098.75,25101.25,650,650,25100.0,18000,310000"
        )

    csv_drop.write_text("\n".join(rows) + "\n", encoding="utf-8")
    rc = log_spreads_main(
        [
            "--provider",
            "csv_json",
            "--import-file",
            str(csv_drop),
            "--store-dir",
            str(store_dir),
            "--calibrate",
            "--strict-calibration",
            "--min-days",
            "15",
            "--min-samples",
            "30",
        ]
    )
    assert rc == 0

    snap_df = SpreadSnapshotLogger(store_dir).load_all()
    assert snap_df.height == 64
    _, cal = calibrate_spreads_pure(snap_df, min_days=15, min_samples_per_bucket=30)
    assert cal["sufficient_for_costs_yaml"] is True
    assert cal["atm_option"]["median_bps"] == pytest.approx(40.0, abs=0.05)
    assert cal["futures"]["median_bps"] == pytest.approx(2.5 / 25100.0 * 10_000.0, abs=0.05)

    with pytest.raises(SpreadCalibrationInsufficientError):
        calibrate_spreads_pure(
            snap_df.head(6), min_days=15, min_samples_per_bucket=30, strict_sufficiency=True
        )


def test_sebi_nov_2024_expiry_day_extra_elm_and_settle_div_filter() -> None:
    """Verify +2% expiry-day ELM triggers on dte==0 >= eff date & settle filter works."""
    strat = load_strategy_config()
    cm_elm = strat.capital_margin.model_copy(
        update={
            "span_margin_pct": 0.12,
            "exposure_margin_pct": 0.02,
            "option_short_minimum_margin_pct": 0.02,
            "straddle_hedge_offset_pct": 0.50,
            "expiry_day_extra_elm_pct": 0.02,
            "expiry_day_extra_elm_effective_from": date(2024, 11, 20),
        }
    )

    u = np.array([-75.0, -75.0], dtype=np.float64)
    k = np.array([24000.0, 24000.0], dtype=np.float64)
    c = np.array([True, False], dtype=np.bool_)
    e_ids = np.array([0, 0], dtype=np.int64)
    spot = 24000.0

    # 1. Pre-effective date on expiry day -> standard 2% exposure only
    _, exp_pre = compute_position_margin_pure(
        option_signed_units=u,
        option_strikes=k,
        option_is_call=c,
        option_expiry_ids=e_ids,
        hedge_signed_units=0,
        underlying_spot=spot,
        margin_config=cm_elm,
        option_is_expiry_day=np.array([True, True], dtype=np.bool_),
        as_of_date=date(2024, 11, 14),
    )
    # 2. Post-effective date on non-expiry day -> standard 2% exposure only
    _, exp_non_exp = compute_position_margin_pure(
        option_signed_units=u,
        option_strikes=k,
        option_is_call=c,
        option_expiry_ids=e_ids,
        hedge_signed_units=0,
        underlying_spot=spot,
        margin_config=cm_elm,
        option_is_expiry_day=np.array([False, False], dtype=np.bool_),
        as_of_date=date(2024, 11, 21),
    )
    # 3. Post-effective date ON expiry day -> +2% extra ELM on both short legs (4% exposure)
    _, exp_expiry_post = compute_position_margin_pure(
        option_signed_units=u,
        option_strikes=k,
        option_is_call=c,
        option_expiry_ids=e_ids,
        hedge_signed_units=0,
        underlying_spot=spot,
        margin_config=cm_elm,
        option_is_expiry_day=np.array([True, True], dtype=np.bool_),
        as_of_date=date(2024, 11, 21),
    )
    short_notional = 2.0 * 75.0 * spot
    assert exp_pre == pytest.approx(0.02 * short_notional)
    assert exp_non_exp == pytest.approx(0.02 * short_notional)
    assert exp_expiry_post == pytest.approx(0.04 * short_notional)

    # Verify filter_liquid_options excludes theoretical settle diverges when configured
    td = date(2023, 5, 11)
    exp = date(2023, 6, 8)
    base_rows = [
        {
            "trade_date": td,
            "symbol": "NIFTY",
            "contract_symbol": "NIFTY_CLEAN_CE",
            "instrument_type": "OPTIDX",
            "expiry_date": exp,
            "expiry_type": "WEEKLY",
            "dte": 28,
            "strike_price": 18350.0,
            "option_type": "CE",
            "open": 225.0,
            "high": 235.0,
            "low": 220.0,
            "close": 230.0,
            "settle_price": 230.0,
            "bid": 229.0,
            "ask": 231.0,
            "volume_contracts": 120,
            "open_interest_contracts": 5000,
            "oi_change_contracts": 100,
            "lot_size": 50,
            "turnover_inr": 1000000.0,
            "underlying_spot": 18300.0,
        },
        {
            "trade_date": td,
            "symbol": "NIFTY",
            "contract_symbol": "NIFTY_THEOR_SETTLE_PE",
            "instrument_type": "OPTIDX",
            "expiry_date": exp,
            "expiry_type": "WEEKLY",
            "dte": 28,
            "strike_price": 18350.0,
            "option_type": "PE",
            "open": 220.0,
            "high": 230.0,
            "low": 215.0,
            "close": 225.0,
            "settle_price": 410.0,  # +82% vs close -> theoretical settle outlier
            "bid": 408.0,
            "ask": 412.0,
            "volume_contracts": 80,
            "open_interest_contracts": 5000,
            "oi_change_contracts": 100,
            "lot_size": 50,
            "turnover_inr": 1000000.0,
            "underlying_spot": 18300.0,
        },
    ]
    enr_stub = (
        pl.DataFrame(base_rows, schema=DERIVATIVE_TICK_POLARS_SCHEMA)
        .with_columns(
            pl.lit(18365.0).alias("forward_price"),
            pl.lit("PCP_IMPLIED").alias("forward_source"),
            pl.lit(28.0 / 365.0).alias("time_to_expiry_years"),
            pl.lit(0.13).alias("implied_vol"),
            pl.lit(0.50).alias("delta"),
            pl.lit(0.001).alias("gamma"),
            pl.lit(-5.0).alias("theta_annual"),
            pl.lit(-5.0).alias("theta_per_day"),
            pl.lit(2000.0).alias("vega"),
            pl.lit(20.0).alias("vega_per_pct"),
            pl.lit(False).alias("spot_bs_diverges_flag"),
        )
    )
    liq_default, _ = filter_liquid_options(enr_stub, price_source="settle_price")
    assert liq_default.height == 2
    liq_clean, _ = filter_liquid_options(
        enr_stub,
        filter_config=LiquidityFilterConfig(
            min_volume_contracts=50,
            max_settle_close_divergence_pct=0.15,
        ),
        price_source="settle_price",
    )
    assert liq_clean.height == 1
    assert liq_clean.get_column("contract_symbol").to_list() == ["NIFTY_CLEAN_CE"]
