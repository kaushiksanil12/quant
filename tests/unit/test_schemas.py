"""Tests for Pydantic v2, PyArrow, Polars schemas, and pure hot-path validators."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pytest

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
from execution_interface import (
    ORDER_LEG_INTENT_ARROW_SCHEMA,
    OrderIntent,
    OrderLegIntent,
    OrderPurpose,
    OrderSide,
    OrderType,
    TimeInForce,
    check_margin_pure,
    order_intents_to_arrow_table,
    route_order_intent_pure,
)
from models import (
    TRADING_SIGNAL_ARROW_SCHEMA,
    SignalAction,
    TradingSignal,
    VolatilityForecast,
    signals_to_arrow_table,
)


def _sample_option_tick() -> DerivativeTick:
    return parse_tick_record(
        {
            "trade_date": date(2025, 1, 2),
            "symbol": " nifty ",
            "contract_symbol": " nifty_20250130_24000_ce ",
            "instrument_type": InstrumentType.OPTIDX,
            "expiry_date": date(2025, 1, 30),
            "expiry_type": ExpiryType.MONTHLY,
            "dte": 28,
            "strike_price": 24000.0,
            "option_type": OptionType.CE,
            "open": 250.0,
            "high": 270.0,
            "low": 240.0,
            "close": 260.0,
            "settle_price": 260.0,
            "bid": 259.5,
            "ask": 260.5,
            "volume_contracts": 120_000,
            "open_interest_contracts": 85_000,
            "oi_change_contracts": 4_200,
            "lot_size": 75,
            "turnover_inr": 2_340_000_000.0,
            "underlying_spot": 24020.5,
        }
    )


def _sample_futures_tick() -> DerivativeTick:
    return DerivativeTick(
        trade_date=date(2025, 1, 2),
        symbol="NIFTY",
        contract_symbol="NIFTY_20250130_FUT",
        instrument_type=InstrumentType.FUTIDX,
        expiry_date=date(2025, 1, 30),
        expiry_type=ExpiryType.MONTHLY,
        dte=28,
        strike_price=None,
        option_type=None,
        open=24110.0,
        high=24160.0,
        low=24080.0,
        close=24135.0,
        settle_price=24135.0,
        bid=24133.5,
        ask=24136.5,
        volume_contracts=150_000,
        open_interest_contracts=140_000,
        oi_change_contracts=-1_500,
        lot_size=75,
        turnover_inr=271_518_750_000.0,
        underlying_spot=24020.5,
    )


def test_tick_schemas_arrow_and_polars_roundtrip() -> None:
    opt_tick = _sample_option_tick()
    fut_tick = _sample_futures_tick()
    assert opt_tick.symbol == "NIFTY"
    assert opt_tick.contract_symbol == "NIFTY_20250130_24000_CE"

    arrow_tbl = ticks_to_arrow_table([opt_tick, fut_tick])
    assert arrow_tbl.schema.equals(DERIVATIVE_TICK_ARROW_SCHEMA, check_metadata=False)
    assert arrow_tbl.num_rows == 2

    df = ticks_to_polars([opt_tick, fut_tick])
    assert df.schema == DERIVATIVE_TICK_POLARS_SCHEMA
    assert df.height == 2


def test_tick_schema_rejects_invalid_invariants() -> None:
    base = _sample_option_tick().model_dump(mode="python")

    bad_ohlc = dict(base, high=245.0)  # high < close (260.0)
    with pytest.raises(ValueError, match="high"):
        DerivativeTick.model_validate(bad_ohlc)

    bad_quote = dict(base, bid=265.0, ask=260.0)
    with pytest.raises(ValueError, match="ask"):
        DerivativeTick.model_validate(bad_quote)

    bad_opt = dict(base, strike_price=None)
    with pytest.raises(ValueError, match="strike_price"):
        DerivativeTick.model_validate(bad_opt)

    fut_base = _sample_futures_tick().model_dump(mode="python")
    bad_fut = dict(fut_base, option_type=OptionType.CE)
    with pytest.raises(ValueError, match="option_type"):
        DerivativeTick.model_validate(bad_fut)


def test_validate_tick_batch_arrays_pure_function() -> None:
    ok, errs = validate_tick_batch_arrays(
        open_px=np.array([100.0, 24100.0]),
        high_px=np.array([110.0, 24150.0]),
        low_px=np.array([95.0, 24050.0]),
        close_px=np.array([105.0, 24120.0]),
        settle_px=np.array([105.0, 24120.0]),
        bid_px=np.array([104.5, 24118.0]),
        ask_px=np.array([105.5, 24122.0]),
        strike_px=np.array([24000.0, 0.0]),
        is_option_mask=np.array([True, False]),
        lot_size=np.array([75, 75], dtype=np.int32),
        dte=np.array([28, 28], dtype=np.int32),
        underlying_spot=np.array([24020.0, 24020.0]),
    )
    assert ok is True
    assert errs == ()

    bad_ok, bad_errs = validate_tick_batch_arrays(
        open_px=np.array([100.0]),
        high_px=np.array([99.0]),  # Violates high >= max(open, close)
        low_px=np.array([95.0]),
        close_px=np.array([105.0]),
        settle_px=np.array([105.0]),
        bid_px=np.array([106.0]),  # Crossed quote
        ask_px=np.array([105.5]),
        strike_px=np.array([0.0]),  # Invalid option strike
        is_option_mask=np.array([True]),
        lot_size=np.array([75], dtype=np.int32),
        dte=np.array([28], dtype=np.int32),
        underlying_spot=np.array([24020.0]),
    )
    assert bad_ok is False
    assert len(bad_errs) == 3


def test_signal_schemas_and_arrow_conversion() -> None:
    forecast = VolatilityForecast(
        trade_date=date(2025, 1, 2),
        symbol="NIFTY",
        model_name="har_rv_v1",
        horizon_days=5,
        forecast_rv=0.13,
        atm_iv=0.17,
        iv_rank=76.5,
        iv_rv_spread=0.04,
    )
    assert forecast.iv_rv_spread == pytest.approx(0.04)

    sig = TradingSignal(
        signal_id="sig_20250102_001",
        trade_date=date(2025, 1, 2),
        generated_at=datetime(2025, 1, 2, 10, 0, tzinfo=UTC),
        symbol="NIFTY",
        action=SignalAction.ENTER_SHORT_STRADDLE,
        target_expiry=date(2025, 1, 30),
        atm_strike=24000.0,
        iv_rank=76.5,
        atm_iv=0.17,
        forecast_rv=0.13,
        iv_rv_spread=0.04,
        net_portfolio_delta_lots=0.0,
        confidence=0.82,
        reason="IVR > 70 and IV-RV > 0.02",
        is_synthetic_data=True,
    )
    tbl = signals_to_arrow_table([sig])
    assert tbl.schema.equals(TRADING_SIGNAL_ARROW_SCHEMA, check_metadata=False)
    assert tbl.num_rows == 1

    with pytest.raises(ValueError, match="timezone-aware"):
        TradingSignal.model_validate(
            {
                **sig.model_dump(mode="python"),
                "generated_at": datetime(2025, 1, 2, 10, 0),
            }
        )


def test_order_intent_and_margin_risk_checks() -> None:
    ce_leg = OrderLegIntent(
        leg_id="leg_ce_1",
        contract_symbol="NIFTY_20250130_24000_CE",
        instrument_type=InstrumentType.OPTIDX,
        expiry_date=date(2025, 1, 30),
        strike_price=24000.0,
        option_type=OptionType.CE,
        side=OrderSide.SELL,
        quantity_lots=1,
        lot_size=75,
        quantity_units=75,
        order_type=OrderType.LIMIT,
        limit_price=259.5,
        reference_mid_price=260.0,
        reference_spread=1.0,
    )
    pe_leg = OrderLegIntent(
        leg_id="leg_pe_1",
        contract_symbol="NIFTY_20250130_24000_PE",
        instrument_type=InstrumentType.OPTIDX,
        expiry_date=date(2025, 1, 30),
        strike_price=24000.0,
        option_type=OptionType.PE,
        side=OrderSide.SELL,
        quantity_lots=1,
        lot_size=75,
        quantity_units=75,
        order_type=OrderType.LIMIT,
        limit_price=249.5,
        reference_mid_price=250.0,
        reference_spread=1.0,
    )
    intent = OrderIntent(
        intent_id="ord_001",
        signal_id="sig_20250102_001",
        trade_date=date(2025, 1, 2),
        symbol="NIFTY",
        purpose=OrderPurpose.STRADDLE_ENTRY,
        time_in_force=TimeInForce.DAY,
        legs=(ce_leg, pe_leg),
        estimated_margin_inr=270_000.0,
        available_margin_inr=2_500_000.0,
        max_slippage_bps=25.0,
    )

    arrow_tbl = order_intents_to_arrow_table([intent])
    assert arrow_tbl.schema.equals(ORDER_LEG_INTENT_ARROW_SCHEMA, check_metadata=False)
    assert arrow_tbl.num_rows == 2

    approved_decision = route_order_intent_pure(
        intent,
        required_span_inr=216_000.0,
        required_exposure_inr=54_000.0,
        max_utilization_pct=0.85,
        margin_buffer_inr=50_000.0,
    )
    assert approved_decision.accepted is True
    assert approved_decision.routed_leg_ids == ("leg_ce_1", "leg_pe_1")

    rejected_decision = route_order_intent_pure(
        intent,
        required_span_inr=2_000_000.0,
        required_exposure_inr=500_000.0,
        max_utilization_pct=0.85,
        margin_buffer_inr=50_000.0,
    )
    assert rejected_decision.accepted is False
    assert rejected_decision.routed_leg_ids == ()
    assert rejected_decision.margin_check.rejection_reason is not None

    margin_zero = check_margin_pure(
        required_span_inr=100.0,
        required_exposure_inr=0.0,
        available_margin_inr=0.0,
        max_utilization_pct=0.85,
    )
    assert margin_zero.approved is False
