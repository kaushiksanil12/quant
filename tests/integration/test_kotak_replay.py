"""Integration tests for offline Parquet tick replay and long-only paper trading."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from backtest.config import load_cost_config, resolve_cost_schedule
from backtest.risk_costs.costs import ExecutionChannel, compute_fill_cost_pure
from contracts.execution import OrderSide
from contracts.market_data import InstrumentType
from data_processing.pricing import black76_greeks, implied_volatility_from_config
from kotak_paper.config import KotakPaperBrokerConfig
from kotak_paper.paper_broker import PaperOptionsBroker, PaperTradeRequest
from kotak_paper.replay import replay_saved_ticks
from kotak_paper.storage import MarketTick, TickParquetStore
from models.config import load_strategy_config


def _spot_tick(ts: datetime, spot: float, seq: int) -> MarketTick:
    return MarketTick(
        received_at_ist=ts,
        exchange_time_ist=ts,
        has_exchange_time=True,
        trade_date=ts.date(),
        instrument_kind="SPOT",
        exchange_segment="nse_cm",
        instrument_token="Nifty 50",
        trading_symbol="Nifty 50",
        ltp=spot,
        spot_at_tick=spot,
        sequence_no=seq,
    )


def _opt_tick(
    ts: datetime,
    *,
    token: str,
    symbol: str,
    option_type: Literal["CE", "PE"],
    strike: float,
    expiry: date,
    lot_size: int,
    bid: float,
    ask: float,
    spot: float,
    seq: int,
    exch_time: datetime | None = None,
) -> MarketTick:
    return MarketTick(
        received_at_ist=ts,
        exchange_time_ist=exch_time or ts,
        has_exchange_time=True,
        trade_date=ts.date(),
        instrument_kind="OPTION",
        exchange_segment="nse_fo",
        instrument_token=token,
        trading_symbol=symbol,
        expiry_date=expiry,
        strike_price=strike,
        option_type=option_type,
        lot_size=lot_size,
        ltp=round((bid + ask) * 0.5, 2) if bid > 0 and ask > 0 else 0.0,
        bid=bid,
        bid_qty=650 if bid > 0 else 0,
        ask=ask,
        ask_qty=650 if ask > 0 else 0,
        volume=15000,
        open_interest=120000,
        spot_at_tick=spot,
        sequence_no=seq,
    )


def test_offline_replay_fills_costs_greeks_and_conservation(tmp_path: Path) -> None:
    """Offline replay executes BUY at ask, SELL at bid, charges costs, and computes Greeks."""
    tick_dir = tmp_path / "ticks"
    store = TickParquetStore(tick_dir)
    trade_day = date(2026, 4, 8)
    expiry = date(2026, 4, 16)
    lot_size = 65

    t0 = datetime(2026, 4, 8, 9, 30, 0)
    t1 = datetime(2026, 4, 8, 10, 30, 0)
    t2 = datetime(2026, 4, 8, 14, 0, 0)

    ticks = [
        _spot_tick(t0, 24500.0, 1),
        _opt_tick(
            t0,
            token="1003",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=lot_size,
            bid=198.0,
            ask=200.0,
            spot=24500.0,
            seq=2,
        ),
        _opt_tick(
            t0 + timedelta(seconds=1),
            token="1004",
            symbol="NIFTY16APR24500PE",
            option_type="PE",
            strike=24500.0,
            expiry=expiry,
            lot_size=lot_size,
            bid=179.0,
            ask=180.0,
            spot=24500.0,
            seq=3,
        ),
        _opt_tick(
            t1,
            token="1003",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=lot_size,
            bid=240.0,
            ask=242.0,
            spot=24590.0,
            seq=4,
        ),
        _opt_tick(
            t2,
            token="1004",
            symbol="NIFTY16APR24500PE",
            option_type="PE",
            strike=24500.0,
            expiry=expiry,
            lot_size=lot_size,
            bid=165.0,
            ask=167.0,
            spot=24590.0,
            seq=5,
        ),
    ]
    store.append_ticks(ticks)

    broker = PaperOptionsBroker.load_or_create(
        broker_config=KotakPaperBrokerConfig(starting_cash_inr=100_000.0),
        state_dir=tmp_path / "paper_state",
        warn_on_placeholder_costs=False,
    )

    def _hook(tick: MarketTick, b: PaperOptionsBroker) -> list[PaperTradeRequest]:
        if tick.sequence_no == 2:
            return [PaperTradeRequest(side="BUY", instrument_token="1003", lots=1)]
        if tick.sequence_no == 3:
            return [PaperTradeRequest(side="BUY", instrument_token="1004", lots=1)]
        if tick.sequence_no == 4:
            return [PaperTradeRequest(side="SELL", instrument_token="1003", lots=1)]
        return []

    summary = replay_saved_ticks(store, broker, strategy_hook=_hook, trade_date=trade_day)
    assert summary.ticks_processed == 5
    assert summary.fills_executed == 3

    fills = broker.fills
    assert fills[0].fill_price == pytest.approx(200.0)  # CE BUY at ask
    assert fills[1].fill_price == pytest.approx(180.0)  # PE BUY at ask
    assert fills[2].fill_price == pytest.approx(240.0)  # CE SELL at bid

    # Verify itemized costs match repo cost engine exactly with apply_slippage=False.
    schedule = resolve_cost_schedule(load_cost_config(warn_on_placeholder=False), trade_day)
    expected_buy_ce = compute_fill_cost_pure(
        contract_symbol="NIFTY16APR24500CE",
        instrument_type=InstrumentType.OPTIDX,
        side=OrderSide.BUY,
        trade_date=trade_day,
        quantity_lots=1,
        lot_size=lot_size,
        reference_price=200.0,
        bid_ask_spread=2.0,
        tick_size=0.05,
        schedule=schedule,
        execution_channel=ExecutionChannel.MARKET_ORDER,
        apply_slippage=False,
    )
    assert fills[0].total_charges_inr == pytest.approx(expected_buy_ce.total_charges_inr)
    assert fills[0].stt_inr == pytest.approx(expected_buy_ce.stt_inr)
    assert fills[0].stamp_duty_inr == pytest.approx(expected_buy_ce.stamp_duty_inr)

    # Verify IV & Greeks on CE BUY match repo pricing functions.
    pricing_cfg = load_strategy_config().pricing
    t_years = (datetime(2026, 4, 16, 15, 30, 0) - t0).total_seconds() / (
        float(pricing_cfg.calendar_days_per_year) * 86_400.0
    )
    carry_rate = pricing_cfg.risk_free_rate - pricing_cfg.dividend_yield
    fwd = 24500.0 * float(np.exp(carry_rate * t_years))
    exp_iv = float(
        implied_volatility_from_config(
            np.array([200.0]),
            np.array([fwd]),
            np.array([24500.0]),
            np.array([t_years]),
            np.array([True]),
            pricing_cfg,
        )[0]
    )
    exp_greeks = black76_greeks(
        np.array([fwd]),
        np.array([24500.0]),
        np.array([t_years]),
        np.array([pricing_cfg.risk_free_rate]),
        np.array([exp_iv]),
        np.array([True]),
        calendar_days_per_year=pricing_cfg.calendar_days_per_year,
    )
    assert fills[0].implied_vol == pytest.approx(exp_iv, rel=1e-6)
    assert fills[0].delta == pytest.approx(float(exp_greeks.delta[0]), rel=1e-6)
    assert fills[0].vega_per_pct == pytest.approx(float(exp_greeks.vega_per_pct[0]), rel=1e-6)

    # Realized CE PnL: (240 - 200) * 65 = +2600; open PE uPnL at bid 165 vs entry 180: -975.
    eod = summary.eod_report
    assert eod.realized_gross_pnl_inr == pytest.approx(2600.0)
    assert eod.unrealized_gross_pnl_inr == pytest.approx((165.0 - 180.0) * 65.0)
    assert eod.open_positions_count == 1
    assert eod.equity_inr == pytest.approx(eod.ending_cash_inr + eod.open_market_value_inr)
    assert eod.net_pnl_inr == pytest.approx(
        eod.realized_gross_pnl_inr + eod.unrealized_gross_pnl_inr - eod.total_costs_inr
    )
    assert (tmp_path / "paper_state" / f"eod_report_{trade_day.isoformat()}.json").exists()
    assert (tmp_path / "paper_state" / "trades.parquet").exists()


def test_quote_validation_long_only_and_cash_rejections(tmp_path: Path) -> None:
    """Rejects zero, crossed, stale quotes, shorting attempts, and cash over-commitments."""
    broker = PaperOptionsBroker.load_or_create(
        broker_config=KotakPaperBrokerConfig(starting_cash_inr=100_000.0, max_quote_age_sec=10.0),
        state_dir=tmp_path / "paper_state",
        warn_on_placeholder_costs=False,
    )
    expiry = date(2026, 4, 16)
    now = datetime(2026, 4, 8, 10, 0, 0)

    # Zero bid/ask rejected
    broker.on_tick(
        _opt_tick(
            now,
            token="ZERO1",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=65,
            bid=0.0,
            ask=150.0,
            spot=24500.0,
            seq=1,
        )
    )
    res_zero = broker.submit_trade(
        PaperTradeRequest(side="BUY", instrument_token="ZERO1", lots=1),
        as_of_ist=now,
    )
    assert not res_zero.accepted
    assert res_zero.reason == "ZERO_OR_NONPOSITIVE_QUOTE"

    # Crossed ask < bid rejected
    broker.on_tick(
        _opt_tick(
            now,
            token="CROSS1",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=65,
            bid=155.0,
            ask=150.0,
            spot=24500.0,
            seq=2,
        )
    )
    res_cross = broker.submit_trade(
        PaperTradeRequest(side="BUY", instrument_token="CROSS1", lots=1),
        as_of_ist=now,
    )
    assert not res_cross.accepted
    assert res_cross.reason == "CROSSED_QUOTE"

    # Stale quote (> 10s old) rejected
    broker.on_tick(
        _opt_tick(
            now - timedelta(seconds=25),
            token="STALE1",
            symbol="NIFTY16APR24500PE",
            option_type="PE",
            strike=24500.0,
            expiry=expiry,
            lot_size=65,
            bid=120.0,
            ask=121.0,
            spot=24500.0,
            seq=3,
        )
    )
    res_stale = broker.submit_trade(
        PaperTradeRequest(side="BUY", instrument_token="STALE1", lots=1),
        as_of_ist=now,
    )
    assert not res_stale.accepted
    assert res_stale.reason.startswith("STALE_QUOTE")

    # Fresh quote allows BUY, forbids SELL > held lots or naked SELL, forbids > Rs 1,00,000 cash
    broker.on_tick(
        _opt_tick(
            now,
            token="OK1",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=65,
            bid=199.0,
            ask=200.0,
            spot=24500.0,
            seq=4,
        )
    )
    res_short = broker.submit_trade(
        PaperTradeRequest(side="SELL", instrument_token="OK1", lots=1),
        as_of_ist=now,
    )
    assert not res_short.accepted
    assert res_short.reason == "SHORTING_FORBIDDEN"

    res_too_much = broker.submit_trade(
        PaperTradeRequest(side="BUY", instrument_token="OK1", lots=20),
        as_of_ist=now,
    )
    assert not res_too_much.accepted
    assert res_too_much.reason == "INSUFFICIENT_CASH"
    assert broker.cash_inr == pytest.approx(100_000.0)


def test_restart_recovery_matches_uninterrupted_replay(tmp_path: Path) -> None:
    """Stopping mid-session and reloading state produces identical final cash/PnL/trades."""
    expiry = date(2026, 4, 16)
    lot_size = 65
    t0 = datetime(2026, 4, 8, 9, 30, 0)
    t1 = datetime(2026, 4, 8, 11, 0, 0)

    ticks = [
        _opt_tick(
            t0,
            token="1003",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=lot_size,
            bid=150.0,
            ask=152.0,
            spot=24500.0,
            seq=1,
        ),
        _opt_tick(
            t1,
            token="1003",
            symbol="NIFTY16APR24500CE",
            option_type="CE",
            strike=24500.0,
            expiry=expiry,
            lot_size=lot_size,
            bid=190.0,
            ask=192.0,
            spot=24570.0,
            seq=2,
        ),
    ]

    # Reference uninterrupted run
    ref_broker = PaperOptionsBroker.load_or_create(
        broker_config=KotakPaperBrokerConfig(starting_cash_inr=100_000.0),
        state_dir=tmp_path / "ref_state",
        warn_on_placeholder_costs=False,
    )
    ref_broker.on_tick(ticks[0])
    assert ref_broker.submit_trade(
        PaperTradeRequest(side="BUY", instrument_token="1003", lots=2),
        as_of_ist=t0,
    ).accepted
    ref_broker.on_tick(ticks[1])
    assert ref_broker.submit_trade(
        PaperTradeRequest(side="SELL", instrument_token="1003", lots=2),
        as_of_ist=t1,
    ).accepted
    ref_eod = ref_broker.generate_eod_report(trade_date=date(2026, 4, 8), as_of_ist=t1)

    # Split run with process restart in the middle
    split_dir = tmp_path / "split_state"
    part1 = PaperOptionsBroker.load_or_create(
        broker_config=KotakPaperBrokerConfig(starting_cash_inr=100_000.0),
        state_dir=split_dir,
        warn_on_placeholder_costs=False,
    )
    part1.on_tick(ticks[0])
    assert part1.submit_trade(
        PaperTradeRequest(side="BUY", instrument_token="1003", lots=2),
        as_of_ist=t0,
    ).accepted
    del part1

    part2 = PaperOptionsBroker.load_or_create(
        broker_config=KotakPaperBrokerConfig(starting_cash_inr=100_000.0),
        state_dir=split_dir,
        warn_on_placeholder_costs=False,
    )
    assert len(part2.open_positions) == 1
    assert part2.open_positions["1003"].lots == 2
    assert part2.open_positions["1003"].avg_entry_price == pytest.approx(152.0)

    part2.on_tick(ticks[1])
    assert part2.submit_trade(
        PaperTradeRequest(side="SELL", instrument_token="1003", lots=2),
        as_of_ist=t1,
    ).accepted
    split_eod = part2.generate_eod_report(trade_date=date(2026, 4, 8), as_of_ist=t1)

    assert split_eod.ending_cash_inr == pytest.approx(ref_eod.ending_cash_inr)
    assert split_eod.equity_inr == pytest.approx(ref_eod.equity_inr)
    assert split_eod.realized_gross_pnl_inr == pytest.approx(ref_eod.realized_gross_pnl_inr)
    assert split_eod.total_costs_inr == pytest.approx(ref_eod.total_costs_inr)
    assert len(part2.fills) == len(ref_broker.fills) == 2
