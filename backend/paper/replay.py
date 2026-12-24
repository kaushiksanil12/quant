"""Offline tick replay harness for saved Parquet ticks and paper-broker validation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from backend.broker.kotak.storage import MarketTick, TickParquetStore
from backend.paper.paper_broker import EodReport, PaperOptionsBroker, PaperTradeRequest

logger = logging.getLogger(__name__)

ReplayStrategyHook = Callable[[MarketTick, PaperOptionsBroker], list[PaperTradeRequest]]


@dataclass(frozen=True)
class ReplaySummary:
    """Result returned by replaying saved Parquet ticks through ``PaperOptionsBroker``."""

    ticks_processed: int
    fills_executed: int
    rejected_requests: int
    eod_report: EodReport


def replay_saved_ticks(
    tick_store: TickParquetStore,
    broker: PaperOptionsBroker,
    *,
    strategy_hook: ReplayStrategyHook | None = None,
    trade_date: date | None = None,
    persist_eod: bool = True,
) -> ReplaySummary:
    """Replay saved Parquet ticks strictly chronologically into ``PaperOptionsBroker``."""
    ticks_processed = 0
    initial_fills = len(broker.fills)
    last_tick: MarketTick | None = None

    for tick in tick_store.iter_replay_ticks(trade_date=trade_date):
        ticks_processed += 1
        last_tick = tick
        broker.on_tick(tick)
        if strategy_hook is not None:
            for req in strategy_hook(tick, broker):
                broker.submit_trade(req, as_of_ist=tick.received_at_ist)

    report_date = (
        trade_date
        if trade_date is not None
        else (last_tick.trade_date if last_tick is not None else date.today())
    )
    eod = broker.generate_eod_report(
        trade_date=report_date,
        as_of_ist=last_tick.received_at_ist if last_tick is not None else None,
        persist=persist_eod,
    )
    fills_executed = len(broker.fills) - initial_fills
    logger.info(
        "Replayed %d ticks for date=%s -> %d fills, net PnL=Rs %.2f, equity=Rs %.2f",
        ticks_processed,
        report_date,
        fills_executed,
        eod.net_pnl_inr,
        eod.equity_inr,
    )
    return ReplaySummary(
        ticks_processed=ticks_processed,
        fills_executed=fills_executed,
        rejected_requests=eod.rejected_requests,
        eod_report=eod,
    )
