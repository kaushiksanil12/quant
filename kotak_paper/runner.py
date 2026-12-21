"""CLI and async live runner for Kotak Neo NIFTY data capture & long-only paper trading."""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from kotak_paper.candles import backfill_today_candles
from kotak_paper.client import AUTH_REQUIREMENTS, KotakDataOnlyClient
from kotak_paper.config import (
    DEFAULT_KOTAK_ENV_PATH,
    DEFAULT_KOTAK_PAPER_CONFIG_PATH,
    KotakPaperConfig,
    load_kotak_credentials,
    load_kotak_paper_config,
)
from kotak_paper.feed import KotakMarketFeedRunner, extract_spot_from_quotes_payload
from kotak_paper.paper_broker import EodReport, PaperOptionsBroker
from kotak_paper.replay import ReplayStrategyHook, replay_saved_ticks
from kotak_paper.scrip_master import (
    SelectedOptionUniverse,
    ensure_daily_scrip_master,
    select_nearest_expiry_band,
)
from kotak_paper.storage import MarketTick, TickParquetStore

logger = logging.getLogger(__name__)
IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")


def format_auth_matrix_summary() -> str:
    """Return a clean summary of token-only vs 2FA calls for operator awareness."""
    lines = ["Kotak Neo SDK endpoint auth summary (kotakneoapi==3.0.13):"]
    for item in AUTH_REQUIREMENTS:
        lines.append(f"  - {item.method_name:16s} [{item.auth_tier}] : {item.notes}")
    return "\n".join(lines)


def format_eod_report_summary(report: EodReport) -> str:
    """Format an end-of-day paper portfolio summary report without secrets."""
    ts_str = f"{report.as_of_ist:%H:%M:%S} IST"
    lines = [
        f"EOD Paper Portfolio Report ({report.trade_date.isoformat()} @ {ts_str})",
        f"  Starting Cash     : Rs {report.starting_cash_inr:,.2f}",
        f"  Ending Cash       : Rs {report.ending_cash_inr:,.2f}",
        f"  Open MTM Value    : Rs {report.open_market_value_inr:,.2f}",
        f"  Total Equity      : Rs {report.equity_inr:,.2f}",
        f"  Realized Gross PnL: Rs {report.realized_gross_pnl_inr:,.2f}",
        f"  Unrealized Gross  : Rs {report.unrealized_gross_pnl_inr:,.2f}",
        f"  Total Charges     : Rs {report.total_costs_inr:,.2f}",
        f"  Net PnL           : Rs {report.net_pnl_inr:,.2f}",
        f"  Fills / Rejected  : {report.total_fills} / {report.rejected_requests}",
        (
            f"  Open Positions    : {report.open_positions_count} "
            f"(net delta units={report.net_portfolio_delta_units:.2f})"
        ),
    ]
    for pos in report.positions:
        iv_txt = f"{pos.implied_vol * 100:.2f}%" if pos.implied_vol is not None else "n/a"
        delta_txt = f"{pos.delta:.3f}" if pos.delta is not None else "n/a"
        lines.append(
            f"    * {pos.trading_symbol} | lots={pos.lots}x{pos.lot_size} | "
            f"entry={pos.avg_entry_price:.2f} mark={pos.mark_price:.2f} ({pos.mark_source}) | "
            f"uPnL=Rs {pos.unrealized_gross_pnl_inr:,.2f} | IV={iv_txt} delta={delta_txt}"
        )
    return "\n".join(lines)


async def run_live_session(
    *,
    config: KotakPaperConfig,
    env_path: Path = DEFAULT_KOTAK_ENV_PATH,
    duration_seconds: float | None = None,
    force_refresh_scrip_master: bool = False,
    strategy_hook: ReplayStrategyHook | None = None,
) -> EodReport:
    """Authenticate, refresh scrip master, backfill candles, stream WS, and write EOD report."""
    creds = load_kotak_credentials(env_path=env_path)
    client = KotakDataOnlyClient(creds, environment=config.environment)

    now_ist = datetime.now(IST_ZONE).replace(tzinfo=None)
    today = now_ist.date()

    # Step 1: Daily scrip master refresh (token-only in SDK; cache in Parquet/CSV).
    scrip_df = ensure_daily_scrip_master(
        client,
        trade_date=today,
        cache_dir=config.data_paths.scrip_master_dir,
        exchange_segment=config.fo_exchange_segment,
        underlying_symbol=config.underlying_symbol,
        force_refresh=force_refresh_scrip_master,
    )

    # Step 2: Best-effort spot quote before WS to select option band for 1min candle backfill.
    initial_spot: float | None = None
    initial_universe: SelectedOptionUniverse | None = None
    try:
        q_payload = client.get_quotes(
            [
                {
                    "exchange_segment": config.spot_exchange_segment,
                    "instrument_token": config.spot_instrument_token,
                }
            ],
            quote_type="all",
        )
        initial_spot = extract_spot_from_quotes_payload(q_payload)
        if initial_spot is not None and initial_spot > 0.0:
            initial_universe = select_nearest_expiry_band(
                scrip_df,
                as_of_date=today,
                spot_price=initial_spot,
                strike_band_points=config.strike_band_points,
                max_subscriptions=config.max_subscriptions,
                include_spot_subscription=True,
            )
    except Exception as exc:
        logger.warning(
            "Pre-2FA token-only quote seed failed (may need 2FA on live gateway): %s",
            exc,
        )

    tick_store = TickParquetStore(config.data_paths.ticks_dir)
    if config.backfill_intraday_candles:
        backfill = backfill_today_candles(
            client,
            trade_date=today,
            spot_exchange_segment=config.spot_exchange_segment,
            spot_instrument_token=config.spot_instrument_token,
            universe=initial_universe,
            interval=config.candle_interval,
            now_ist=now_ist,
        )
        tick_store.save_candles(backfill.candles_df)

    # Step 3: Interactive 6-digit TOTP + MPIN 2FA login for WebSocket streaming.
    client.authenticate_2fa()

    broker = PaperOptionsBroker.load_or_create(
        broker_config=config.paper_broker,
        state_dir=config.data_paths.paper_state_dir,
        tick_size=config.pricing.tick_size,
    )

    def _on_live_tick(tick: MarketTick) -> None:
        broker.on_tick(tick)
        if strategy_hook is not None:
            for req in strategy_hook(tick, broker):
                broker.submit_trade(req, as_of_ist=tick.received_at_ist)

    stop_event = asyncio.Event()
    feed_runner = KotakMarketFeedRunner(
        client=client,
        config=config,
        scrip_df=scrip_df,
        tick_store=tick_store,
        trade_date=today,
        initial_spot=initial_spot,
        on_tick=_on_live_tick,
    )
    if initial_spot is None:
        feed_runner.seed_spot_from_rest()

    async def _timer_stopper(seconds: float) -> None:
        await asyncio.sleep(seconds)
        stop_event.set()

    timer_task: asyncio.Task[None] | None = None
    if duration_seconds is not None and duration_seconds > 0.0:
        timer_task = asyncio.create_task(_timer_stopper(duration_seconds))

    try:
        await feed_runner.run(stop_event=stop_event)
    finally:
        if timer_task is not None and not timer_task.done():
            timer_task.cancel()

    end_ist = datetime.now(IST_ZONE).replace(tzinfo=None)
    return broker.generate_eod_report(trade_date=today, as_of_ist=end_ist, persist=True)


def run_offline_replay_cli(
    *,
    config: KotakPaperConfig,
    replay_date: date | None = None,
    strategy_hook: ReplayStrategyHook | None = None,
) -> EodReport:
    """Replay saved Parquet ticks offline through ``PaperOptionsBroker`` and emit EOD report."""
    tick_store = TickParquetStore(config.data_paths.ticks_dir)
    broker = PaperOptionsBroker.load_or_create(
        broker_config=config.paper_broker,
        state_dir=config.data_paths.paper_state_dir,
        tick_size=config.pricing.tick_size,
    )
    summary = replay_saved_ticks(
        tick_store,
        broker,
        strategy_hook=strategy_hook,
        trade_date=replay_date,
        persist_eod=True,
    )
    return summary.eod_report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for live stream vs offline tick replay."""
    parser = argparse.ArgumentParser(
        description="Kotak Neo strictly data-only NIFTY stream & long-only paper trader."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_KOTAK_PAPER_CONFIG_PATH,
        help="Path to kotak_paper YAML configuration.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_KOTAK_ENV_PATH,
        help="Path to .env file holding NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, NEO_MPIN.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live",
        action="store_true",
        help="Connect live to Kotak Neo (prompts interactively for 6-digit TOTP).",
    )
    mode.add_argument(
        "--replay-date",
        type=date.fromisoformat,
        default=None,
        help="Replay saved Parquet ticks offline for YYYY-MM-DD.",
    )
    mode.add_argument(
        "--show-auth-matrix",
        action="store_true",
        help="Print token-only vs TOTP+MPIN endpoint table and exit.",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=None,
        help="Optional live capture duration limit before cleanly generating EOD report.",
    )
    parser.add_argument(
        "--refresh-scrip-master",
        action="store_true",
        help="Force re-download of today's scrip master CSV instead of using cache.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for live streaming or offline replay."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_kotak_paper_config(args.config)

    if args.show_auth_matrix:
        logger.info("\n%s", format_auth_matrix_summary())
        return 0

    if args.live:
        logger.info("\n%s", format_auth_matrix_summary())
        report = asyncio.run(
            run_live_session(
                config=cfg,
                env_path=args.env_file,
                duration_seconds=args.duration_seconds,
                force_refresh_scrip_master=args.refresh_scrip_master,
            )
        )
    else:
        report = run_offline_replay_cli(config=cfg, replay_date=args.replay_date)

    logger.info("\n%s", format_eod_report_summary(report))
    return 0
