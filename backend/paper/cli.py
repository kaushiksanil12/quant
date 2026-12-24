"""CLI and async live runner for Kotak Neo NIFTY data capture & long-only paper trading."""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from backend.broker.kotak.candles import backfill_today_candles
from backend.broker.kotak.client import (
    AUTH_REQUIREMENTS,
    KotakDataClientError,
    KotakDataOnlyClient,
    diagnose_auth_setup,
)
from backend.broker.kotak.config import (
    DEFAULT_KOTAK_ENV_PATH,
    DEFAULT_KOTAK_PAPER_CONFIG_PATH,
    DEFAULT_KOTAK_SESSION_PATH,
    KotakPaperConfig,
    load_kotak_credentials,
    load_kotak_paper_config,
)
from backend.broker.kotak.feed import KotakMarketFeedRunner, extract_spot_from_quotes_payload
from backend.broker.kotak.scrip_master import (
    SelectedOptionUniverse,
    ensure_daily_futures_contract,
    ensure_daily_instruments,
    extract_spot_from_option_chain_payload,
    select_nearest_expiry_band,
)
from backend.broker.kotak.storage import MarketTick, TickParquetStore
from backend.broker.spreads.config import load_spreads_config
from backend.broker.spreads.sampler import persist_spread_artifacts
from backend.paper.paper_broker import EodReport, PaperOptionsBroker
from backend.paper.replay import ReplayStrategyHook, replay_saved_ticks
from backend.paper.smoke_strategy import SmokeLongAtmConfig, SmokeLongAtmStrategy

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


def _is_auth_or_session_error(exc: Exception) -> bool:
    text = str(exc).lower()
    markers = ("401", "403", "424", "unauthorized", "expired", "invalid", "session", "token")
    return any(marker in text for marker in markers)


def _load_instruments_with_session_retry(
    client: KotakDataOnlyClient,
    *,
    config: KotakPaperConfig,
    trade_date: date,
    session_path: Path,
    force_refresh: bool,
    force_login: bool,
) -> tuple[pl.DataFrame, float | None, str]:
    try:
        return ensure_daily_instruments(
            client,
            trade_date=trade_date,
            cache_dir=config.data_paths.scrip_master_dir,
            exchange_segment=config.fo_exchange_segment,
            underlying_symbol=config.underlying_symbol,
            force_refresh=force_refresh,
        )
    except KotakDataClientError as exc:
        if force_login or not _is_auth_or_session_error(exc):
            raise
        logger.warning(
            "Cached session rejected by gateway (%s); re-authenticating with fresh TOTP.",
            exc,
        )
        client.authenticate_2fa()
        if client.session_metadata.has_trading_token:
            client.save_session(session_path)
        return ensure_daily_instruments(
            client,
            trade_date=trade_date,
            cache_dir=config.data_paths.scrip_master_dir,
            exchange_segment=config.fo_exchange_segment,
            underlying_symbol=config.underlying_symbol,
            force_refresh=force_refresh,
        )


def _resolve_initial_spot(
    client: KotakDataOnlyClient,
    *,
    config: KotakPaperConfig,
    trade_date: date,
    spot_hint: float | None = None,
) -> float | None:
    if spot_hint is not None and spot_hint > 0.0:
        return spot_hint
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
        spot = extract_spot_from_quotes_payload(q_payload)
        if spot is not None and spot > 0.0:
            return spot
    except Exception as exc:
        logger.debug("quotes() spot lookup unavailable (%s); trying option_chain spot.", exc)

    try:
        oc_payload = client.get_option_chain(
            exchange=config.fo_exchange_segment,
            underlying=config.underlying_symbol,
            instrument_type="option",
            count=1,
        )
        oc_spot = extract_spot_from_option_chain_payload(oc_payload)
        if oc_spot is not None and oc_spot > 0.0:
            return oc_spot
    except Exception as exc:
        logger.debug("option_chain() spot fallback unavailable (%s).", exc)

    try:
        hist_payload = client.get_historical_data(
            neosymbol=f"{config.spot_exchange_segment}|{config.spot_instrument_token}",
            interval=config.candle_interval,
            from_date=trade_date.isoformat(),
            to_date=trade_date.isoformat(),
        )
        candles = (hist_payload.get("data") or {}).get("candles") or []
        if candles and isinstance(candles[-1], (list, tuple)) and len(candles[-1]) >= 5:
            last_close = float(candles[-1][4])
            if last_close > 0.0:
                return last_close
    except Exception as exc:
        logger.debug("historical_data() spot fallback unavailable (%s).", exc)
    return None


def _ensure_authenticated_session(
    client: KotakDataOnlyClient,
    *,
    session_path: Path,
    force_login: bool = False,
) -> None:
    if force_login or not client.restore_session(session_path):
        client.authenticate_2fa()
        if client.session_metadata.has_trading_token:
            client.save_session(session_path)


@dataclass(frozen=True)
class MarketInfoSnapshot:
    """Summary of NIFTY market metadata/quotes fetched via TRADING_TOKEN/SID/BASE_URL."""

    trade_date: date
    data_center: str | None
    base_url: str | None
    scrip_contracts_count: int
    spot_price: float | None
    nearest_expiry: date | None
    selected_options_count: int
    spot_candles_count: int


def fetch_live_market_info(
    *,
    config: KotakPaperConfig,
    env_path: Path = DEFAULT_KOTAK_ENV_PATH,
    session_path: Path | None = None,
    force_refresh_scrip_master: bool = False,
    force_login: bool = False,
) -> MarketInfoSnapshot:
    """Authenticate (or reuse cached session) and fetch scrip master, spot, and 1m candles."""
    creds = load_kotak_credentials(env_path=env_path)
    client = KotakDataOnlyClient(creds, environment=config.environment)
    resolved_session_path = DEFAULT_KOTAK_SESSION_PATH if session_path is None else session_path

    _ensure_authenticated_session(
        client, session_path=resolved_session_path, force_login=force_login
    )

    now_ist = datetime.now(IST_ZONE).replace(tzinfo=None)
    today = now_ist.date()

    scrip_df, spot_hint, instr_source = _load_instruments_with_session_retry(
        client,
        config=config,
        trade_date=today,
        session_path=resolved_session_path,
        force_refresh=force_refresh_scrip_master,
        force_login=force_login,
    )
    logger.info("Loaded %d NIFTY option contracts via %s.", scrip_df.height, instr_source)

    spot_price = _resolve_initial_spot(
        client,
        config=config,
        trade_date=today,
        spot_hint=spot_hint,
    )
    universe: SelectedOptionUniverse | None = None
    if spot_price is not None and spot_price > 0.0:
        universe = select_nearest_expiry_band(
            scrip_df,
            as_of_date=today,
            spot_price=spot_price,
            strike_band_points=config.strike_band_points,
            max_subscriptions=config.max_subscriptions,
            include_spot_subscription=True,
            expiry_count=config.expiry_count,
        )

    spot_bars = 0
    if config.backfill_intraday_candles:
        tick_store = TickParquetStore(config.data_paths.ticks_dir)
        existing_candles = tick_store.load_candles(today)
        backfill = backfill_today_candles(
            client,
            trade_date=today,
            spot_exchange_segment=config.spot_exchange_segment,
            spot_instrument_token=config.spot_instrument_token,
            universe=universe,
            interval=config.candle_interval,
            now_ist=now_ist,
            request_delay_sec=config.candle_request_delay_sec,
            existing_candles_df=existing_candles,
            skip_cached_symbols=config.candle_skip_cached_symbols,
            min_cached_bars_complete=config.candle_min_cached_bars_complete,
            max_retries=config.candle_max_retries,
            retry_backoff_sec=config.candle_retry_backoff_sec,
            max_delay_sec=config.candle_max_delay_sec,
            flush_every_n_symbols=config.candle_flush_every_n_symbols,
            max_consecutive_rate_limits=config.candle_max_consecutive_rate_limits,
            on_chunk_fn=tick_store.save_candles,
        )
        tick_store.save_candles(backfill.candles_df)
        spot_bars = backfill.spot_bars_count

    meta = client.session_metadata
    return MarketInfoSnapshot(
        trade_date=today,
        data_center=meta.data_center,
        base_url=meta.base_url,
        scrip_contracts_count=scrip_df.height,
        spot_price=spot_price,
        nearest_expiry=universe.nearest_expiry if universe is not None else None,
        selected_options_count=len(universe.contracts) if universe is not None else 0,
        spot_candles_count=spot_bars,
    )


async def run_live_session(
    *,
    config: KotakPaperConfig,
    env_path: Path = DEFAULT_KOTAK_ENV_PATH,
    session_path: Path | None = None,
    duration_seconds: float | None = None,
    force_refresh_scrip_master: bool = False,
    force_login: bool = False,
    skip_backfill: bool = False,
    strategy_hook: ReplayStrategyHook | None = None,
    stop_event: asyncio.Event | None = None,
) -> EodReport:
    """Authenticate, refresh scrip master, backfill candles, stream WS, and write EOD report."""
    creds = load_kotak_credentials(env_path=env_path)
    client = KotakDataOnlyClient(creds, environment=config.environment)
    resolved_session_path = DEFAULT_KOTAK_SESSION_PATH if session_path is None else session_path

    # Step 1: Restore valid same-day session or complete interactive 2FA login (TRADING_TOKEN,
    # TRADING_SID, account BASE_URL, and feedUrl) BEFORE market-data REST calls.
    _ensure_authenticated_session(
        client, session_path=resolved_session_path, force_login=force_login
    )

    now_ist = datetime.now(IST_ZONE).replace(tzinfo=None)
    today = now_ist.date()

    # Step 2: Refresh/load daily option contracts against authenticated session BASE_URL.
    scrip_df, spot_hint, _instr_source = _load_instruments_with_session_retry(
        client,
        config=config,
        trade_date=today,
        session_path=resolved_session_path,
        force_refresh=force_refresh_scrip_master,
        force_login=force_login,
    )

    # Step 3: Best-effort spot seed before WS to select option band for 1min candle backfill.
    initial_spot = _resolve_initial_spot(
        client,
        config=config,
        trade_date=today,
        spot_hint=spot_hint,
    )
    initial_universe: SelectedOptionUniverse | None = None
    if initial_spot is not None and initial_spot > 0.0:
        initial_universe = select_nearest_expiry_band(
            scrip_df,
            as_of_date=today,
            spot_price=initial_spot,
            strike_band_points=config.strike_band_points,
            max_subscriptions=config.max_subscriptions,
            include_spot_subscription=True,
            expiry_count=config.expiry_count,
        )

    tick_store = TickParquetStore(config.data_paths.ticks_dir)
    if config.backfill_intraday_candles and not skip_backfill:
        existing_candles = tick_store.load_candles(today)
        backfill = backfill_today_candles(
            client,
            trade_date=today,
            spot_exchange_segment=config.spot_exchange_segment,
            spot_instrument_token=config.spot_instrument_token,
            universe=initial_universe,
            interval=config.candle_interval,
            now_ist=now_ist,
            request_delay_sec=config.candle_request_delay_sec,
            existing_candles_df=existing_candles,
            skip_cached_symbols=config.candle_skip_cached_symbols,
            min_cached_bars_complete=config.candle_min_cached_bars_complete,
            max_retries=config.candle_max_retries,
            retry_backoff_sec=config.candle_retry_backoff_sec,
            max_delay_sec=config.candle_max_delay_sec,
            flush_every_n_symbols=config.candle_flush_every_n_symbols,
            max_consecutive_rate_limits=config.candle_max_consecutive_rate_limits,
            on_chunk_fn=tick_store.save_candles,
        )
        tick_store.save_candles(backfill.candles_df)

    futures_contract = None
    if config.capture_futures_spread:
        futures_contract = ensure_daily_futures_contract(
            client,
            trade_date=today,
            cache_dir=config.data_paths.scrip_master_dir,
            exchange_segment=config.fo_exchange_segment,
            underlying_symbol=config.underlying_symbol,
            force_refresh=force_refresh_scrip_master,
        )

    broker = PaperOptionsBroker.load_or_create(
        broker_config=config.paper_broker,
        state_dir=config.data_paths.paper_state_dir,
        dashboard_export_dir=config.data_paths.dashboard_export_dir,
        tick_size=config.pricing.tick_size,
    )

    def _on_live_tick(tick: MarketTick) -> None:
        broker.on_tick(tick)
        if strategy_hook is not None:
            for req in strategy_hook(tick, broker):
                broker.submit_trade(req, as_of_ist=tick.received_at_ist)

    active_stop = stop_event or asyncio.Event()
    feed_runner = KotakMarketFeedRunner(
        client=client,
        config=config,
        scrip_df=scrip_df,
        tick_store=tick_store,
        trade_date=today,
        initial_spot=initial_spot,
        futures_contract=futures_contract,
        on_tick=_on_live_tick,
    )
    if initial_spot is None:
        feed_runner.seed_spot_from_rest()

    async def _timer_stopper(seconds: float) -> None:
        await asyncio.sleep(seconds)
        active_stop.set()

    if isinstance(strategy_hook, SmokeLongAtmStrategy):
        ws_start_ist = datetime.now(IST_ZONE).replace(tzinfo=None)
        target_exp = initial_universe.nearest_expiry if initial_universe is not None else None
        entry_cutoff = None
        force_exit = None
        if duration_seconds is not None and duration_seconds > 12.0:
            force_exit = ws_start_ist + timedelta(seconds=max(5.0, duration_seconds - 8.0))
            entry_cutoff = ws_start_ist + timedelta(
                seconds=max(5.0, duration_seconds - strategy_hook.config.hold_seconds - 10.0)
            )
        strategy_hook.configure_session_window(
            target_expiry=target_exp,
            entry_cutoff_ist=entry_cutoff,
            force_exit_after_ist=force_exit,
        )

    timer_task: asyncio.Task[None] | None = None
    if duration_seconds is not None and duration_seconds > 0.0:
        timer_task = asyncio.create_task(_timer_stopper(duration_seconds))

    try:
        await feed_runner.run(stop_event=active_stop)
    finally:
        if timer_task is not None and not timer_task.done():
            timer_task.cancel()

    if isinstance(strategy_hook, SmokeLongAtmStrategy) and broker.open_positions:
        close_ist = datetime.now(IST_ZONE).replace(tzinfo=None)
        for close_req in strategy_hook.build_force_close_requests(broker):
            res = broker.submit_trade(close_req, as_of_ist=close_ist)
            logger.info(
                "SmokeLongAtmStrategy shutdown close token=%s accepted=%s (%s).",
                close_req.instrument_token,
                res.accepted,
                res.reason,
            )

    if tick_store.has_ticks(today):
        spreads_cfg = load_spreads_config()
        persist_spread_artifacts(
            tick_store,
            spreads_cfg.resolved_gold_spreads_dir(),
            samples_root_dir=spreads_cfg.resolved_silver_samples_dir(),
            trade_date=today,
            max_quote_age_sec=config.paper_broker.max_quote_age_sec,
            spreads_config=spreads_cfg,
        )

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
        dashboard_export_dir=config.data_paths.dashboard_export_dir,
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
        help="Path to Kotak adapter YAML configuration.",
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
        "--info",
        action="store_true",
        help="Authenticate or reuse session and fetch market info snapshot.",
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
    mode.add_argument(
        "--check-auth",
        action="store_true",
        help="Verify kotak_neo.env syntax and cached session metadata without printing secrets.",
    )
    mode.add_argument(
        "--summarize-spreads",
        action="store_true",
        help="Aggregate saved Parquet ticks into spread_summary.parquet & calibration JSON.",
    )
    mode.add_argument(
        "--export-dashboard",
        action="store_true",
        help="Export dashboard_api-compatible Parquet tables from saved paper state/fills.",
    )
    parser.add_argument(
        "--spread-date",
        type=date.fromisoformat,
        default=None,
        help="Optional YYYY-MM-DD filter used with --summarize-spreads.",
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
    parser.add_argument(
        "--force-login",
        action="store_true",
        help="Ignore any cached same-day session_state.json and force fresh TOTP + MPIN login.",
    )
    parser.add_argument(
        "--strategy",
        choices=("none", "smoke_long_atm"),
        default="none",
        help=(
            "Paper strategy hook: 'none' (capture/MTM only) or 'smoke_long_atm' "
            "(SMOKE_TEST_NOT_STRATEGY_EDGE long-only ATM option round-trip)."
        ),
    )
    parser.add_argument(
        "--smoke-option-type",
        choices=("CE", "PE"),
        default="CE",
        help="Option type for --strategy smoke_long_atm (default: CE).",
    )
    parser.add_argument(
        "--smoke-hold-seconds",
        type=float,
        default=25.0,
        help="Seconds to hold before exiting in --strategy smoke_long_atm (default: 25).",
    )
    parser.add_argument(
        "--skip-backfill",
        action="store_true",
        help="Skip 1-minute candle backfill for faster live smoke-test startup.",
    )
    parser.add_argument(
        "--smoke-max-trades",
        type=int,
        default=1,
        help="Maximum round-trip trades for --strategy smoke_long_atm (default: 1).",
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

    if args.check_auth:
        session_path = DEFAULT_KOTAK_SESSION_PATH
        diag = diagnose_auth_setup(env_path=args.env_file, session_path=session_path)
        lines = [
            f"Kotak auth diagnostics (env_exists={diag.env_file_exists}, "
            f"env_path={diag.env_file_path}, session_exists={diag.session_file_exists}):"
        ]
        for item in diag.checks:
            status = "PASS" if item.passed else "FAIL"
            lines.append(f"  [{status}] {item.check_name:18s} : {item.detail}")
        logger.info("\n%s", "\n".join(lines))
        return 0 if diag.all_checks_passed else 1

    if args.summarize_spreads:
        tick_store = TickParquetStore(cfg.data_paths.ticks_dir)
        spreads_cfg = load_spreads_config()
        spread_report = persist_spread_artifacts(
            tick_store,
            spreads_cfg.resolved_gold_spreads_dir(),
            samples_root_dir=spreads_cfg.resolved_silver_samples_dir(),
            trade_date=args.spread_date,
            max_quote_age_sec=cfg.paper_broker.max_quote_age_sec,
            spreads_config=spreads_cfg,
        )
        logger.info(
            "Spread report: valid_quotes=%d days=%d calibration_ready=%s warnings=%d",
            spread_report["total_valid_quotes"],
            spread_report["distinct_trading_days"],
            spread_report["calibration_ready"],
            len(spread_report["warnings"]),
        )
        return 0

    if args.export_dashboard:
        broker = PaperOptionsBroker.load_or_create(
            broker_config=cfg.paper_broker,
            state_dir=cfg.data_paths.paper_state_dir,
            dashboard_export_dir=cfg.data_paths.dashboard_export_dir,
            tick_size=cfg.pricing.tick_size,
        )
        broker.generate_eod_report(persist=True)
        logger.info(
            "Exported paper_live dashboard artifacts to %s.",
            cfg.data_paths.dashboard_export_dir,
        )
        return 0

    if args.info:
        snap = fetch_live_market_info(
            config=cfg,
            env_path=args.env_file,
            force_refresh_scrip_master=args.refresh_scrip_master,
            force_login=args.force_login,
        )
        logger.info(
            "Market info (%s | dc=%s base_url=%s): scrip_contracts=%d spot=%s "
            "nearest_expiry=%s band_options=%d candles=%d",
            snap.trade_date,
            snap.data_center,
            snap.base_url,
            snap.scrip_contracts_count,
            f"{snap.spot_price:.2f}" if snap.spot_price is not None else "n/a",
            snap.nearest_expiry,
            snap.selected_options_count,
            snap.spot_candles_count,
        )
        return 0

    strategy_hook: ReplayStrategyHook | None = None
    if args.strategy == "smoke_long_atm":
        strategy_hook = SmokeLongAtmStrategy(
            SmokeLongAtmConfig(
                option_type=args.smoke_option_type,
                hold_seconds=args.smoke_hold_seconds,
                max_round_trips=args.smoke_max_trades,
            )
        )

    if args.live:
        logger.info("\n%s", format_auth_matrix_summary())
        report = asyncio.run(
            run_live_session(
                config=cfg,
                env_path=args.env_file,
                duration_seconds=args.duration_seconds,
                force_refresh_scrip_master=args.refresh_scrip_master,
                force_login=args.force_login,
                skip_backfill=args.skip_backfill,
                strategy_hook=strategy_hook,
            )
        )
    else:
        report = run_offline_replay_cli(
            config=cfg,
            replay_date=args.replay_date,
            strategy_hook=strategy_hook,
        )

    logger.info("\n%s", format_eod_report_summary(report))
    return 0
