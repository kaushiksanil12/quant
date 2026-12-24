"""Composition root wiring ``adapters_kotak`` + pricing + costs + ``spreads`` for paper trading."""

from backend.paper.cli import (
    MarketInfoSnapshot,
    build_arg_parser,
    fetch_live_market_info,
    format_auth_matrix_summary,
    format_eod_report_summary,
    main,
    run_live_session,
    run_offline_replay_cli,
)
from backend.paper.dashboard_export import (
    DashboardExportPaths,
    build_paper_equity_curve_frame,
    build_paper_trade_log_frame,
    export_dashboard_artifacts,
    upsert_daily_eod_snapshot,
)
from backend.paper.paper_broker import (
    EodReport,
    OptionValuationSnapshot,
    PaperFillRecord,
    PaperOptionsBroker,
    PaperPosition,
    PaperTradeRequest,
    PaperTradeResult,
)
from backend.paper.replay import ReplayStrategyHook, ReplaySummary, replay_saved_ticks
from backend.paper.smoke_strategy import SmokeLongAtmConfig, SmokeLongAtmStrategy

__all__ = [
    "DashboardExportPaths",
    "EodReport",
    "MarketInfoSnapshot",
    "OptionValuationSnapshot",
    "PaperFillRecord",
    "PaperOptionsBroker",
    "PaperPosition",
    "PaperTradeRequest",
    "PaperTradeResult",
    "ReplayStrategyHook",
    "ReplaySummary",
    "SmokeLongAtmConfig",
    "SmokeLongAtmStrategy",
    "build_arg_parser",
    "build_paper_equity_curve_frame",
    "build_paper_trade_log_frame",
    "export_dashboard_artifacts",
    "fetch_live_market_info",
    "format_auth_matrix_summary",
    "format_eod_report_summary",
    "main",
    "replay_saved_ticks",
    "run_live_session",
    "run_offline_replay_cli",
    "upsert_daily_eod_snapshot",
]
