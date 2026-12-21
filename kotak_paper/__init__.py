"""Strictly data-only Kotak Neo live NIFTY market-data adapter & long-only paper trader."""

from kotak_paper.candles import CandleBackfillResult, backfill_today_candles
from kotak_paper.client import (
    AUTH_REQUIREMENTS,
    KotakDataClientError,
    KotakDataOnlyClient,
    KotakSessionMetadata,
    SdkAuthRequirement,
)
from kotak_paper.config import (
    KotakCredentialError,
    KotakCredentials,
    KotakPaperConfig,
    load_kotak_credentials,
    load_kotak_paper_config,
    prompt_totp,
)
from kotak_paper.feed import KotakMarketFeedRunner
from kotak_paper.paper_broker import (
    EodReport,
    OptionValuationSnapshot,
    PaperFillRecord,
    PaperOptionsBroker,
    PaperPosition,
    PaperTradeRequest,
    PaperTradeResult,
)
from kotak_paper.replay import ReplaySummary, replay_saved_ticks
from kotak_paper.runner import MarketInfoSnapshot, fetch_live_market_info
from kotak_paper.scrip_master import (
    ScripMasterError,
    ScripMasterRecord,
    SelectedOptionUniverse,
    ensure_daily_instruments,
    ensure_daily_scrip_master,
    extract_spot_from_option_chain_payload,
    parse_nse_fo_scrip_master_csv,
    parse_option_chain_payload,
    select_nearest_expiry_band,
)
from kotak_paper.storage import MarketTick, TickParquetStore

__all__ = [
    "AUTH_REQUIREMENTS",
    "CandleBackfillResult",
    "EodReport",
    "KotakCredentialError",
    "KotakCredentials",
    "KotakDataClientError",
    "KotakDataOnlyClient",
    "KotakMarketFeedRunner",
    "KotakPaperConfig",
    "KotakSessionMetadata",
    "MarketInfoSnapshot",
    "MarketTick",
    "OptionValuationSnapshot",
    "PaperFillRecord",
    "PaperOptionsBroker",
    "PaperPosition",
    "PaperTradeRequest",
    "PaperTradeResult",
    "ReplaySummary",
    "ScripMasterError",
    "ScripMasterRecord",
    "SdkAuthRequirement",
    "SelectedOptionUniverse",
    "TickParquetStore",
    "backfill_today_candles",
    "ensure_daily_instruments",
    "ensure_daily_scrip_master",
    "extract_spot_from_option_chain_payload",
    "fetch_live_market_info",
    "load_kotak_credentials",
    "load_kotak_paper_config",
    "parse_nse_fo_scrip_master_csv",
    "parse_option_chain_payload",
    "prompt_totp",
    "replay_saved_ticks",
    "select_nearest_expiry_band",
]
