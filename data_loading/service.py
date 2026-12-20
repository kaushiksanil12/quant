"""Loosely coupled microservice facade for the data-loading service."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from contracts.market_data import MarketDataLoader
from contracts.models import StrategyConfig
from contracts.processing import BhavcopyConfig, DataQualityChecker
from contracts.rust_abi import BackendPreference
from data_loading.bhavcopy import BhavcopyLoader, IndiaVixLoader
from data_loading.config import (
    DEFAULT_BHAVCOPY_CONFIG_PATH,
    DEFAULT_REFERENCE_DIR,
    load_bhavcopy_config,
)
from data_loading.downloader import DownloadSummary, download_nse_archive_range
from data_loading.parquet_store import ParquetDataLoader
from data_loading.rust_bridge import DataLoadingBackend, resolve_data_loading_backend
from data_loading.synthetic import SyntheticDataLoader


class DataLoadingService:
    """Microservice boundary encapsulating archive downloads, reference data, & chain loaders."""

    def __init__(
        self,
        *,
        bhavcopy_config_path: Path = DEFAULT_BHAVCOPY_CONFIG_PATH,
        reference_dir: Path = DEFAULT_REFERENCE_DIR,
        backend_mode: BackendPreference | None = None,
    ) -> None:
        self._bhavcopy_config_path = Path(bhavcopy_config_path)
        self._reference_dir = Path(reference_dir)
        self._backend: DataLoadingBackend = resolve_data_loading_backend(backend_mode)
        self._bhavcopy_cfg: BhavcopyConfig | None = None

    @property
    def backend(self) -> DataLoadingBackend:
        """Return active runtime backend descriptor (Python or compiled Rust PyO3)."""
        return self._backend

    def get_bhavcopy_config(self) -> BhavcopyConfig:
        """Load or return cached bhavcopy ingestion configuration."""
        if self._bhavcopy_cfg is None:
            self._bhavcopy_cfg = load_bhavcopy_config(self._bhavcopy_config_path)
        return self._bhavcopy_cfg

    def download_nse_archives(
        self,
        *,
        start_date: date,
        end_date: date,
        raw_dir: Path = Path("data/raw"),
        delay_sec: float = 0.10,
        max_workers: int = 4,
    ) -> DownloadSummary:
        """Fetch historical NSE F&O bhavcopies, Nifty 50 closes, and India VIX."""
        return download_nse_archive_range(
            start_date=start_date,
            end_date=end_date,
            raw_dir=raw_dir,
            bhavcopy_config_path=self._bhavcopy_config_path,
            reference_dir=self._reference_dir,
            delay_sec=delay_sec,
            max_workers=max_workers,
        )

    def create_bhavcopy_loader(
        self,
        *,
        bhavcopy_dir: Path,
        spot_csv_path: Path | None = None,
        strategy_config: StrategyConfig | None = None,
        quality_checker: DataQualityChecker | None = None,
        cache_dir: Path | None = None,
        reference_price_mode: Literal["SETTLE", "CLOSE"] | None = None,
        warn_on_placeholder_reference: bool = True,
    ) -> BhavcopyLoader:
        """Build a configured ``BhavcopyLoader`` implementing ``MarketDataLoader``."""
        return BhavcopyLoader(
            bhavcopy_dir=bhavcopy_dir,
            spot_csv_path=spot_csv_path,
            bhavcopy_config=self.get_bhavcopy_config(),
            strategy_config=strategy_config,
            reference_dir=self._reference_dir,
            cache_dir=cache_dir,
            quality_checker=quality_checker,
            reference_price_mode=reference_price_mode,
            warn_on_placeholder_reference=warn_on_placeholder_reference,
        )

    def create_synthetic_loader(
        self,
        strategy_config: StrategyConfig,
        *,
        start_date: date = date(2023, 1, 2),
        holidays: frozenset[date] = frozenset(),
    ) -> SyntheticDataLoader:
        """Build a deterministic synthetic EOD chain loader for pipeline testing."""
        return SyntheticDataLoader(strategy_config, start_date=start_date, holidays=holidays)

    def create_parquet_loader(
        self,
        parquet_path: Path,
        *,
        is_synthetic: bool = False,
        source_label: str = "parquet_eod_store",
    ) -> MarketDataLoader:
        """Build a lazy Parquet EOD store loader implementing ``MarketDataLoader``."""
        return ParquetDataLoader(
            parquet_path=parquet_path,
            is_synthetic=is_synthetic,
            source_label=source_label,
        )

    def load_india_vix(self, vix_csv_path: Path) -> object:
        """Load India VIX daily closes using the configured schema."""
        return IndiaVixLoader(self.get_bhavcopy_config().india_vix).load(vix_csv_path)
