"""Processing microservice facade implementing ``PricingKernelPort`` & ``DataQualityChecker``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.models import StrategyConfig
from core.contracts.processing import (
    Black76Greeks,
    LiquidityFilterConfig,
    PricingConfig,
)
from core.contracts.rust_abi import BackendPreference
from ml.data_processing.chain_features import (
    build_daily_features_with_report,
    enrich_chain_with_black76,
)
from ml.data_processing.config import (
    DEFAULT_PROCESSING_CONFIG_PATH,
    ProcessingServiceConfig,
    load_processing_config,
)
from ml.data_processing.kotak_v2 import KotakV2ProcessingOutput, process_kotak_v2_day
from ml.data_processing.rust_bridge import DataProcessingBackend, resolve_data_processing_backend


class DataProcessingService:
    """Stateless processing microservice implementing pricing, QA gate, and chain features."""

    def __init__(
        self,
        *,
        config_path: Path = DEFAULT_PROCESSING_CONFIG_PATH,
        backend_mode: BackendPreference | None = None,
    ) -> None:
        self._config_path = Path(config_path)
        self._backend: DataProcessingBackend = resolve_data_processing_backend(backend_mode)
        self._cfg: ProcessingServiceConfig | None = None

    @property
    def backend(self) -> DataProcessingBackend:
        """Return active runtime backend descriptor (Python or compiled Rust PyO3)."""
        return self._backend

    def get_config(self) -> ProcessingServiceConfig:
        """Load or return cached data-processing service configuration."""
        if self._cfg is None:
            self._cfg = load_processing_config(self._config_path)
        return self._cfg

    # --- PricingKernelPort implementation ---

    def price(
        self,
        forward: npt.ArrayLike,
        strike: npt.ArrayLike,
        time_to_expiry_years: npt.ArrayLike,
        risk_free_rate: npt.ArrayLike,
        vol: npt.ArrayLike,
        is_call: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        """Compute vectorized Black-76 option prices via the configured backend."""
        res = self._backend.price_fn(
            forward,
            strike,
            time_to_expiry_years,
            risk_free_rate,
            vol,
            is_call,
        )
        return np.asarray(res, dtype=np.float64)

    def greeks(
        self,
        forward: npt.ArrayLike,
        strike: npt.ArrayLike,
        time_to_expiry_years: npt.ArrayLike,
        risk_free_rate: npt.ArrayLike,
        vol: npt.ArrayLike,
        is_call: npt.ArrayLike,
        *,
        calendar_days_per_year: int = 365,
    ) -> Black76Greeks:
        """Compute vectorized Black-76 option Greeks via the configured backend."""
        res = self._backend.greeks_fn(
            forward,
            strike,
            time_to_expiry_years,
            risk_free_rate,
            vol,
            is_call,
            calendar_days_per_year=calendar_days_per_year,
        )
        if not isinstance(res, Black76Greeks):
            raise TypeError(f"Expected Black76Greeks from backend, got {type(res)}.")
        return res

    def implied_volatility_from_config(
        self,
        market_price: npt.ArrayLike,
        forward: npt.ArrayLike,
        strike: npt.ArrayLike,
        time_to_expiry_years: npt.ArrayLike,
        is_call: npt.ArrayLike,
        pricing_config: PricingConfig,
    ) -> npt.NDArray[np.float64]:
        """Invert Black-76 option prices to implied volatilities via configured tolerances."""
        res = self._backend.implied_vol_fn(
            market_price=market_price,
            forward=forward,
            strike=strike,
            time_to_expiry_years=time_to_expiry_years,
            risk_free_rate=pricing_config.risk_free_rate,
            is_call=is_call,
            initial_guess=pricing_config.iv_solver_initial_guess,
            tol=pricing_config.iv_solver_tol,
            max_newton_iter=pricing_config.iv_solver_max_newton_iter,
            min_vol=pricing_config.iv_solver_min_vol,
            max_vol=pricing_config.iv_solver_max_vol,
        )
        return np.asarray(res, dtype=np.float64)

    # --- Feature engineering endpoints ---

    def enrich_chain(
        self,
        eod_chain_df: pl.DataFrame,
        strategy_config: StrategyConfig,
        *,
        price_source: Literal["close", "settle_price", "mid"] = "close",
    ) -> pl.DataFrame:
        """Enrich raw EOD derivative bars with Black-76 forward, IV, and Greeks."""
        return enrich_chain_with_black76(
            eod_chain_df,
            strategy_config,
            price_source=price_source,
        )

    def build_daily_features(
        self,
        enriched_chain_df: pl.DataFrame,
        strategy_config: StrategyConfig,
        *,
        price_source: Literal["close", "settle_price", "mid"] = "close",
        filter_config: LiquidityFilterConfig | None = None,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Compute strictly causal daily features and per-day data-quality diagnostics."""
        cfg = self.get_config()
        eff_filter = filter_config or cfg.liquidity_filter.to_dataclass()
        return build_daily_features_with_report(
            enriched_chain_df,
            strategy_config,
            min_iv_rank_history_days=cfg.min_iv_rank_history_days,
            price_source=price_source,
            filter_config=eff_filter,
            target_cm_days=cfg.constant_maturity_days,
            max_expected_calendar_gap_days=cfg.max_calendar_gap_days,
        )

    def process_kotak_v2(
        self,
        source_path: Path,
        output_dir: Path,
        *,
        ofi_levels: int = 3,
        atm_max_distance_pts: float = 75.0,
    ) -> KotakV2ProcessingOutput:
        """Process a Kotak Neo schema=v2 tick Parquet into Silver 5-min bars & RV/IV summary."""
        return process_kotak_v2_day(
            source_path,
            output_dir,
            ofi_levels=ofi_levels,
            atm_max_distance_pts=atm_max_distance_pts,
        )
