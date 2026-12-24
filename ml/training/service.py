"""Loosely coupled microservice facade implementing ``VolatilityForecasterPort``."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.models import ModelConfigBundle, StrategyConfig
from core.contracts.rust_abi import BackendPreference
from ml.training.config import (
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_STRATEGY_CONFIG_PATH,
    load_model_config,
    load_strategy_config,
)
from ml.training.evaluate import WalkForwardEvaluationOutput, run_purged_walk_forward_rv
from ml.training.har_rv import HarRvConfig
from ml.training.realized_vol import (
    RvEstimatorKind,
    extract_near_futures_ohlc,
    select_daily_rv_estimator,
)
from ml.training.rust_bridge import ModelsBackend, resolve_models_backend
from ml.training.walk_forward import PurgedWalkForwardConfig


class ForecastModelService:
    """Stateless forecasting microservice owning RV estimators, HAR-RV, & walk-forward."""

    def __init__(
        self,
        *,
        model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH,
        strategy_config_path: Path = DEFAULT_STRATEGY_CONFIG_PATH,
        backend_mode: BackendPreference | None = None,
    ) -> None:
        self._model_config_path = Path(model_config_path)
        self._strategy_config_path = Path(strategy_config_path)
        self._backend: ModelsBackend = resolve_models_backend(backend_mode)
        self._model_cfg: ModelConfigBundle | None = None
        self._strategy_cfg: StrategyConfig | None = None

    @property
    def backend(self) -> ModelsBackend:
        """Return active runtime backend descriptor (Python or compiled Rust PyO3)."""
        return self._backend

    def get_model_config(self) -> ModelConfigBundle:
        """Load or return cached model microservice configuration."""
        if self._model_cfg is None:
            self._model_cfg = load_model_config(self._model_config_path)
        return self._model_cfg

    def get_strategy_config(self) -> StrategyConfig:
        """Load or return cached strategy configuration."""
        if self._strategy_cfg is None:
            self._strategy_cfg = load_strategy_config(self._strategy_config_path)
        return self._strategy_cfg

    def compute_daily_rv_from_chain(
        self,
        raw_chain: pl.DataFrame,
        *,
        estimator: RvEstimatorKind | None = None,
        trading_days_per_year: int = 252,
    ) -> tuple[list[date], npt.NDArray[np.float64]]:
        """Extract near futures OHLC series and compute annualized daily RV."""
        cfg = self.get_model_config()
        eff_est = estimator or RvEstimatorKind(cfg.rv_estimator)
        fut_ohlc = extract_near_futures_ohlc(raw_chain)
        dates = [d for d in fut_ohlc.get_column("trade_date").to_list() if isinstance(d, date)]
        daily_rv = select_daily_rv_estimator(
            open_px=fut_ohlc.get_column("open").to_numpy(),
            high_px=fut_ohlc.get_column("high").to_numpy(),
            low_px=fut_ohlc.get_column("low").to_numpy(),
            close_px=fut_ohlc.get_column("close").to_numpy(),
            prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
            estimator=eff_est,
            trading_days_per_year=trading_days_per_year,
        )
        return dates, daily_rv

    def evaluate_walk_forward(
        self,
        *,
        dates: Sequence[date],
        daily_rv: npt.NDArray[np.float64],
        strategy_config: StrategyConfig | None = None,
        horizon_days: int | None = None,
        primary_model: Literal["har_rv", "naive", "ewma"] | None = None,
        expanding_window: bool | None = None,
        fit_in_log_space: bool | None = None,
        allow_partial_final_test: bool | None = None,
    ) -> WalkForwardEvaluationOutput:
        """Run purged & embargoed walk-forward RV forecasting without future leakage."""
        mcfg = self.get_model_config()
        eff_h = horizon_days if horizon_days is not None else mcfg.horizon_days
        eff_model: Literal["har_rv", "naive", "ewma"] = (
            primary_model if primary_model is not None else mcfg.primary_model
        )
        eff_expanding = (
            expanding_window if expanding_window is not None else mcfg.expanding_window
        )
        eff_log = (
            fit_in_log_space if fit_in_log_space is not None else mcfg.fit_in_log_space
        )
        eff_partial = (
            allow_partial_final_test
            if allow_partial_final_test is not None
            else mcfg.allow_partial_final_test
        )
        if strategy_config is not None:
            wf_cfg = PurgedWalkForwardConfig.from_strategy_config(
                strategy_config,
                horizon_days=eff_h,
                expanding=eff_expanding,
            )
        else:
            wf_cfg = PurgedWalkForwardConfig(
                train_window_days=mcfg.walk_forward.train_window_days,
                test_window_days=mcfg.walk_forward.test_window_days,
                step_days=mcfg.walk_forward.step_days,
                horizon_days=eff_h,
                purge_days=eff_h,
                embargo_days=eff_h,
                expanding=eff_expanding,
            )
        har_cfg = HarRvConfig(
            weekly_lag=mcfg.weekly_lag,
            monthly_lag=mcfg.monthly_lag,
            horizon_days=eff_h,
            ridge_alpha=mcfg.ridge_alpha,
            fit_in_log_space=eff_log,
            min_forecast_vol=mcfg.min_forecast_vol,
        )
        return run_purged_walk_forward_rv(
            dates=dates,
            daily_rv=daily_rv,
            wf_config=wf_cfg,
            har_config=har_cfg,
            primary_model=eff_model,
            allow_partial_final_test=eff_partial,
        )

    def forecast_walk_forward(
        self,
        *,
        dates: Sequence[date],
        daily_rv: npt.NDArray[np.float64],
    ) -> pl.DataFrame:
        """Produce standardized OOS walk-forward ``(date, rv_forecast, fold_id)`` DataFrame."""
        out = self.evaluate_walk_forward(dates=dates, daily_rv=daily_rv)
        return out.oos_forecast_table
