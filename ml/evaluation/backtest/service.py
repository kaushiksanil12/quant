"""Loosely coupled microservice facade for portfolio simulation, costs, margin, & analytics."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import polars as pl

from core.contracts.execution import CostConfig, CostScheduleVersion
from core.contracts.models import StrategyConfig
from core.contracts.processing import PricingKernelPort
from core.contracts.rust_abi import BackendPreference
from ml.evaluation.backtest.analytics.statistics import (
    ParameterStabilityReport,
    run_parameter_sensitivity_grid,
)
from ml.evaluation.backtest.analytics.stress import (
    DEFAULT_STRADDLE_STRESS_SCENARIOS,
    StressScenarioResult,
    StressScenarioSpec,
    evaluate_open_straddle_stress_scenarios,
    run_cost_sensitivity_sweep,
)
from ml.evaluation.backtest.config import (
    DEFAULT_COSTS_CONFIG_PATH,
    load_cost_config,
    resolve_cost_schedule,
)
from ml.evaluation.backtest.engine import (
    BacktestResult,
    BacktestRunConfig,
    FillProvider,
    run_eod_backtest,
)
from ml.evaluation.backtest.rust_bridge import BacktestBackend, resolve_backtest_backend


class BacktestService:
    """Stateless execution, risk, cost, and analytics microservice parameterized by ports."""

    def __init__(
        self,
        *,
        pricing_kernel: PricingKernelPort,
        costs_config_path: Path = DEFAULT_COSTS_CONFIG_PATH,
        backend_mode: BackendPreference | None = None,
    ) -> None:
        self._pricing_kernel = pricing_kernel
        self._costs_config_path = Path(costs_config_path)
        self._backend: BacktestBackend = resolve_backtest_backend(backend_mode)
        self._cost_cfg: CostConfig | None = None

    @property
    def backend(self) -> BacktestBackend:
        """Return active runtime backend descriptor (Python reference or native Rust PyO3)."""
        return self._backend

    @property
    def pricing_kernel(self) -> PricingKernelPort:
        """Return the injected ``PricingKernelPort`` implementation."""
        return self._pricing_kernel

    def get_cost_config(self, *, warn_on_placeholder: bool = True) -> CostConfig:
        """Load or return cached transaction cost configuration."""
        if self._cost_cfg is None:
            self._cost_cfg = load_cost_config(
                self._costs_config_path,
                warn_on_placeholder=warn_on_placeholder,
            )
        return self._cost_cfg

    def resolve_cost_schedule(self, as_of_date: date) -> CostScheduleVersion:
        """Resolve versioned statutory/broker cost schedule active on ``as_of_date``."""
        return resolve_cost_schedule(self.get_cost_config(), as_of_date)

    def run_backtest(
        self,
        *,
        chain_df: pl.DataFrame,
        daily_features_df: pl.DataFrame,
        oos_forecasts_df: pl.DataFrame,
        strategy_config: StrategyConfig,
        cost_config: CostConfig | None = None,
        run_config: BacktestRunConfig | None = None,
        quality_report_df: pl.DataFrame | None = None,
        fill_provider: FillProvider | None = None,
        is_synthetic_data: bool = False,
    ) -> BacktestResult:
        """Run the deterministic EOD backtest using the injected pricing kernel."""
        eff_costs = (
            cost_config
            if cost_config is not None
            else self.get_cost_config(warn_on_placeholder=False)
        )
        return run_eod_backtest(
            chain_df=chain_df,
            daily_features_df=daily_features_df,
            oos_forecasts_df=oos_forecasts_df,
            strategy_config=strategy_config,
            cost_config=eff_costs,
            pricing_kernel=self._pricing_kernel,
            run_config=run_config,
            quality_report_df=quality_report_df,
            fill_provider=fill_provider,
            is_synthetic_data=is_synthetic_data,
        )

    def evaluate_stress(
        self,
        *,
        strategy_config: StrategyConfig,
        as_of_date: date,
        spot_price: float = 24000.0,
        strike_price: float = 24000.0,
        remaining_dte: int = 25,
        base_iv: float = 0.16,
        base_option_spread: float = 2.0,
        lots: int = 1,
        lot_size: int | None = None,
        hedge_signed_lots: int = 0,
        portfolio_capital_inr: float | None = None,
        scenarios: Sequence[StressScenarioSpec] = DEFAULT_STRADDLE_STRESS_SCENARIOS,
        cost_config: CostConfig | None = None,
    ) -> tuple[list[StressScenarioResult], pl.DataFrame]:
        """Run gap/vol/liquidity stress replay using the injected pricing kernel."""
        eff_costs = (
            cost_config
            if cost_config is not None
            else self.get_cost_config(warn_on_placeholder=False)
        )
        return evaluate_open_straddle_stress_scenarios(
            strategy_config=strategy_config,
            cost_config=eff_costs,
            as_of_date=as_of_date,
            pricing_kernel=self._pricing_kernel,
            spot_price=spot_price,
            strike_price=strike_price,
            remaining_dte=remaining_dte,
            base_iv=base_iv,
            base_option_spread=base_option_spread,
            lots=lots,
            lot_size=lot_size,
            hedge_signed_lots=hedge_signed_lots,
            portfolio_capital_inr=portfolio_capital_inr,
            scenarios=scenarios,
        )

    def run_cost_sweep(
        self,
        *,
        chain_df: pl.DataFrame,
        daily_features_df: pl.DataFrame,
        oos_forecasts_df: pl.DataFrame,
        strategy_config: StrategyConfig,
        base_cost_config: CostConfig | None = None,
        multipliers: Sequence[float] = (1.0, 1.5, 2.0),
        run_config: BacktestRunConfig | None = None,
        quality_report_df: pl.DataFrame | None = None,
        is_synthetic_data: bool = False,
    ) -> pl.DataFrame:
        """Run cost/slippage multiplier sweep cleanly."""
        eff_costs = (
            base_cost_config
            if base_cost_config is not None
            else self.get_cost_config(warn_on_placeholder=False)
        )
        return run_cost_sensitivity_sweep(
            chain_df=chain_df,
            daily_features_df=daily_features_df,
            oos_forecasts_df=oos_forecasts_df,
            strategy_config=strategy_config,
            base_cost_config=eff_costs,
            pricing_kernel=self._pricing_kernel,
            multipliers=multipliers,
            run_config=run_config,
            quality_report_df=quality_report_df,
            is_synthetic_data=is_synthetic_data,
        )

    def run_parameter_grid(
        self,
        *,
        chain_df: pl.DataFrame,
        daily_features_df: pl.DataFrame,
        oos_forecasts_df: pl.DataFrame,
        base_strategy_config: StrategyConfig,
        cost_config: CostConfig | None = None,
        iv_rank_thresholds: Sequence[float] = (50.0, 60.0, 70.0, 80.0),
        iv_rv_thresholds: Sequence[float] = (0.0, 0.01, 0.02, 0.04),
        stop_loss_multiples: Sequence[float] = (1.5, 2.0, 2.5),
        run_config: BacktestRunConfig | None = None,
        quality_report_df: pl.DataFrame | None = None,
        is_synthetic_data: bool = False,
    ) -> ParameterStabilityReport:
        """Run 3D strategy parameter sensitivity grid via the injected pricing kernel."""
        eff_costs = (
            cost_config
            if cost_config is not None
            else self.get_cost_config(warn_on_placeholder=False)
        )
        return run_parameter_sensitivity_grid(
            chain_df=chain_df,
            daily_features_df=daily_features_df,
            oos_forecasts_df=oos_forecasts_df,
            base_strategy_config=base_strategy_config,
            cost_config=eff_costs,
            pricing_kernel=self._pricing_kernel,
            iv_rank_thresholds=iv_rank_thresholds,
            iv_rv_thresholds=iv_rv_thresholds,
            stop_loss_multiples=stop_loss_multiples,
            run_config=run_config,
            quality_report_df=quality_report_df,
            is_synthetic_data=is_synthetic_data,
        )
