"""Stress replay scenarios (gaps, IV spikes, liquidity dry-up) and cost sensitivity sweeps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from core.contracts.execution import CostConfig, CostScheduleVersion, OrderSide
from core.contracts.market_data import InstrumentType
from core.contracts.models import StrategyConfig
from core.contracts.processing import PricingKernelPort
from ml.evaluation.backtest.config import resolve_cost_schedule
from ml.evaluation.backtest.engine import BacktestRunConfig, run_eod_backtest
from ml.evaluation.backtest.risk_costs.costs import ExecutionChannel, compute_fill_cost_pure
from ml.evaluation.backtest.risk_costs.margin import evaluate_position_margin_pure


@dataclass(frozen=True, slots=True)
class StressScenarioSpec:
    """Single deterministic market shock specification applied to an open short straddle."""

    scenario_name: str
    spot_shock_pct: float = 0.0
    iv_shock_abs: float = 0.0
    spread_multiplier: float = 1.0
    liquidity_multiplier: float = 1.0


@dataclass(frozen=True, slots=True)
class StressScenarioResult:
    """Loss and margin impact report for one stress replay scenario."""

    scenario_name: str
    portfolio_capital_inr: float
    spot_before: float
    spot_after: float
    iv_before: float
    iv_after: float
    spread_multiplier: float
    pre_shock_liability_inr: float
    post_shock_liability_inr: float
    mtm_pnl_inr: float
    liquidation_charges_inr: float
    liquidation_slippage_inr: float
    total_shock_pnl_inr: float
    loss_pct_of_capital: float
    post_shock_required_margin_inr: float
    post_shock_margin_approved: bool


DEFAULT_STRADDLE_STRESS_SCENARIOS: tuple[StressScenarioSpec, ...] = (
    StressScenarioSpec(scenario_name="GAP_-10PCT", spot_shock_pct=-0.10),
    StressScenarioSpec(scenario_name="GAP_-5PCT", spot_shock_pct=-0.05),
    StressScenarioSpec(scenario_name="GAP_+5PCT", spot_shock_pct=0.05),
    StressScenarioSpec(scenario_name="GAP_+10PCT", spot_shock_pct=0.10),
    StressScenarioSpec(scenario_name="VOL_SPIKE_+15VOL", iv_shock_abs=0.15),
    StressScenarioSpec(
        scenario_name="LIQUIDITY_DRY_UP_10X_SPREAD",
        spread_multiplier=10.0,
        liquidity_multiplier=0.20,
    ),
    StressScenarioSpec(
        scenario_name="TAIL_CRASH_-10PCT_VOL+15_ILLIQUID",
        spot_shock_pct=-0.10,
        iv_shock_abs=0.15,
        spread_multiplier=10.0,
        liquidity_multiplier=0.20,
    ),
)


def _scale_cost_schedule_version(
    schedule: CostScheduleVersion,
    *,
    fee_multiplier: float,
    slippage_multiplier: float,
    liquidity_multiplier: float = 1.0,
) -> CostScheduleVersion:
    """Scale statutory/broker fees and slippage multipliers without double-scaling GST rate."""
    if fee_multiplier < 0.0 or slippage_multiplier < 0.0 or liquidity_multiplier <= 0.0:
        raise ValueError("Multipliers must satisfy fee>=0, slippage>=0, liquidity>0.")

    def _scale_brokerage(b_dict: dict[str, object]) -> dict[str, object]:
        out = dict(b_dict)
        out["flat_per_order_inr"] = float(b_dict["flat_per_order_inr"]) * fee_multiplier  # type: ignore[arg-type]
        out["pct_of_turnover"] = float(b_dict["pct_of_turnover"]) * fee_multiplier  # type: ignore[arg-type]
        out["min_per_order_inr"] = float(b_dict["min_per_order_inr"]) * fee_multiplier  # type: ignore[arg-type]
        out["max_per_order_inr"] = float(b_dict["max_per_order_inr"]) * fee_multiplier  # type: ignore[arg-type]
        return out

    def _scale_slip(s_dict: dict[str, object]) -> dict[str, object]:
        out = dict(s_dict)
        out["spread_fraction"] = float(s_dict["spread_fraction"]) * slippage_multiplier  # type: ignore[arg-type]
        out["size_impact_coeff"] = float(s_dict["size_impact_coeff"]) * slippage_multiplier  # type: ignore[arg-type]
        out["min_slippage_ticks"] = float(s_dict["min_slippage_ticks"]) * slippage_multiplier  # type: ignore[arg-type]
        out["reference_liquidity_contracts"] = (
            float(s_dict["reference_liquidity_contracts"]) * liquidity_multiplier  # type: ignore[arg-type]
        )
        return out

    raw = schedule.model_dump(mode="python")
    for sec in ("options", "futures"):
        for key in list(raw[sec].keys()):
            if key == "brokerage":
                raw[sec][key] = _scale_brokerage(raw[sec][key])
            elif key == "slippage":
                raw[sec][key] = _scale_slip(raw[sec][key])
            else:
                raw[sec][key] = float(raw[sec][key]) * fee_multiplier
    return CostScheduleVersion.model_validate(raw)


def scale_cost_config(
    cost_config: CostConfig,
    *,
    fee_multiplier: float = 1.0,
    slippage_multiplier: float = 1.0,
) -> CostConfig:
    """Create a validated ``CostConfig`` with scaled fee and slippage rates across all versions."""
    scaled_versions = tuple(
        _scale_cost_schedule_version(
            ver,
            fee_multiplier=fee_multiplier,
            slippage_multiplier=slippage_multiplier,
        )
        for ver in cost_config.versions
    )
    return CostConfig(schema_version=cost_config.schema_version, versions=scaled_versions)


def evaluate_open_straddle_stress_scenarios(
    *,
    strategy_config: StrategyConfig,
    cost_config: CostConfig,
    as_of_date: date,
    pricing_kernel: PricingKernelPort,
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
) -> tuple[list[StressScenarioResult], pl.DataFrame]:
    """Compute mark-to-market loss, liquidation costs, and margin impact across shock scenarios."""
    if spot_price <= 0.0 or strike_price <= 0.0 or base_iv <= 0.0:
        raise ValueError("spot_price, strike_price, and base_iv must be positive.")
    if lots <= 0:
        raise ValueError("lots must be positive.")

    eff_lot_size = lot_size if lot_size is not None else strategy_config.universe.default_lot_size
    eff_cap = (
        portfolio_capital_inr
        if portfolio_capital_inr is not None
        else strategy_config.capital_margin.starting_capital_inr
    )
    units_opt = lots * eff_lot_size
    units_fut = hedge_signed_lots * eff_lot_size

    r = strategy_config.pricing.risk_free_rate
    q = strategy_config.pricing.dividend_yield
    t_years = float(max(remaining_dte, 1)) / float(strategy_config.pricing.calendar_days_per_year)
    carry = float(np.exp((r - q) * t_years))

    base_fwd = spot_price * carry
    base_ce = float(pricing_kernel.price(base_fwd, strike_price, t_years, r, base_iv, True).item())
    base_pe = float(pricing_kernel.price(base_fwd, strike_price, t_years, r, base_iv, False).item())
    pre_liability = float(units_opt * (base_ce + base_pe))

    base_sched = resolve_cost_schedule(cost_config, as_of_date)
    tick_size = strategy_config.universe.tick_size

    results: list[StressScenarioResult] = []
    rows: list[dict[str, object]] = []

    for spec in scenarios:
        spot_after = spot_price * (1.0 + spec.spot_shock_pct)
        iv_after = max(strategy_config.pricing.iv_solver_min_vol, base_iv + spec.iv_shock_abs)
        fwd_after = spot_after * carry

        ce_after = float(
            pricing_kernel.price(fwd_after, strike_price, t_years, r, iv_after, True).item()
        )
        pe_after = float(
            pricing_kernel.price(fwd_after, strike_price, t_years, r, iv_after, False).item()
        )
        post_liability = float(units_opt * (ce_after + pe_after))

        hedge_mtm_pnl = float(units_fut * (fwd_after - base_fwd))
        mtm_pnl = float((pre_liability - post_liability) + hedge_mtm_pnl)

        scaled_sched = _scale_cost_schedule_version(
            base_sched,
            fee_multiplier=1.0,
            slippage_multiplier=1.0,
            liquidity_multiplier=spec.liquidity_multiplier,
        )
        shocked_spread = base_option_spread * spec.spread_multiplier

        ce_exit = compute_fill_cost_pure(
            contract_symbol="STRESS_CE",
            instrument_type=InstrumentType.OPTIDX,
            side=OrderSide.BUY,
            trade_date=as_of_date,
            quantity_lots=lots,
            lot_size=eff_lot_size,
            reference_price=ce_after,
            bid_ask_spread=shocked_spread,
            tick_size=tick_size,
            schedule=scaled_sched,
            execution_channel=ExecutionChannel.MARKET_ORDER,
        )
        pe_exit = compute_fill_cost_pure(
            contract_symbol="STRESS_PE",
            instrument_type=InstrumentType.OPTIDX,
            side=OrderSide.BUY,
            trade_date=as_of_date,
            quantity_lots=lots,
            lot_size=eff_lot_size,
            reference_price=pe_after,
            bid_ask_spread=shocked_spread,
            tick_size=tick_size,
            schedule=scaled_sched,
            execution_channel=ExecutionChannel.MARKET_ORDER,
        )
        liq_charges = ce_exit.total_charges_inr + pe_exit.total_charges_inr
        liq_slip = ce_exit.slippage_inr + pe_exit.slippage_inr

        if hedge_signed_lots != 0:
            fut_side = OrderSide.SELL if hedge_signed_lots > 0 else OrderSide.BUY
            fut_exit = compute_fill_cost_pure(
                contract_symbol="STRESS_FUT",
                instrument_type=InstrumentType.FUTIDX,
                side=fut_side,
                trade_date=as_of_date,
                quantity_lots=abs(hedge_signed_lots),
                lot_size=eff_lot_size,
                reference_price=fwd_after,
                bid_ask_spread=4.0 * spec.spread_multiplier,
                tick_size=tick_size,
                schedule=scaled_sched,
                execution_channel=ExecutionChannel.MARKET_ORDER,
            )
            liq_charges += fut_exit.total_charges_inr
            liq_slip += fut_exit.slippage_inr

        total_shock_pnl = float(mtm_pnl - liq_charges - liq_slip)
        loss_pct = float((-total_shock_pnl / eff_cap) * 100.0)
        avail_after = max(0.0, eff_cap + mtm_pnl)
        margin_after = evaluate_position_margin_pure(
            option_signed_units=np.array([-float(units_opt), -float(units_opt)], dtype=np.float64),
            option_strikes=np.array([strike_price, strike_price], dtype=np.float64),
            option_is_call=np.array([True, False], dtype=np.bool_),
            option_expiry_ids=np.array([0, 0], dtype=np.int64),
            hedge_signed_units=units_fut,
            underlying_spot=spot_after,
            available_margin_inr=avail_after,
            margin_config=strategy_config.capital_margin,
        )

        rec = StressScenarioResult(
            scenario_name=spec.scenario_name,
            portfolio_capital_inr=float(eff_cap),
            spot_before=float(spot_price),
            spot_after=float(spot_after),
            iv_before=float(base_iv),
            iv_after=float(iv_after),
            spread_multiplier=float(spec.spread_multiplier),
            pre_shock_liability_inr=pre_liability,
            post_shock_liability_inr=post_liability,
            mtm_pnl_inr=mtm_pnl,
            liquidation_charges_inr=liq_charges,
            liquidation_slippage_inr=liq_slip,
            total_shock_pnl_inr=total_shock_pnl,
            loss_pct_of_capital=loss_pct,
            post_shock_required_margin_inr=margin_after.total_required_margin_inr,
            post_shock_margin_approved=margin_after.approved,
        )
        results.append(rec)
        rows.append(
            {
                "scenario_name": rec.scenario_name,
                "portfolio_capital_inr": rec.portfolio_capital_inr,
                "spot_before": rec.spot_before,
                "spot_after": rec.spot_after,
                "iv_before": rec.iv_before,
                "iv_after": rec.iv_after,
                "spread_multiplier": rec.spread_multiplier,
                "mtm_pnl_inr": rec.mtm_pnl_inr,
                "liquidation_charges_inr": rec.liquidation_charges_inr,
                "liquidation_slippage_inr": rec.liquidation_slippage_inr,
                "total_shock_pnl_inr": rec.total_shock_pnl_inr,
                "loss_pct_of_capital": rec.loss_pct_of_capital,
                "post_shock_required_margin_inr": rec.post_shock_required_margin_inr,
                "post_shock_margin_approved": rec.post_shock_margin_approved,
            }
        )

    df = pl.DataFrame(
        rows,
        schema={
            "scenario_name": pl.String(),
            "portfolio_capital_inr": pl.Float64(),
            "spot_before": pl.Float64(),
            "spot_after": pl.Float64(),
            "iv_before": pl.Float64(),
            "iv_after": pl.Float64(),
            "spread_multiplier": pl.Float64(),
            "mtm_pnl_inr": pl.Float64(),
            "liquidation_charges_inr": pl.Float64(),
            "liquidation_slippage_inr": pl.Float64(),
            "total_shock_pnl_inr": pl.Float64(),
            "loss_pct_of_capital": pl.Float64(),
            "post_shock_required_margin_inr": pl.Float64(),
            "post_shock_margin_approved": pl.Boolean(),
        },
    )
    return results, df


def run_cost_sensitivity_sweep(
    *,
    chain_df: pl.DataFrame,
    daily_features_df: pl.DataFrame,
    oos_forecasts_df: pl.DataFrame,
    strategy_config: StrategyConfig,
    base_cost_config: CostConfig,
    pricing_kernel: PricingKernelPort,
    multipliers: Sequence[float] = (1.0, 1.5, 2.0),
    run_config: BacktestRunConfig | None = None,
    quality_report_df: pl.DataFrame | None = None,
    is_synthetic_data: bool = False,
) -> pl.DataFrame:
    """Evaluate net performance and total costs across scaled fee/slippage multipliers."""
    rows: list[dict[str, object]] = []
    for mult in multipliers:
        scaled_cost = scale_cost_config(
            base_cost_config,
            fee_multiplier=float(mult),
            slippage_multiplier=float(mult),
        )
        res = run_eod_backtest(
            chain_df=chain_df,
            daily_features_df=daily_features_df,
            oos_forecasts_df=oos_forecasts_df,
            strategy_config=strategy_config,
            cost_config=scaled_cost,
            pricing_kernel=pricing_kernel,
            run_config=run_config,
            quality_report_df=quality_report_df,
            is_synthetic_data=is_synthetic_data,
        )
        rows.append(
            {
                "cost_multiplier": float(mult),
                "gross_total_pnl_inr": res.metrics.gross.total_pnl_inr,
                "explicit_charges_inr": res.metrics.total_explicit_charges_inr,
                "slippage_inr": res.metrics.total_slippage_inr,
                "total_costs_inr": res.metrics.total_costs_with_slippage_inr,
                "net_total_pnl_inr": res.metrics.net.total_pnl_inr,
                "net_return_pct": res.metrics.net.total_return_pct,
                "net_sharpe": res.metrics.net.sharpe_ratio,
                "net_max_drawdown_pct": res.metrics.net.max_drawdown_pct,
                "num_trades": res.metrics.net.trade_metrics.num_trades,
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            "cost_multiplier": pl.Float64(),
            "gross_total_pnl_inr": pl.Float64(),
            "explicit_charges_inr": pl.Float64(),
            "slippage_inr": pl.Float64(),
            "total_costs_inr": pl.Float64(),
            "net_total_pnl_inr": pl.Float64(),
            "net_return_pct": pl.Float64(),
            "net_sharpe": pl.Float64(),
            "net_max_drawdown_pct": pl.Float64(),
            "num_trades": pl.Int64(),
        },
    )
