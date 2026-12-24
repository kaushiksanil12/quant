"""Pure array performance, drawdown, trade-statistics, and exposure metrics.

Reports both gross (pre-cost, pre-slippage) and net (post-cost, post-slippage) results.

Hot-path note:
    Every function operates strictly over 1D NumPy arrays and Python numeric scalars
    with no pandas or global state, ready for direct Rust/C++20 porting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

_ZERO_EPS: float = 1e-15


@dataclass(frozen=True, slots=True)
class TradeMetrics:
    """Closed-trade distribution summary."""

    num_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    avg_win_inr: float
    avg_loss_inr: float
    expectancy_inr: float


@dataclass(frozen=True, slots=True)
class ExposureMetrics:
    """Capital and margin utilization exposure statistics across the backtest window."""

    time_in_market_pct: float
    avg_margin_utilization_pct: float
    avg_active_margin_utilization_pct: float
    max_margin_utilization_pct: float
    avg_required_margin_inr: float = 0.0
    avg_active_required_margin_inr: float = 0.0


@dataclass(frozen=True, slots=True)
class PerformanceMetricsSet:
    """Complete risk/return and trade statistics for either GROSS or NET equity."""

    scope: str
    starting_capital_inr: float
    ending_equity_inr: float
    total_pnl_inr: float
    total_return_pct: float
    cagr_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    max_drawdown_duration_days: int
    calmar_ratio: float
    trade_metrics: TradeMetrics
    excess_sharpe_ratio: float = 0.0
    excess_cagr_pct: float = 0.0
    excess_risk_free_rate_annual: float = 0.0
    collateralized_total_return_pct: float = 0.0
    collateralized_cagr_pct: float = 0.0
    return_on_avg_active_margin_pct: float = 0.0
    ann_return_on_avg_active_margin_pct: float = 0.0
    ann_return_on_avg_margin_pct: float = 0.0


@dataclass(frozen=True, slots=True)
class BacktestMetricsSummary:
    """Paired Gross vs Net performance summary with exposure and total transaction costs."""

    gross: PerformanceMetricsSet
    net: PerformanceMetricsSet
    exposure: ExposureMetrics
    total_explicit_charges_inr: float
    total_slippage_inr: float
    total_costs_with_slippage_inr: float
    num_trading_days: int


def compute_sharpe_ratio_pure(
    returns: npt.ArrayLike,
    *,
    risk_free_rate_annual: float = 0.0,
    trading_days_per_year: int = 252,
) -> float:
    """Annualized Sharpe ratio from periodic simple returns.

    Returns ``0.0`` when excess mean is zero (e.g. a flat equity curve) and
    ``copysign(inf, mean_excess)`` when volatility is identically zero for a non-zero
    constant return series.
    """
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1D, got shape {r.shape}.")
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0

    rf_daily = risk_free_rate_annual / float(trading_days_per_year)
    excess = r - rf_daily
    mean_excess = float(np.mean(excess))
    if abs(mean_excess) <= _ZERO_EPS:
        return 0.0
    if excess.size < 2:
        return math.copysign(float("inf"), mean_excess)

    std_excess = float(np.std(excess, ddof=1))
    if std_excess <= _ZERO_EPS:
        return math.copysign(float("inf"), mean_excess)

    return float(math.sqrt(float(trading_days_per_year)) * mean_excess / std_excess)


def compute_sortino_ratio_pure(
    returns: npt.ArrayLike,
    *,
    mar_annual: float = 0.0,
    trading_days_per_year: int = 252,
) -> float:
    """Annualized Sortino ratio using downside deviation below ``mar_annual``."""
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1D, got shape {r.shape}.")
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0

    mar_daily = mar_annual / float(trading_days_per_year)
    excess = r - mar_daily
    mean_excess = float(np.mean(excess))
    if abs(mean_excess) <= _ZERO_EPS:
        return 0.0

    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside * downside)))
    if downside_dev <= _ZERO_EPS:
        return math.copysign(float("inf"), mean_excess)

    return float(math.sqrt(float(trading_days_per_year)) * mean_excess / downside_dev)


def compute_max_drawdown_pure(
    equity_with_initial: npt.ArrayLike,
) -> tuple[float, int, int, int]:
    """Compute maximum drawdown magnitude (fraction >= 0), peak/trough indices, and duration.

    Args:
        equity_with_initial: 1D equity series beginning with initial capital at index 0.

    Returns:
        ``(max_drawdown_fraction, peak_idx, trough_idx, max_duration_periods)``.
    """
    eq = np.asarray(equity_with_initial, dtype=np.float64)
    if eq.ndim != 1 or eq.size == 0:
        raise ValueError("equity_with_initial must be a non-empty 1D array.")
    if not np.all(np.isfinite(eq)):
        raise ValueError("equity_with_initial contains non-finite values.")
    if eq.size == 1:
        return 0.0, 0, 0, 0

    running_peak = np.maximum.accumulate(eq)
    safe_peak = np.where(running_peak > 0.0, running_peak, 1.0)
    dd_frac = np.where(running_peak > 0.0, (running_peak - eq) / safe_peak, 0.0)
    dd_frac = np.clip(dd_frac, 0.0, None)

    trough_idx = int(np.argmax(dd_frac))
    max_dd = float(dd_frac[trough_idx])
    peak_idx = int(np.argmax(eq[: trough_idx + 1])) if max_dd > 0.0 else 0

    max_duration = 0
    curr_duration = 0
    for val_dd in dd_frac[1:]:
        if val_dd > _ZERO_EPS:
            curr_duration += 1
            if curr_duration > max_duration:
                max_duration = curr_duration
        else:
            curr_duration = 0

    return max_dd, peak_idx, trough_idx, max_duration


def compute_cagr_pure(
    returns: npt.ArrayLike,
    *,
    trading_days_per_year: int = 252,
) -> float:
    """Compute compound annualized growth rate from periodic simple returns."""
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1D, got shape {r.shape}.")
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0

    growth_factors = 1.0 + r
    if np.any(growth_factors <= 0.0):
        return -1.0

    total_growth = float(np.prod(growth_factors))
    if abs(total_growth - 1.0) <= _ZERO_EPS:
        return 0.0

    return float(total_growth ** (float(trading_days_per_year) / float(r.size)) - 1.0)


def compute_calmar_ratio_pure(
    returns: npt.ArrayLike,
    equity_with_initial: npt.ArrayLike,
    *,
    trading_days_per_year: int = 252,
) -> float:
    """Compute Calmar ratio (CAGR / max drawdown magnitude)."""
    cagr = compute_cagr_pure(returns, trading_days_per_year=trading_days_per_year)
    max_dd, _, _, _ = compute_max_drawdown_pure(equity_with_initial)
    if max_dd <= _ZERO_EPS:
        if abs(cagr) <= _ZERO_EPS:
            return 0.0
        return math.copysign(float("inf"), cagr)
    return float(cagr / max_dd)


def compute_trade_metrics_pure(trade_pnls: npt.ArrayLike) -> TradeMetrics:
    """Compute win rate, profit factor, average win/loss, and expectancy over trade PnLs."""
    pnls = np.asarray(trade_pnls, dtype=np.float64)
    if pnls.ndim != 1:
        raise ValueError(f"trade_pnls must be 1D, got shape {pnls.shape}.")
    pnls = pnls[np.isfinite(pnls)]
    n = int(pnls.size)
    if n == 0:
        return TradeMetrics(
            num_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate=0.0,
            profit_factor=0.0,
            avg_win_inr=0.0,
            avg_loss_inr=0.0,
            expectancy_inr=0.0,
        )

    wins = pnls[pnls > _ZERO_EPS]
    losses = pnls[pnls < -_ZERO_EPS]
    gross_win = float(np.sum(wins))
    gross_loss = float(np.abs(np.sum(losses)))

    if gross_loss <= _ZERO_EPS:
        pf = float("inf") if gross_win > _ZERO_EPS else 0.0
    else:
        pf = float(gross_win / gross_loss)

    return TradeMetrics(
        num_trades=n,
        winning_trades=int(wins.size),
        losing_trades=int(losses.size),
        win_rate=float(wins.size) / float(n),
        profit_factor=pf,
        avg_win_inr=float(np.mean(wins)) if wins.size > 0 else 0.0,
        avg_loss_inr=float(np.mean(losses)) if losses.size > 0 else 0.0,
        expectancy_inr=float(np.mean(pnls)),
    )


def compute_exposure_metrics_pure(
    *,
    has_open_position_mask: npt.ArrayLike,
    required_margin_inr: npt.ArrayLike,
    equity_inr: npt.ArrayLike,
) -> ExposureMetrics:
    """Compute time-in-market and margin-utilization exposure statistics purely from arrays."""
    open_mask = np.asarray(has_open_position_mask, dtype=np.bool_)
    margin = np.asarray(required_margin_inr, dtype=np.float64)
    eq = np.asarray(equity_inr, dtype=np.float64)

    n = open_mask.shape[0]
    for name, arr in (
        ("has_open_position_mask", open_mask),
        ("required_margin_inr", margin),
        ("equity_inr", eq),
    ):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"{name} must be 1D with length {n}, got {arr.shape}.")

    if n == 0:
        return ExposureMetrics(0.0, 0.0, 0.0, 0.0)

    util = np.where(
        eq > 0.0,
        margin / np.maximum(eq, 1.0),
        np.where(margin > 0.0, 1.0, 0.0),
    )
    active_util = util[open_mask]
    return ExposureMetrics(
        time_in_market_pct=float(np.mean(open_mask.astype(np.float64))) * 100.0,
        avg_margin_utilization_pct=float(np.mean(util)) * 100.0,
        avg_active_margin_utilization_pct=(
            float(np.mean(active_util)) * 100.0 if active_util.size > 0 else 0.0
        ),
        max_margin_utilization_pct=float(np.max(util)) * 100.0,
        avg_required_margin_inr=float(np.mean(margin)),
        avg_active_required_margin_inr=(
            float(np.mean(margin[open_mask])) if np.any(open_mask) else 0.0
        ),
    )


def compute_metrics_for_series_pure(
    *,
    scope: str,
    starting_capital_inr: float,
    daily_pnl_inr: npt.ArrayLike,
    trade_pnls_inr: npt.ArrayLike,
    risk_free_rate_annual: float = 0.0,
    excess_risk_free_rate_annual: float | None = None,
    required_margin_series_inr: npt.ArrayLike | None = None,
    avg_required_margin_inr: float = 0.0,
    avg_active_required_margin_inr: float = 0.0,
    active_days_count: int = 0,
    trading_days_per_year: int = 252,
) -> PerformanceMetricsSet:
    """Compute a full ``PerformanceMetricsSet`` from daily PnL and closed-trade PnLs."""
    if starting_capital_inr <= 0.0:
        raise ValueError("starting_capital_inr must be positive.")

    pnl = np.asarray(daily_pnl_inr, dtype=np.float64)
    if pnl.ndim != 1:
        raise ValueError(f"daily_pnl_inr must be 1D, got shape {pnl.shape}.")

    eq_daily = starting_capital_inr + np.cumsum(pnl)
    eq_with_init = np.concatenate([np.array([starting_capital_inr], dtype=np.float64), eq_daily])
    prev_eq = eq_with_init[:-1]
    safe_prev_eq = np.where(prev_eq > _ZERO_EPS, prev_eq, 1.0)
    returns = np.where(prev_eq > _ZERO_EPS, pnl / safe_prev_eq, 0.0)

    ending_eq = float(eq_with_init[-1])
    total_pnl = float(ending_eq - starting_capital_inr)
    total_return_pct = (total_pnl / starting_capital_inr) * 100.0
    cagr = compute_cagr_pure(returns, trading_days_per_year=trading_days_per_year)
    ann_vol = (
        float(np.std(returns, ddof=1) * math.sqrt(float(trading_days_per_year)))
        if returns.size >= 2
        else 0.0
    )
    sharpe = compute_sharpe_ratio_pure(
        returns,
        risk_free_rate_annual=risk_free_rate_annual,
        trading_days_per_year=trading_days_per_year,
    )
    eff_excess_rf = (
        excess_risk_free_rate_annual
        if excess_risk_free_rate_annual is not None
        else risk_free_rate_annual
    )
    daily_rf = eff_excess_rf / float(trading_days_per_year)
    if required_margin_series_inr is not None:
        margin_arr = np.asarray(required_margin_series_inr, dtype=np.float64)
        if margin_arr.shape != pnl.shape:
            raise ValueError(
                f"required_margin_series_inr shape {margin_arr.shape} must match {pnl.shape}."
            )
        blocked_cash = np.minimum(np.maximum(prev_eq, 0.0), np.maximum(margin_arr, 0.0))
        idle_cash = np.maximum(0.0, prev_eq - blocked_cash)
    else:
        blocked_cash = np.zeros_like(prev_eq)
        idle_cash = np.maximum(0.0, prev_eq)

    # Unencumbered cash earns risk-free T-bill yield; only active margin pays opportunity cost.
    excess_returns = np.where(
        prev_eq > _ZERO_EPS,
        (pnl - blocked_cash * daily_rf) / safe_prev_eq,
        0.0,
    )
    collateralized_returns = np.where(
        prev_eq > _ZERO_EPS,
        (pnl + idle_cash * daily_rf) / safe_prev_eq,
        0.0,
    )
    excess_sharpe = compute_sharpe_ratio_pure(
        excess_returns,
        risk_free_rate_annual=0.0,
        trading_days_per_year=trading_days_per_year,
    )
    excess_cagr = compute_cagr_pure(excess_returns, trading_days_per_year=trading_days_per_year)
    collat_cagr = compute_cagr_pure(
        collateralized_returns, trading_days_per_year=trading_days_per_year
    )
    collat_total_ret = (
        (float(np.prod(1.0 + collateralized_returns)) - 1.0) * 100.0
        if collateralized_returns.size > 0
        else 0.0
    )
    sortino = compute_sortino_ratio_pure(
        returns,
        mar_annual=risk_free_rate_annual,
        trading_days_per_year=trading_days_per_year,
    )
    max_dd, _, _, dd_dur = compute_max_drawdown_pure(eq_with_init)
    calmar = compute_calmar_ratio_pure(
        returns,
        eq_with_init,
        trading_days_per_year=trading_days_per_year,
    )
    trade_stats = compute_trade_metrics_pure(trade_pnls_inr)

    n_total_days = max(int(pnl.size), 1)
    rom_active = (
        (total_pnl / avg_active_required_margin_inr) * 100.0
        if avg_active_required_margin_inr > _ZERO_EPS
        else 0.0
    )
    ann_rom_active = (
        (
            total_pnl
            * (float(trading_days_per_year) / float(max(active_days_count, 1)))
            / avg_active_required_margin_inr
        )
        * 100.0
        if avg_active_required_margin_inr > _ZERO_EPS and active_days_count > 0
        else 0.0
    )
    ann_rom_all = (
        (total_pnl * (float(trading_days_per_year) / float(n_total_days)) / avg_required_margin_inr)
        * 100.0
        if avg_required_margin_inr > _ZERO_EPS
        else 0.0
    )

    return PerformanceMetricsSet(
        scope=scope,
        starting_capital_inr=starting_capital_inr,
        ending_equity_inr=ending_eq,
        total_pnl_inr=total_pnl,
        total_return_pct=total_return_pct,
        cagr_pct=cagr * 100.0,
        annualized_vol_pct=ann_vol * 100.0,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown_pct=max_dd * 100.0,
        max_drawdown_duration_days=dd_dur,
        calmar_ratio=calmar,
        trade_metrics=trade_stats,
        excess_sharpe_ratio=excess_sharpe,
        excess_cagr_pct=excess_cagr * 100.0,
        excess_risk_free_rate_annual=eff_excess_rf,
        collateralized_total_return_pct=collat_total_ret,
        collateralized_cagr_pct=collat_cagr * 100.0,
        return_on_avg_active_margin_pct=rom_active,
        ann_return_on_avg_active_margin_pct=ann_rom_active,
        ann_return_on_avg_margin_pct=ann_rom_all,
    )


def evaluate_backtest_metrics_pure(
    *,
    starting_capital_inr: float,
    daily_gross_pnl_inr: npt.ArrayLike,
    daily_net_pnl_inr: npt.ArrayLike,
    daily_explicit_charges_inr: npt.ArrayLike,
    daily_slippage_inr: npt.ArrayLike,
    has_open_position_mask: npt.ArrayLike,
    required_margin_inr: npt.ArrayLike,
    trade_gross_pnls_inr: npt.ArrayLike,
    trade_net_pnls_inr: npt.ArrayLike,
    risk_free_rate_annual: float = 0.0,
    excess_risk_free_rate_annual: float | None = None,
    trading_days_per_year: int = 252,
) -> BacktestMetricsSummary:
    """Compute paired GROSS and NET backtest metrics over pure NumPy arrays."""
    gross_pnl = np.asarray(daily_gross_pnl_inr, dtype=np.float64)
    net_pnl = np.asarray(daily_net_pnl_inr, dtype=np.float64)
    charges = np.asarray(daily_explicit_charges_inr, dtype=np.float64)
    slip = np.asarray(daily_slippage_inr, dtype=np.float64)
    open_mask_arr = np.asarray(has_open_position_mask, dtype=np.bool_)
    active_days = int(np.sum(open_mask_arr))

    net_equity_daily = starting_capital_inr + np.cumsum(net_pnl)
    exposure = compute_exposure_metrics_pure(
        has_open_position_mask=open_mask_arr,
        required_margin_inr=required_margin_inr,
        equity_inr=net_equity_daily,
    )
    gross_set = compute_metrics_for_series_pure(
        scope="GROSS",
        starting_capital_inr=starting_capital_inr,
        daily_pnl_inr=gross_pnl,
        trade_pnls_inr=trade_gross_pnls_inr,
        risk_free_rate_annual=risk_free_rate_annual,
        excess_risk_free_rate_annual=excess_risk_free_rate_annual,
        required_margin_series_inr=required_margin_inr,
        avg_required_margin_inr=exposure.avg_required_margin_inr,
        avg_active_required_margin_inr=exposure.avg_active_required_margin_inr,
        active_days_count=active_days,
        trading_days_per_year=trading_days_per_year,
    )
    net_set = compute_metrics_for_series_pure(
        scope="NET",
        starting_capital_inr=starting_capital_inr,
        daily_pnl_inr=net_pnl,
        trade_pnls_inr=trade_net_pnls_inr,
        risk_free_rate_annual=risk_free_rate_annual,
        excess_risk_free_rate_annual=excess_risk_free_rate_annual,
        required_margin_series_inr=required_margin_inr,
        avg_required_margin_inr=exposure.avg_required_margin_inr,
        avg_active_required_margin_inr=exposure.avg_active_required_margin_inr,
        active_days_count=active_days,
        trading_days_per_year=trading_days_per_year,
    )

    total_charges = float(np.sum(charges))
    total_slip = float(np.sum(slip))
    return BacktestMetricsSummary(
        gross=gross_set,
        net=net_set,
        exposure=exposure,
        total_explicit_charges_inr=total_charges,
        total_slippage_inr=total_slip,
        total_costs_with_slippage_inr=total_charges + total_slip,
        num_trading_days=int(net_pnl.size),
    )


def metrics_summary_to_polars(summary: BacktestMetricsSummary) -> pl.DataFrame:
    """Convert ``BacktestMetricsSummary`` into a structured Polars DataFrame for Parquet."""
    rows: list[dict[str, object]] = []
    for m_set in (summary.gross, summary.net):
        tm = m_set.trade_metrics
        rows.append(
            {
                "scope": m_set.scope,
                "num_trading_days": summary.num_trading_days,
                "starting_capital_inr": m_set.starting_capital_inr,
                "ending_equity_inr": m_set.ending_equity_inr,
                "total_pnl_inr": m_set.total_pnl_inr,
                "total_return_pct": m_set.total_return_pct,
                "cagr_pct": m_set.cagr_pct,
                "annualized_vol_pct": m_set.annualized_vol_pct,
                "sharpe_ratio": m_set.sharpe_ratio,
                "excess_sharpe_ratio": m_set.excess_sharpe_ratio,
                "excess_cagr_pct": m_set.excess_cagr_pct,
                "excess_risk_free_rate_annual": m_set.excess_risk_free_rate_annual,
                "collateralized_total_return_pct": m_set.collateralized_total_return_pct,
                "collateralized_cagr_pct": m_set.collateralized_cagr_pct,
                "return_on_avg_active_margin_pct": m_set.return_on_avg_active_margin_pct,
                "ann_return_on_avg_active_margin_pct": m_set.ann_return_on_avg_active_margin_pct,
                "ann_return_on_avg_margin_pct": m_set.ann_return_on_avg_margin_pct,
                "sortino_ratio": m_set.sortino_ratio,
                "max_drawdown_pct": m_set.max_drawdown_pct,
                "max_drawdown_duration_days": m_set.max_drawdown_duration_days,
                "calmar_ratio": m_set.calmar_ratio,
                "num_trades": tm.num_trades,
                "winning_trades": tm.winning_trades,
                "losing_trades": tm.losing_trades,
                "win_rate_pct": tm.win_rate * 100.0,
                "profit_factor": tm.profit_factor,
                "avg_win_inr": tm.avg_win_inr,
                "avg_loss_inr": tm.avg_loss_inr,
                "expectancy_inr": tm.expectancy_inr,
                "time_in_market_pct": summary.exposure.time_in_market_pct,
                "avg_margin_utilization_pct": summary.exposure.avg_margin_utilization_pct,
                "avg_active_margin_utilization_pct": (
                    summary.exposure.avg_active_margin_utilization_pct
                ),
                "max_margin_utilization_pct": summary.exposure.max_margin_utilization_pct,
                "total_explicit_charges_inr": (
                    0.0 if m_set.scope == "GROSS" else summary.total_explicit_charges_inr
                ),
                "total_slippage_inr": (
                    0.0 if m_set.scope == "GROSS" else summary.total_slippage_inr
                ),
                "total_costs_with_slippage_inr": (
                    0.0 if m_set.scope == "GROSS" else summary.total_costs_with_slippage_inr
                ),
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            "scope": pl.String(),
            "num_trading_days": pl.Int64(),
            "starting_capital_inr": pl.Float64(),
            "ending_equity_inr": pl.Float64(),
            "total_pnl_inr": pl.Float64(),
            "total_return_pct": pl.Float64(),
            "cagr_pct": pl.Float64(),
            "annualized_vol_pct": pl.Float64(),
            "sharpe_ratio": pl.Float64(),
            "excess_sharpe_ratio": pl.Float64(),
            "excess_cagr_pct": pl.Float64(),
            "excess_risk_free_rate_annual": pl.Float64(),
            "collateralized_total_return_pct": pl.Float64(),
            "collateralized_cagr_pct": pl.Float64(),
            "return_on_avg_active_margin_pct": pl.Float64(),
            "ann_return_on_avg_active_margin_pct": pl.Float64(),
            "ann_return_on_avg_margin_pct": pl.Float64(),
            "sortino_ratio": pl.Float64(),
            "max_drawdown_pct": pl.Float64(),
            "max_drawdown_duration_days": pl.Int64(),
            "calmar_ratio": pl.Float64(),
            "num_trades": pl.Int64(),
            "winning_trades": pl.Int64(),
            "losing_trades": pl.Int64(),
            "win_rate_pct": pl.Float64(),
            "profit_factor": pl.Float64(),
            "avg_win_inr": pl.Float64(),
            "avg_loss_inr": pl.Float64(),
            "expectancy_inr": pl.Float64(),
            "time_in_market_pct": pl.Float64(),
            "avg_margin_utilization_pct": pl.Float64(),
            "avg_active_margin_utilization_pct": pl.Float64(),
            "max_margin_utilization_pct": pl.Float64(),
            "total_explicit_charges_inr": pl.Float64(),
            "total_slippage_inr": pl.Float64(),
            "total_costs_with_slippage_inr": pl.Float64(),
        },
    )
