"""Statistical validation: DSR, block bootstrap, Monte Carlo, and parameter grid analysis.

Hot-path functions (`compute_deflated_sharpe_ratio_pure`,
`block_bootstrap_sharpe_and_drawdown_pure`, `monte_carlo_trade_reshuffle_pure`, and
`evaluate_parameter_stability_pure`) operate strictly on pure 1D NumPy arrays or flat
tables with no pandas or global state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.special import ndtr, ndtri
from scipy.stats import kurtosis, skew

from core.contracts.execution import CostConfig
from core.contracts.models import StrategyConfig
from core.contracts.processing import PricingKernelPort
from ml.evaluation.backtest.analytics.metrics import (
    compute_max_drawdown_pure,
    compute_sharpe_ratio_pure,
)
from ml.evaluation.backtest.engine import BacktestRunConfig, run_eod_backtest

_EULER_MASCHERONI: float = 0.5772156649015329
_MIN_DSR_STD: float = 1e-12


@dataclass(frozen=True, slots=True)
class DeflatedSharpeResult:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio statistics."""

    observed_sharpe_annual: float
    observed_sharpe_periodic: float
    benchmark_sharpe_annual: float
    benchmark_sharpe_periodic: float
    deflated_sharpe_ratio: float
    z_score: float
    skewness: float
    kurtosis_pearson: float
    num_observations: int
    num_trials: int


@dataclass(frozen=True, slots=True)
class BlockBootstrapResult:
    """Circular block bootstrap confidence intervals for Sharpe ratio and max drawdown."""

    point_sharpe: float
    sharpe_ci_low: float
    sharpe_ci_high: float
    sharpe_std_err: float
    point_max_drawdown_pct: float
    max_dd_ci_low_pct: float
    max_dd_ci_high_pct: float
    max_dd_median_pct: float
    block_length: int
    n_bootstrap: int
    confidence_level: float


@dataclass(frozen=True, slots=True)
class MonteCarloTradeResult:
    """Trade-sequence reshuffling distribution for realized strategy drawdowns."""

    observed_max_drawdown_pct: float
    observed_max_drawdown_inr: float
    dd_pct_min: float
    dd_pct_p05: float
    dd_pct_p25: float
    dd_pct_p50: float
    dd_pct_p75: float
    dd_pct_p95: float
    dd_pct_p99: float
    dd_pct_max: float
    dd_inr_p50: float
    dd_inr_p95: float
    dd_inr_max: float
    num_trades: int
    n_simulations: int


@dataclass(frozen=True, slots=True)
class ParameterStabilityReport:
    """Parameter grid fragility summary checking whether optimal edge is isolated."""

    grid_table: pl.DataFrame
    best_iv_rank_threshold: float
    best_iv_rv_threshold: float
    best_stop_loss_multiple: float
    best_sharpe: float
    neighbor_mean_sharpe: float
    neighbor_min_sharpe: float
    positive_cell_fraction: float
    sharpe_drop_to_neighbors: float
    depends_on_narrow_cell: bool
    stability_summary: str
    heatmap_markdown: str


def compute_deflated_sharpe_ratio_pure(
    returns: npt.ArrayLike,
    *,
    num_trials: int,
    risk_free_rate_annual: float = 0.0,
    trading_days_per_year: int = 252,
    trials_sharpe_std_annual: float | None = None,
) -> DeflatedSharpeResult:
    """Compute Deflated Sharpe Ratio (DSR) correcting for non-normality and multiple testing.

    Args:
        returns: 1D array of periodic simple returns.
        num_trials: Total strategy/parameter configurations tested (>= 1).
        risk_free_rate_annual: Annualized benchmark risk-free rate.
        trading_days_per_year: Annualization factor.
        trials_sharpe_std_annual: Optional cross-trial standard deviation of annualized
            Sharpe estimates; defaults to null sampling std ``sqrt(tdpy / (T - 1))``.
    """
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1.")
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1D, got shape {r.shape}.")
    r = r[np.isfinite(r)]
    t_obs = int(r.size)
    if t_obs < 3:
        return DeflatedSharpeResult(
            observed_sharpe_annual=0.0,
            observed_sharpe_periodic=0.0,
            benchmark_sharpe_annual=0.0,
            benchmark_sharpe_periodic=0.0,
            deflated_sharpe_ratio=0.5 if num_trials == 1 else 0.0,
            z_score=0.0,
            skewness=0.0,
            kurtosis_pearson=3.0,
            num_observations=t_obs,
            num_trials=num_trials,
        )

    rf_daily = risk_free_rate_annual / float(trading_days_per_year)
    excess = r - rf_daily
    mean_e = float(np.mean(excess))
    std_e = float(np.std(excess, ddof=1))

    sr_ann = compute_sharpe_ratio_pure(
        r, risk_free_rate_annual=risk_free_rate_annual, trading_days_per_year=trading_days_per_year
    )
    if std_e <= 1e-15:
        sr_periodic = 0.0 if abs(mean_e) <= 1e-15 else math.copysign(100.0, mean_e)
        g3 = 0.0
        g4 = 3.0
    else:
        sr_periodic = mean_e / std_e
        g3 = float(skew(excess, bias=False))
        g4 = float(kurtosis(excess, fisher=False, bias=False))
        if not np.isfinite(g3):
            g3 = 0.0
        if not np.isfinite(g4):
            g4 = 3.0

    sqrt_tdpy = math.sqrt(float(trading_days_per_year))
    if trials_sharpe_std_annual is not None:
        if trials_sharpe_std_annual < 0.0:
            raise ValueError("trials_sharpe_std_annual must be non-negative.")
        sigma_trials_p = trials_sharpe_std_annual / sqrt_tdpy
    else:
        sigma_trials_p = 1.0 / math.sqrt(float(t_obs - 1))

    if num_trials == 1:
        sr_bench_p = 0.0
    else:
        p1 = 1.0 - 1.0 / float(num_trials)
        p2 = 1.0 - 1.0 / (float(num_trials) * math.e)
        z_max = (1.0 - _EULER_MASCHERONI) * float(ndtri(p1)) + _EULER_MASCHERONI * float(ndtri(p2))
        sr_bench_p = sigma_trials_p * z_max

    sr_bench_ann = sr_bench_p * sqrt_tdpy

    sr_var_num = 1.0 - g3 * sr_periodic + ((g4 - 1.0) / 4.0) * (sr_periodic * sr_periodic)
    sr_var_p = max(sr_var_num / float(t_obs - 1), _MIN_DSR_STD * _MIN_DSR_STD)
    sr_se_p = math.sqrt(sr_var_p)

    z_score = (sr_periodic - sr_bench_p) / sr_se_p
    dsr = float(ndtr(z_score))

    return DeflatedSharpeResult(
        observed_sharpe_annual=float(sr_ann),
        observed_sharpe_periodic=float(sr_periodic),
        benchmark_sharpe_annual=float(sr_bench_ann),
        benchmark_sharpe_periodic=float(sr_bench_p),
        deflated_sharpe_ratio=dsr,
        z_score=float(z_score),
        skewness=g3,
        kurtosis_pearson=g4,
        num_observations=t_obs,
        num_trials=num_trials,
    )


def block_bootstrap_sharpe_and_drawdown_pure(
    returns: npt.ArrayLike,
    *,
    block_length: int = 10,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    risk_free_rate_annual: float = 0.0,
    trading_days_per_year: int = 252,
) -> BlockBootstrapResult:
    """Estimate circular block-bootstrap CIs for Sharpe ratio and maximum drawdown.

    Preserves multi-day volatility clustering and autocorrelation in daily option
    strategy returns by resampling overlapping blocks of length ``block_length``
    with wrap-around.
    """
    if block_length < 1:
        raise ValueError("block_length must be >= 1.")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be >= 10.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be in (0, 1).")

    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1D, got shape {r.shape}.")
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n < 2:
        return BlockBootstrapResult(
            point_sharpe=0.0,
            sharpe_ci_low=0.0,
            sharpe_ci_high=0.0,
            sharpe_std_err=0.0,
            point_max_drawdown_pct=0.0,
            max_dd_ci_low_pct=0.0,
            max_dd_ci_high_pct=0.0,
            max_dd_median_pct=0.0,
            block_length=block_length,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
        )

    eff_block = min(block_length, n)
    point_sharpe = compute_sharpe_ratio_pure(
        r, risk_free_rate_annual=risk_free_rate_annual, trading_days_per_year=trading_days_per_year
    )
    point_eq = np.concatenate([np.array([1.0], dtype=np.float64), np.cumprod(1.0 + r)])
    point_dd, _, _, _ = compute_max_drawdown_pure(point_eq)

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(float(n) / float(eff_block))
    offsets = np.arange(eff_block, dtype=np.int64)

    boot_sharpes = np.empty(n_bootstrap, dtype=np.float64)
    boot_dds = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        starts = rng.integers(0, n, size=n_blocks, dtype=np.int64)
        idx = (starts[:, np.newaxis] + offsets[np.newaxis, :]).ravel()[:n] % n
        sample_r = r[idx]
        s_val = compute_sharpe_ratio_pure(
            sample_r,
            risk_free_rate_annual=risk_free_rate_annual,
            trading_days_per_year=trading_days_per_year,
        )
        # Map rare exact zero-variance draws safely away from +/- inf in empirical quantiles
        if not np.isfinite(s_val):
            s_val = point_sharpe if np.isfinite(point_sharpe) else 0.0
        boot_sharpes[b] = s_val

        eq_b = np.concatenate(
            [np.array([1.0], dtype=np.float64), np.cumprod(np.maximum(1.0 + sample_r, 1e-9))]
        )
        dd_b, _, _, _ = compute_max_drawdown_pure(eq_b)
        boot_dds[b] = dd_b * 100.0

    alpha = 1.0 - confidence_level
    lo_q = 100.0 * (0.5 * alpha)
    hi_q = 100.0 * (1.0 - 0.5 * alpha)

    return BlockBootstrapResult(
        point_sharpe=float(point_sharpe),
        sharpe_ci_low=float(np.percentile(boot_sharpes, lo_q)),
        sharpe_ci_high=float(np.percentile(boot_sharpes, hi_q)),
        sharpe_std_err=float(np.std(boot_sharpes, ddof=1)),
        point_max_drawdown_pct=float(point_dd * 100.0),
        max_dd_ci_low_pct=float(np.percentile(boot_dds, lo_q)),
        max_dd_ci_high_pct=float(np.percentile(boot_dds, hi_q)),
        max_dd_median_pct=float(np.median(boot_dds)),
        block_length=eff_block,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
    )


def monte_carlo_trade_reshuffle_pure(
    trade_pnls_inr: npt.ArrayLike,
    *,
    starting_capital_inr: float,
    n_simulations: int = 2000,
    seed: int = 42,
) -> MonteCarloTradeResult:
    """Reshuffle closed trade PnLs uniformly without replacement to gauge path drawdown risk."""
    if starting_capital_inr <= 0.0:
        raise ValueError("starting_capital_inr must be positive.")
    if n_simulations < 10:
        raise ValueError("n_simulations must be >= 10.")

    pnls = np.asarray(trade_pnls_inr, dtype=np.float64)
    if pnls.ndim != 1:
        raise ValueError(f"trade_pnls_inr must be 1D, got shape {pnls.shape}.")
    pnls = pnls[np.isfinite(pnls)]
    n_trades = int(pnls.size)

    if n_trades == 0:
        return MonteCarloTradeResult(
            observed_max_drawdown_pct=0.0,
            observed_max_drawdown_inr=0.0,
            dd_pct_min=0.0,
            dd_pct_p05=0.0,
            dd_pct_p25=0.0,
            dd_pct_p50=0.0,
            dd_pct_p75=0.0,
            dd_pct_p95=0.0,
            dd_pct_p99=0.0,
            dd_pct_max=0.0,
            dd_inr_p50=0.0,
            dd_inr_p95=0.0,
            dd_inr_max=0.0,
            num_trades=0,
            n_simulations=n_simulations,
        )

    def _dd_stats(seq: npt.NDArray[np.float64]) -> tuple[float, float]:
        eq = np.concatenate(
            [
                np.array([starting_capital_inr], dtype=np.float64),
                starting_capital_inr + np.cumsum(seq),
            ]
        )
        peaks = np.maximum.accumulate(eq)
        dd_inr = float(np.max(peaks - eq))
        dd_pct, _, _, _ = compute_max_drawdown_pure(np.maximum(eq, 0.0))
        return float(dd_pct * 100.0), max(0.0, dd_inr)

    obs_pct, obs_inr = _dd_stats(pnls)
    rng = np.random.default_rng(seed)

    sim_pct = np.empty(n_simulations, dtype=np.float64)
    sim_inr = np.empty(n_simulations, dtype=np.float64)
    for idx in range(n_simulations):
        shuffled = rng.permutation(pnls)
        sim_pct[idx], sim_inr[idx] = _dd_stats(shuffled)

    return MonteCarloTradeResult(
        observed_max_drawdown_pct=obs_pct,
        observed_max_drawdown_inr=obs_inr,
        dd_pct_min=float(np.min(sim_pct)),
        dd_pct_p05=float(np.percentile(sim_pct, 5.0)),
        dd_pct_p25=float(np.percentile(sim_pct, 25.0)),
        dd_pct_p50=float(np.percentile(sim_pct, 50.0)),
        dd_pct_p75=float(np.percentile(sim_pct, 75.0)),
        dd_pct_p95=float(np.percentile(sim_pct, 95.0)),
        dd_pct_p99=float(np.percentile(sim_pct, 99.0)),
        dd_pct_max=float(np.max(sim_pct)),
        dd_inr_p50=float(np.percentile(sim_inr, 50.0)),
        dd_inr_p95=float(np.percentile(sim_inr, 95.0)),
        dd_inr_max=float(np.max(sim_inr)),
        num_trades=n_trades,
        n_simulations=n_simulations,
    )


def format_sensitivity_heatmap_markdown(grid_df: pl.DataFrame) -> str:
    """Format a 3D parameter grid DataFrame as faceted Net Sharpe markdown heatmap tables."""
    if grid_df.height == 0:
        return "_Empty parameter sensitivity grid._\n"

    ivrs = sorted(grid_df.get_column("iv_rank_threshold").unique().to_list())
    spreads = sorted(grid_df.get_column("iv_rv_threshold").unique().to_list())
    stops = sorted(grid_df.get_column("stop_loss_multiple").unique().to_list())

    lookup: dict[tuple[float, float, float], tuple[float, int, bool]] = {}
    for row in grid_df.iter_rows(named=True):
        key = (
            float(row["iv_rank_threshold"]),
            float(row["iv_rv_threshold"]),
            float(row["stop_loss_multiple"]),
        )
        lookup[key] = (
            float(row["net_sharpe"]),
            int(row["num_trades"]),
            bool(row.get("is_best_cell", False)),
        )

    lines: list[str] = ["## Parameter Sensitivity Heatmap (Net Sharpe / Closed Trades)", ""]
    for stop_val in stops:
        lines.append(f"### Stop-Loss Multiple = `{stop_val:.2f}x`")
        header = "| IVR \\ IV-RV | " + " | ".join(f"{sp:.3f}" for sp in spreads) + " |"
        sep = "|---|" + "|".join("---:" for _ in spreads) + "|"
        lines.extend([header, sep])
        for ivr_val in ivrs:
            cells: list[str] = []
            for sp_val in spreads:
                entry = lookup.get((float(ivr_val), float(sp_val), float(stop_val)))
                if entry is None:
                    cells.append("N/A")
                else:
                    sh, nt, is_best = entry
                    tag = " [BEST]" if is_best else ""
                    cells.append(f"{sh:+.2f} ({nt}){tag}")
            lines.append(f"| >= {ivr_val:.0f} | " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines)


def evaluate_parameter_stability_pure(
    grid_df: pl.DataFrame,
    *,
    min_trades_for_best: int = 3,
    min_neighbor_positive_share: float = 0.40,
    max_fragile_sharpe_drop_ratio: float = 0.50,
    min_abs_sharpe_drop_flag: float = 0.75,
) -> ParameterStabilityReport:
    """Analyze a parameter sweep table and flag fragile isolated-cell performance spikes."""
    required = {
        "iv_rank_threshold",
        "iv_rv_threshold",
        "stop_loss_multiple",
        "num_trades",
        "net_sharpe",
        "net_total_pnl_inr",
    }
    missing = required - set(grid_df.columns)
    if missing:
        raise ValueError(f"grid_df missing required columns: {sorted(missing)}")
    if grid_df.height == 0:
        raise ValueError("Cannot evaluate stability on an empty parameter grid.")

    ivrs = sorted(grid_df.get_column("iv_rank_threshold").unique().to_list())
    spreads = sorted(grid_df.get_column("iv_rv_threshold").unique().to_list())
    stops = sorted(grid_df.get_column("stop_loss_multiple").unique().to_list())

    ivr_idx = {v: i for i, v in enumerate(ivrs)}
    spr_idx = {v: i for i, v in enumerate(spreads)}
    stp_idx = {v: i for i, v in enumerate(stops)}

    rows_list = list(grid_df.iter_rows(named=True))
    eligible = [r for r in rows_list if int(r["num_trades"]) >= min_trades_for_best]
    if not eligible:
        eligible = rows_list

    best_row = max(
        eligible,
        key=lambda r: (
            float(r["net_sharpe"]) if np.isfinite(float(r["net_sharpe"])) else -999.0,
            float(r["net_total_pnl_inr"]),
        ),
    )
    best_ivr = float(best_row["iv_rank_threshold"])
    best_spr = float(best_row["iv_rv_threshold"])
    best_stp = float(best_row["stop_loss_multiple"])
    best_sh = float(best_row["net_sharpe"])

    b_coord = (ivr_idx[best_ivr], spr_idx[best_spr], stp_idx[best_stp])
    neighbors: list[dict[str, Any]] = []
    for r in rows_list:
        r_coord = (
            ivr_idx[float(r["iv_rank_threshold"])],
            spr_idx[float(r["iv_rv_threshold"])],
            stp_idx[float(r["stop_loss_multiple"])],
        )
        dist = (
            abs(r_coord[0] - b_coord[0])
            + abs(r_coord[1] - b_coord[1])
            + abs(r_coord[2] - b_coord[2])
        )
        if dist == 1:
            neighbors.append(r)

    if neighbors:
        n_sharpes = [float(n["net_sharpe"]) for n in neighbors]
        n_pnls = [float(n["net_total_pnl_inr"]) for n in neighbors]
        neighbor_mean_sh = float(np.mean(n_sharpes))
        neighbor_min_sh = float(np.min(n_sharpes))
        neighbor_pos_share = float(
            np.mean(
                [
                    1.0 if (sh > 0.0 and pnl > 0.0) else 0.0
                    for sh, pnl in zip(n_sharpes, n_pnls, strict=True)
                ]
            )
        )
    else:
        neighbor_mean_sh = best_sh
        neighbor_min_sh = best_sh
        neighbor_pos_share = 1.0 if best_sh > 0.0 else 0.0

    positive_cell_frac = float(
        np.mean(
            [
                1.0
                if (float(r["net_sharpe"]) > 0.0 and float(r["net_total_pnl_inr"]) > 0.0)
                else 0.0
                for r in rows_list
            ]
        )
    )
    sharpe_drop = float(best_sh - neighbor_mean_sh)

    narrow_flag = False
    reasons: list[str] = []
    if best_sh > 0.0:
        if neighbors and neighbor_pos_share < min_neighbor_positive_share:
            narrow_flag = True
            reasons.append(
                f"only {neighbor_pos_share:.0%} of immediate neighbors stay positive"
            )
        if (
            neighbors
            and sharpe_drop > min_abs_sharpe_drop_flag
            and neighbor_mean_sh < max_fragile_sharpe_drop_ratio * best_sh
        ):
            narrow_flag = True
            reasons.append(
                f"neighbor mean Sharpe ({neighbor_mean_sh:.2f}) falls sharply "
                f"below best ({best_sh:.2f})"
            )

    annotated = grid_df.with_columns(
        (
            (pl.col("iv_rank_threshold") == best_ivr)
            & (pl.col("iv_rv_threshold") == best_spr)
            & (pl.col("stop_loss_multiple") == best_stp)
        ).alias("is_best_cell")
    )
    heatmap_md = format_sensitivity_heatmap_markdown(annotated)

    if narrow_flag:
        summary = (
            "NARROW-CELL FRAGILITY WARNING: Best cell "
            f"(IVR>{best_ivr:.0f}, IV-RV>{best_spr:.3f}, "
            f"Stop={best_stp:.2f}x, Sharpe={best_sh:.2f}) "
            f"appears fragile ({'; '.join(reasons)})."
        )
    else:
        summary = (
            f"STABLE PLATEAU: Best cell (IVR>{best_ivr:.0f}, IV-RV>{best_spr:.3f}, "
            f"Stop={best_stp:.2f}x, Sharpe={best_sh:.2f}) is supported across immediate neighbors "
            f"(neighbor mean Sharpe={neighbor_mean_sh:.2f}, "
            f"positive cells={positive_cell_frac:.0%})."
        )

    return ParameterStabilityReport(
        grid_table=annotated,
        best_iv_rank_threshold=best_ivr,
        best_iv_rv_threshold=best_spr,
        best_stop_loss_multiple=best_stp,
        best_sharpe=best_sh,
        neighbor_mean_sharpe=neighbor_mean_sh,
        neighbor_min_sharpe=neighbor_min_sh,
        positive_cell_fraction=positive_cell_frac,
        sharpe_drop_to_neighbors=sharpe_drop,
        depends_on_narrow_cell=narrow_flag,
        stability_summary=summary,
        heatmap_markdown=heatmap_md,
    )


def run_parameter_sensitivity_grid(
    *,
    chain_df: pl.DataFrame,
    daily_features_df: pl.DataFrame,
    oos_forecasts_df: pl.DataFrame,
    base_strategy_config: StrategyConfig,
    cost_config: CostConfig,
    pricing_kernel: PricingKernelPort,
    iv_rank_thresholds: Sequence[float] = (50.0, 60.0, 70.0, 80.0),
    iv_rv_thresholds: Sequence[float] = (0.0, 0.01, 0.02, 0.04),
    stop_loss_multiples: Sequence[float] = (1.5, 2.0, 2.5),
    run_config: BacktestRunConfig | None = None,
    quality_report_df: pl.DataFrame | None = None,
    is_synthetic_data: bool = False,
) -> ParameterStabilityReport:
    """Evaluate backtest metrics over a 3D grid of strategy entry and stop thresholds."""
    if not iv_rank_thresholds or not iv_rv_thresholds or not stop_loss_multiples:
        raise ValueError("Sensitivity grid axes must all be non-empty.")

    rows: list[dict[str, object]] = []
    for stp in stop_loss_multiples:
        for ivr_th in iv_rank_thresholds:
            for spr_th in iv_rv_thresholds:
                cand_strat = base_strategy_config.model_copy(
                    update={
                        "strategy": base_strategy_config.strategy.model_copy(
                            update={
                                "iv_rank_entry_threshold": float(ivr_th),
                                "iv_rv_spread_entry_threshold": float(spr_th),
                            }
                        ),
                        "exit_rules": base_strategy_config.exit_rules.model_copy(
                            update={"stop_loss_credit_multiple": float(stp)}
                        ),
                    }
                )
                res = run_eod_backtest(
                    chain_df=chain_df,
                    daily_features_df=daily_features_df,
                    oos_forecasts_df=oos_forecasts_df,
                    strategy_config=cand_strat,
                    cost_config=cost_config,
                    pricing_kernel=pricing_kernel,
                    run_config=run_config,
                    quality_report_df=quality_report_df,
                    is_synthetic_data=is_synthetic_data,
                )
                net_m = res.metrics.net
                gross_m = res.metrics.gross
                rows.append(
                    {
                        "iv_rank_threshold": float(ivr_th),
                        "iv_rv_threshold": float(spr_th),
                        "stop_loss_multiple": float(stp),
                        "num_trades": net_m.trade_metrics.num_trades,
                        "gross_total_pnl_inr": gross_m.total_pnl_inr,
                        "net_total_pnl_inr": net_m.total_pnl_inr,
                        "net_return_pct": net_m.total_return_pct,
                        "net_sharpe": (
                            net_m.sharpe_ratio if np.isfinite(net_m.sharpe_ratio) else 0.0
                        ),
                        "net_max_drawdown_pct": net_m.max_drawdown_pct,
                        "win_rate_pct": net_m.trade_metrics.win_rate * 100.0,
                        "profit_factor": (
                            net_m.trade_metrics.profit_factor
                            if np.isfinite(net_m.trade_metrics.profit_factor)
                            else 999.0
                        ),
                    }
                )

    grid_df = pl.DataFrame(
        rows,
        schema={
            "iv_rank_threshold": pl.Float64(),
            "iv_rv_threshold": pl.Float64(),
            "stop_loss_multiple": pl.Float64(),
            "num_trades": pl.Int64(),
            "gross_total_pnl_inr": pl.Float64(),
            "net_total_pnl_inr": pl.Float64(),
            "net_return_pct": pl.Float64(),
            "net_sharpe": pl.Float64(),
            "net_max_drawdown_pct": pl.Float64(),
            "win_rate_pct": pl.Float64(),
            "profit_factor": pl.Float64(),
        },
    )
    return evaluate_parameter_stability_pure(grid_df)
