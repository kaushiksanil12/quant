"""End-to-end pipeline composer wiring DataLoading -> DataProcessing -> Models -> Backtest."""

from __future__ import annotations

import argparse
import logging
import warnings
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Literal

import polars as pl

from backtest.analytics.metrics import metrics_summary_to_polars
from backtest.config import DEFAULT_COSTS_CONFIG_PATH, load_cost_config
from backtest.engine import BacktestResult, BacktestRunConfig, FillPriceMode
from backtest.portfolio.positions import LotSizeEffectiveRule
from backtest.service import BacktestService
from contracts.execution import CostConfig
from contracts.market_data import (
    SYNTHETIC_DATA_WARNING_MESSAGE,
    MarketDataLoader,
    SyntheticDataWarning,
)
from contracts.models import StrategyConfig
from contracts.paths import gold_runs_dir
from contracts.rust_abi import BackendPreference
from data_loading.bhavcopy import BhavcopyLoader
from data_loading.config import (
    DEFAULT_BHAVCOPY_CONFIG_PATH,
    DEFAULT_REFERENCE_DIR,
    load_bhavcopy_config,
)
from data_loading.synthetic import SyntheticDataLoader
from data_processing.service import DataProcessingService
from models.config import DEFAULT_STRATEGY_CONFIG_PATH, load_strategy_config
from models.evaluate import (
    read_oos_forecasts_parquet,
    run_purged_walk_forward_rv,
    write_oos_forecasts_parquet,
)
from models.realized_vol import (
    RvEstimatorKind,
    extract_near_futures_ohlc,
    select_daily_rv_estimator,
)
from models.walk_forward import PurgedWalkForwardConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BacktestPipelineOutput:
    """Artifacts and structured result produced by ``run_backtest_pipeline``."""

    result: BacktestResult
    metrics_df: pl.DataFrame
    equity_curve_path: Path | None
    trade_log_path: Path | None
    cost_breakdown_path: Path | None
    metrics_path: Path | None
    rejected_orders_path: Path | None
    summary_report_path: Path | None
    summary_report_text: str


def format_backtest_summary_report(
    result: BacktestResult,
    *,
    source_name: str,
    fill_price_mode: FillPriceMode,
) -> str:
    """Render a concise markdown summary report including Gross vs Net metrics and attribution."""
    m = result.metrics
    eq = result.equity_curve
    start_d = eq["trade_date"][0].isoformat() if eq.height > 0 else "N/A"
    end_d = eq["trade_date"][-1].isoformat() if eq.height > 0 else "N/A"

    theta_sum = float(eq["theta_pnl_inr"].sum()) if eq.height > 0 else 0.0
    vega_sum = float(eq["vega_pnl_inr"].sum()) if eq.height > 0 else 0.0
    hedged_dg_sum = float(eq["hedged_delta_gamma_pnl_inr"].sum()) if eq.height > 0 else 0.0
    hedge_sum = float(eq["daily_hedge_gross_pnl_inr"].sum()) if eq.height > 0 else 0.0
    res_sum = float(eq["residual_higher_order_pnl_inr"].sum()) if eq.height > 0 else 0.0

    lines: list[str] = ["# NSE NIFTY Short Straddle Backtest Summary", ""]
    if result.is_synthetic_data:
        lines.extend(
            [
                f"> **WARNING:** {SYNTHETIC_DATA_WARNING_MESSAGE}",
                "",
            ]
        )

    lines.extend(
        [
            "## Run Metadata",
            f"- **Data Source**: `{source_name}` (synthetic={result.is_synthetic_data})",
            f"- **Period**: `{start_d}` to `{end_d}` ({m.num_trading_days} trading days)",
            f"- **Fill Price Mode**: `{fill_price_mode.value}` (executed strictly on t+1)",
            f"- **Deterministic Seed**: `{result.seed}`",
            (
                f"- **Rejected Orders**: `{result.rejected_orders.height}` | "
                f"**Margin Shortfalls**: `{len(result.margin_shortfalls)}`"
            ),
            "",
            "## Performance Summary (Gross vs Net)",
            "| Metric | Gross (Pre-Cost) | Net (Post-Cost & Slippage) |",
            "|---|---:|---:|",
            (
                f"| Starting Capital (INR) | {m.gross.starting_capital_inr:,.2f} | "
                f"{m.net.starting_capital_inr:,.2f} |"
            ),
            (
                f"| Ending Equity (INR) | {m.gross.ending_equity_inr:,.2f} | "
                f"{m.net.ending_equity_inr:,.2f} |"
            ),
            f"| Total PnL (INR) | {m.gross.total_pnl_inr:,.2f} | {m.net.total_pnl_inr:,.2f} |",
            (
                f"| Total Return (%) | {m.gross.total_return_pct:.2f}% | "
                f"{m.net.total_return_pct:.2f}% |"
            ),
            f"| CAGR (Total Capital, %) | {m.gross.cagr_pct:.2f}% | {m.net.cagr_pct:.2f}% |",
            (
                f"| Collateralized Total CAGR (w/ "
                f"{m.net.excess_risk_free_rate_annual * 100.0:.1f}% Idle Cash, %) | "
                f"{m.gross.collateralized_cagr_pct:.2f}% | "
                f"{m.net.collateralized_cagr_pct:.2f}% |"
            ),
            (
                f"| Derivatives Sharpe Ratio (vs Cash) | "
                f"{m.gross.sharpe_ratio:.3f} | {m.net.sharpe_ratio:.3f} |"
            ),
            (
                f"| Funding-Adjusted Excess Sharpe (Active Margin "
                f"{m.net.excess_risk_free_rate_annual * 100.0:.1f}%) | "
                f"{m.gross.excess_sharpe_ratio:.3f} | {m.net.excess_sharpe_ratio:.3f} |"
            ),
            (
                f"| Avg Active Required Margin (INR) | "
                f"{m.exposure.avg_active_required_margin_inr:,.2f} | "
                f"{m.exposure.avg_active_required_margin_inr:,.2f} |"
            ),
            f"| Sortino Ratio | {m.gross.sortino_ratio:.3f} | {m.net.sortino_ratio:.3f} |",
            (
                f"| Max Drawdown (%) | {m.gross.max_drawdown_pct:.2f}% | "
                f"{m.net.max_drawdown_pct:.2f}% |"
            ),
            f"| Calmar Ratio | {m.gross.calmar_ratio:.3f} | {m.net.calmar_ratio:.3f} |",
            (
                f"| Closed Trades | {m.gross.trade_metrics.num_trades} | "
                f"{m.net.trade_metrics.num_trades} |"
            ),
            (
                f"| Win Rate (%) | {m.gross.trade_metrics.win_rate * 100.0:.2f}% | "
                f"{m.net.trade_metrics.win_rate * 100.0:.2f}% |"
            ),
            (
                f"| Profit Factor | {m.gross.trade_metrics.profit_factor:.3f} | "
                f"{m.net.trade_metrics.profit_factor:.3f} |"
            ),
            (
                f"| Avg Win (INR) | {m.gross.trade_metrics.avg_win_inr:,.2f} | "
                f"{m.net.trade_metrics.avg_win_inr:,.2f} |"
            ),
            (
                f"| Avg Loss (INR) | {m.gross.trade_metrics.avg_loss_inr:,.2f} | "
                f"{m.net.trade_metrics.avg_loss_inr:,.2f} |"
            ),
            "",
            "## Exposure & Costs",
            f"- **Time in Market**: `{m.exposure.time_in_market_pct:.2f}%`",
            (
                f"- **Avg Margin Utilization (All Days)**: "
                f"`{m.exposure.avg_margin_utilization_pct:.2f}%`"
            ),
            (
                f"- **Avg Margin Utilization (Active)**: "
                f"`{m.exposure.avg_active_margin_utilization_pct:.2f}%`"
            ),
            f"- **Max Margin Utilization**: `{m.exposure.max_margin_utilization_pct:.2f}%`",
            (
                f"- **Explicit Statutory & Brokerage Charges**: "
                f"`INR {m.total_explicit_charges_inr:,.2f}`"
            ),
            f"- **Modeled Execution Slippage**: `INR {m.total_slippage_inr:,.2f}`",
            f"- **Total Costs (Charges + Slippage)**: `INR {m.total_costs_with_slippage_inr:,.2f}`",
            "",
            "## Daily PnL Attribution Totals (INR)",
            f"- **Theta PnL**: `{theta_sum:,.2f}`",
            f"- **Vega PnL**: `{vega_sum:,.2f}`",
            (
                "- **Hedged Delta/Gamma PnL (Option Delta+Gamma + Hedge PnL)**: "
                f"`{hedged_dg_sum:,.2f}` (of which Futures Hedge PnL: `{hedge_sum:,.2f}`)"
            ),
            f"- **Higher-Order / Model Residual PnL**: `{res_sum:,.2f}`",
            f"- **Total Costs Subtracted**: `-{m.total_costs_with_slippage_inr:,.2f}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _compute_pass3_oos_forecasts(
    *,
    chain_df: pl.DataFrame,
    strategy_config: StrategyConfig,
    horizon_days: int = 21,
) -> pl.DataFrame:
    """Compute strictly in-fold Pass 3 OOS HAR-RV forecasts for backtest consumption."""
    fut_ohlc = extract_near_futures_ohlc(chain_df)
    dates = fut_ohlc.get_column("trade_date").to_list()
    daily_rv = select_daily_rv_estimator(
        open_px=fut_ohlc.get_column("open").to_numpy(),
        high_px=fut_ohlc.get_column("high").to_numpy(),
        low_px=fut_ohlc.get_column("low").to_numpy(),
        close_px=fut_ohlc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=RvEstimatorKind.GARMAN_KLASS,
        trading_days_per_year=strategy_config.pricing.trading_days_per_year,
    )
    wf_cfg = PurgedWalkForwardConfig.from_strategy_config(
        strategy_config, horizon_days=horizon_days
    )
    wf_eval = run_purged_walk_forward_rv(
        dates=dates,
        daily_rv=daily_rv,
        wf_config=wf_cfg,
        allow_partial_final_test=True,
    )
    return wf_eval.oos_forecast_table


def run_backtest_pipeline(
    *,
    loader: MarketDataLoader | None = None,
    strategy_config: StrategyConfig | None = None,
    cost_config: CostConfig | None = None,
    run_config: BacktestRunConfig | None = None,
    oos_forecasts_path: Path | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    output_dir: Path | None = None,
    backend_mode: BackendPreference | None = None,
) -> BacktestPipelineOutput:
    """Compose microservices end-to-end from ingestion through persisted backtest artifacts."""
    processing_svc = DataProcessingService(backend_mode=backend_mode)
    backtest_svc = BacktestService(
        pricing_kernel=processing_svc,
        backend_mode=backend_mode,
    )

    eff_strat = strategy_config if strategy_config is not None else load_strategy_config()
    eff_cost = cost_config if cost_config is not None else load_cost_config()
    eff_run = run_config if run_config is not None else BacktestRunConfig()
    eff_loader: MarketDataLoader = (
        loader if loader is not None else SyntheticDataLoader(eff_strat)
    )

    if eff_loader.is_synthetic:
        logger.warning(SYNTHETIC_DATA_WARNING_MESSAGE)
        warnings.warn(SYNTHETIC_DATA_WARNING_MESSAGE, SyntheticDataWarning, stacklevel=2)

    avail_start, avail_end = eff_loader.available_date_range(eff_strat.universe.symbol)
    q_start = start_date if start_date is not None else avail_start
    q_end = end_date if end_date is not None else avail_end

    if isinstance(eff_loader, BhavcopyLoader):
        if not eff_run.lot_size_schedule:
            sym_u = eff_strat.universe.symbol.upper()
            pit_lots = tuple(
                LotSizeEffectiveRule(
                    effective_from=row.effective_from,
                    effective_to=row.effective_to,
                    expiry_from=row.expiry_from,
                    expiry_to=row.expiry_to,
                    lot_size=row.lot_size,
                )
                for row in sorted(
                    eff_loader.reference_tables.lot_sizes, key=lambda r: r.effective_from
                )
                if row.symbol == sym_u
            )
            eff_run = replace(eff_run, lot_size_schedule=pit_lots)
        if not eff_run.holidays:
            eff_run = replace(eff_run, holidays=eff_loader.reference_tables.holidays)

    raw_chain = eff_loader.load_eod_chain(
        start_date=q_start,
        end_date=q_end,
        symbol=eff_strat.universe.symbol,
    )
    if isinstance(eff_loader, BhavcopyLoader) and eff_loader.last_coverage_summary is not None:
        cov_banner = eff_loader.last_coverage_summary.format_banner()
        logger.info(cov_banner)
        print(cov_banner)

    feat_price_source: Literal["close", "settle_price", "mid"] = (
        "settle_price"
        if eff_run.fill_price_mode == FillPriceMode.SETTLE
        else ("mid" if eff_run.fill_price_mode == FillPriceMode.MID else "close")
    )
    enriched_chain = processing_svc.enrich_chain(
        raw_chain, eff_strat, price_source=feat_price_source
    )
    daily_features, quality_report = processing_svc.build_daily_features(
        enriched_chain, eff_strat, price_source=feat_price_source
    )

    if oos_forecasts_path is not None:
        oos_forecasts = read_oos_forecasts_parquet(oos_forecasts_path).filter(
            (pl.col("date") >= q_start) & (pl.col("date") <= q_end)
        )
    else:
        oos_forecasts = _compute_pass3_oos_forecasts(
            chain_df=raw_chain, strategy_config=eff_strat
        )
        if output_dir is not None:
            write_oos_forecasts_parquet(oos_forecasts, output_dir / "oos_rv_forecasts.parquet")

    bt_result = backtest_svc.run_backtest(
        chain_df=enriched_chain,
        daily_features_df=daily_features,
        oos_forecasts_df=oos_forecasts,
        strategy_config=eff_strat,
        cost_config=eff_cost,
        run_config=eff_run,
        quality_report_df=quality_report,
        is_synthetic_data=eff_loader.is_synthetic,
    )
    metrics_df = metrics_summary_to_polars(bt_result.metrics)
    summary_text = format_backtest_summary_report(
        bt_result,
        source_name=eff_loader.source_name,
        fill_price_mode=eff_run.fill_price_mode,
    )

    eq_path: Path | None = None
    trades_path: Path | None = None
    costs_path: Path | None = None
    metrics_path: Path | None = None
    rejected_path: Path | None = None
    report_path: Path | None = None

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        eq_path = output_dir / "equity_curve.parquet"
        trades_path = output_dir / "trade_log.parquet"
        costs_path = output_dir / "cost_breakdown.parquet"
        metrics_path = output_dir / "metrics.parquet"
        rejected_path = output_dir / "rejected_orders.parquet"
        report_path = output_dir / "summary_report.md"

        bt_result.equity_curve.write_parquet(eq_path, compression="zstd", use_pyarrow=True)
        bt_result.trade_log.write_parquet(trades_path, compression="zstd", use_pyarrow=True)
        bt_result.cost_breakdown.write_parquet(costs_path, compression="zstd", use_pyarrow=True)
        metrics_df.write_parquet(metrics_path, compression="zstd", use_pyarrow=True)
        bt_result.rejected_orders.write_parquet(rejected_path, compression="zstd", use_pyarrow=True)
        report_path.write_text(summary_text, encoding="utf-8")
        logger.info("Wrote Pass 4 backtest artifacts to %s", output_dir)

    return BacktestPipelineOutput(
        result=bt_result,
        metrics_df=metrics_df,
        equity_curve_path=eq_path,
        trade_log_path=trades_path,
        cost_breakdown_path=costs_path,
        metrics_path=metrics_path,
        rejected_orders_path=rejected_path,
        summary_report_path=report_path,
        summary_report_text=summary_text,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for executing the end-to-end synthetic or bhavcopy EOD backtest."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run end-to-end NIFTY short straddle backtest pipeline."
    )
    parser.add_argument(
        "--data-source",
        choices=["synthetic", "bhavcopy"],
        default="synthetic",
        help="Input EOD chain source ('synthetic' or 'bhavcopy').",
    )
    parser.add_argument(
        "--bhavcopy-dir",
        type=Path,
        default=None,
        help="Directory containing daily NSE F&O .csv/.zip bhavcopy files (required for bhavcopy).",
    )
    parser.add_argument(
        "--spot-csv",
        type=Path,
        default=None,
        help="Path to index spot close CSV (required for legacy bhavcopy without spot).",
    )
    parser.add_argument(
        "--bhavcopy-config",
        type=Path,
        default=DEFAULT_BHAVCOPY_CONFIG_PATH,
        help="Path to bhavcopy ingestion & quality YAML config.",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REFERENCE_DIR,
        help="Directory containing point-in-time CSV reference tables.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional year-partitioned Parquet cache directory for bhavcopy mode.",
    )
    parser.add_argument(
        "--strategy-config",
        type=Path,
        default=DEFAULT_STRATEGY_CONFIG_PATH,
        help="Path to strategy YAML config.",
    )
    parser.add_argument(
        "--costs-config",
        type=Path,
        default=DEFAULT_COSTS_CONFIG_PATH,
        help="Path to versioned costs YAML config.",
    )
    parser.add_argument(
        "--oos-forecasts",
        type=Path,
        default=None,
        help="Optional Pass 3 OOS RV forecasts Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=gold_runs_dir() / "backtest",
        help="Directory to write Parquet artifacts and summary report.",
    )
    parser.add_argument(
        "--fill-price-mode",
        choices=[m.value for m in FillPriceMode],
        default=None,
        help="Day-(t+1) fill reference price mode (defaults to bhavcopy reference mode or settle).",
    )
    parser.add_argument(
        "--backend",
        choices=["python", "rust", "auto"],
        default=None,
        help="Optional execution kernel backend override ('python', 'rust', 'auto').",
    )
    args = parser.parse_args(argv)

    strat_cfg = load_strategy_config(args.strategy_config)
    cost_cfg = load_cost_config(args.costs_config)
    processing_svc = DataProcessingService(backend_mode=args.backend)

    loader: MarketDataLoader
    if args.data_source == "bhavcopy":
        if args.bhavcopy_dir is None:
            parser.error("--bhavcopy-dir is required when --data-source bhavcopy.")
        bhav_cfg = load_bhavcopy_config(args.bhavcopy_config)
        ref_mode: Literal["SETTLE", "CLOSE"] = bhav_cfg.reference_price_mode
        default_fill = (
            FillPriceMode.SETTLE if ref_mode == "SETTLE" else FillPriceMode.CLOSE
        )
        eff_fill = (
            FillPriceMode(args.fill_price_mode)
            if args.fill_price_mode is not None
            else default_fill
        )
        loader = BhavcopyLoader(
            bhavcopy_dir=args.bhavcopy_dir,
            spot_csv_path=args.spot_csv,
            bhavcopy_config=bhav_cfg,
            strategy_config=strat_cfg,
            reference_dir=args.reference_dir,
            cache_dir=args.cache_dir,
            quality_checker=processing_svc,
            reference_price_mode=ref_mode,
        )
    else:
        eff_fill = (
            FillPriceMode(args.fill_price_mode)
            if args.fill_price_mode is not None
            else FillPriceMode.SETTLE
        )
        loader = SyntheticDataLoader(strat_cfg)
        print(SYNTHETIC_DATA_WARNING_MESSAGE)

    run_cfg = BacktestRunConfig(fill_price_mode=eff_fill)

    out = run_backtest_pipeline(
        loader=loader,
        strategy_config=strat_cfg,
        cost_config=cost_cfg,
        run_config=run_cfg,
        oos_forecasts_path=args.oos_forecasts,
        output_dir=args.output_dir,
        backend_mode=args.backend,
    )
    logger.info(
        "Backtest complete | Net Ending Equity=INR %.2f | Closed Trades=%d | Rejected=%d",
        out.result.metrics.net.ending_equity_inr,
        out.result.metrics.net.trade_metrics.num_trades,
        out.result.rejected_orders.height,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
