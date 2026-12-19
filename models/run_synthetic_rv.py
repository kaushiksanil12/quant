"""Runnable Pass 3 script on synthetic EOD NIFTY data.

================================================================================
SYNTHETIC DATA DISCLAIMER
================================================================================
This script runs on synthetic EOD market data. Results demonstrate pipeline
mechanics, purged walk-forward validation, and model comparison metrics ONLY,
and are NOT evidence of edge or real market predictability.
================================================================================
"""

from __future__ import annotations

import argparse
import logging
import warnings
from datetime import date
from pathlib import Path

from configs import load_strategy_config
from data import SYNTHETIC_DATA_WARNING_MESSAGE, SyntheticDataLoader, SyntheticDataWarning
from models.evaluate import (
    WalkForwardEvaluationOutput,
    run_purged_walk_forward_rv,
    write_oos_forecasts_parquet,
)
from models.har_rv import HarRvConfig
from models.realized_vol import (
    RvEstimatorKind,
    extract_near_futures_ohlc,
    select_daily_rv_estimator,
)
from models.walk_forward import DEFAULT_HOLDING_HORIZON_DAYS, PurgedWalkForwardConfig

logger = logging.getLogger(__name__)


def run_synthetic_rv_pipeline(
    *,
    horizon_days: int = DEFAULT_HOLDING_HORIZON_DAYS,
    estimator: RvEstimatorKind = RvEstimatorKind.GARMAN_KLASS,
    output_parquet: Path | None = None,
) -> WalkForwardEvaluationOutput:
    """Run synthetic OHLC RV extraction, walk-forward evaluation, and Parquet export."""
    logger.warning(SYNTHETIC_DATA_WARNING_MESSAGE)
    warnings.warn(SYNTHETIC_DATA_WARNING_MESSAGE, SyntheticDataWarning, stacklevel=2)

    cfg = load_strategy_config()
    loader = SyntheticDataLoader(cfg, start_date=date(2023, 1, 2))
    min_d, max_d = loader.available_date_range(cfg.universe.symbol)
    chain_df = loader.load_eod_chain(min_d, max_d, symbol=cfg.universe.symbol)

    fut_ohlc = extract_near_futures_ohlc(chain_df)
    dates = fut_ohlc.get_column("trade_date").to_list()
    daily_rv = select_daily_rv_estimator(
        open_px=fut_ohlc.get_column("open").to_numpy(),
        high_px=fut_ohlc.get_column("high").to_numpy(),
        low_px=fut_ohlc.get_column("low").to_numpy(),
        close_px=fut_ohlc.get_column("close").to_numpy(),
        prev_close_px=fut_ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=estimator,
        trading_days_per_year=cfg.pricing.trading_days_per_year,
    )

    wf_cfg = PurgedWalkForwardConfig.from_strategy_config(cfg, horizon_days=horizon_days)
    har_cfg = HarRvConfig(horizon_days=horizon_days)
    result = run_purged_walk_forward_rv(
        dates=dates,
        daily_rv=daily_rv,
        wf_config=wf_cfg,
        har_config=har_cfg,
        primary_model="har_rv",
    )

    if output_parquet is not None:
        write_oos_forecasts_parquet(result.oos_forecast_table, output_parquet)

    agg_metrics = result.metrics_table.filter(result.metrics_table["scope"] == "AGGREGATE")
    for row in agg_metrics.iter_rows(named=True):
        logger.info(
            "AGGREGATE | model=%s | n=%d | RMSE=%.6f | QLIKE=%.6f | MZ_alpha=%.5f | "
            "MZ_beta=%.4f | MZ_R2=%.4f | MZ_p=%.4f",
            row["model_name"],
            row["n_obs"],
            row["rmse"],
            row["qlike"],
            row["mz_alpha"],
            row["mz_beta"],
            row["mz_r2"],
            row["mz_wald_pvalue"],
        )

    return result


def main() -> None:
    """CLI entrypoint for running Pass 3 purged walk-forward on synthetic NIFTY data."""
    parser = argparse.ArgumentParser(
        description="Run HAR-RV and baseline volatility forecasts on synthetic NIFTY OHLC data."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HOLDING_HORIZON_DAYS,
        help="Forward holding horizon in trading days (default: 21).",
    )
    parser.add_argument(
        "--estimator",
        type=str,
        default=RvEstimatorKind.GARMAN_KLASS.value,
        choices=[kind.value for kind in RvEstimatorKind],
        help="Daily EOD OHLC RV estimator.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/oos_rv_forecasts.parquet"),
        help="Destination Parquet path for (date, rv_forecast, fold_id).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_synthetic_rv_pipeline(
        horizon_days=args.horizon,
        estimator=RvEstimatorKind(args.estimator),
        output_parquet=args.output,
    )


if __name__ == "__main__":
    main()
