"""Real-data volatility forecasting training, comparison, and OOS export pipeline."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from contracts.paths import (
    gold_models_dir,
    nifty_spot_csv_path,
    nse_fo_bronze_dir,
)
from data_loading.bhavcopy.loader import BhavcopyLoader
from data_loading.config import DEFAULT_REFERENCE_DIR
from models.config import DEFAULT_MODEL_CONFIG_PATH
from models.evaluate import (
    WalkForwardEvaluationOutput,
    compute_qlike,
    compute_rmse,
    mincer_zarnowitz_regression,
    run_purged_walk_forward_rv,
    write_oos_forecasts_parquet,
)
from models.har_rv import HarRvConfig
from models.realized_vol import (
    RvEstimatorKind,
    compute_ohlc_rv_series,
    extract_near_futures_ohlc,
    select_daily_rv_estimator,
)
from models.service import ForecastModelService
from models.walk_forward import PurgedWalkForwardConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModelBenchmarkRow:
    """Summary metrics for one volatility forecasting specification on deduplicated OOS dates."""

    spec_label: str
    estimator: str
    window_mode: str
    n_obs: int
    fold_count: int
    rmse: float
    qlike: float
    mae: float
    mz_alpha: float
    mz_beta: float
    mz_r2: float
    mz_wald_pvalue: float
    min_pred: float
    max_pred: float


@dataclass(frozen=True, slots=True)
class RealRvPipelineOutput:
    """Outputs and persisted artifact paths for the real-data RV model training pipeline."""

    primary_eval: WalkForwardEvaluationOutput
    benchmark_summary: tuple[ModelBenchmarkRow, ...]
    yearly_comparison_df: pl.DataFrame
    truncation_check_passed: bool
    truncation_cutoff_date: date | None
    oos_forecasts_path: Path | None
    raw_predictions_path: Path | None
    metrics_path: Path | None
    report_path: Path | None
    report_text: str


def _load_futures_ohlc_from_cache(
    *,
    bhavcopy_dir: Path,
    spot_csv_path: Path | None,
    cache_dir: Path | None,
    symbol: str,
) -> pl.DataFrame:
    """Query cached ``FUTIDX`` rows via DuckDB and construct rollover-safe OHLC bars."""
    loader = BhavcopyLoader(
        bhavcopy_dir=bhavcopy_dir,
        spot_csv_path=spot_csv_path,
        bhavcopy_config=None,
        reference_dir=DEFAULT_REFERENCE_DIR,
        cache_dir=cache_dir,
        warn_on_placeholder_reference=False,
    )
    sym = symbol.upper().replace("'", "''")
    futs_df = loader.query_cache_duckdb(
        "SELECT trade_date, symbol, contract_symbol, instrument_type, expiry_date, "
        "expiry_type, dte, strike_price, option_type, open, high, low, close, settle_price, "
        "bid, ask, volume_contracts, open_interest_contracts, oi_change_contracts, "
        "lot_size, turnover_inr, underlying_spot "
        f"FROM bhavcopy_eod WHERE symbol = '{sym}' AND instrument_type = 'FUTIDX' "
        "ORDER BY trade_date, expiry_date"
    )
    return extract_near_futures_ohlc(futs_df)


def _summarize_dedup_oos(
    raw_oos: pl.DataFrame,
    *,
    model_name: str,
    spec_label: str,
    estimator: str,
    window_mode: str,
    fold_count: int,
    horizon_days: int,
) -> tuple[ModelBenchmarkRow, pl.DataFrame]:
    dedup = (
        raw_oos.filter(
            (pl.col("model_name") == model_name)
            & pl.col("y_true").is_not_null()
            & pl.col("y_pred").is_not_null()
        )
        .sort(["date", "fold_id"])
        .unique(subset=["date"], keep="last")
        .sort("date")
    )
    yt = dedup.get_column("y_true").to_numpy()
    yp = dedup.get_column("y_pred").to_numpy()
    mz = mincer_zarnowitz_regression(yt, yp, hac_max_lags=max(0, horizon_days - 1))
    row = ModelBenchmarkRow(
        spec_label=spec_label,
        estimator=estimator,
        window_mode=window_mode,
        n_obs=mz.n_obs,
        fold_count=fold_count,
        rmse=compute_rmse(yt, yp),
        qlike=compute_qlike(yt, yp),
        mae=float(np.mean(np.abs(yp - yt))) if yp.size > 0 else float("nan"),
        mz_alpha=mz.alpha,
        mz_beta=mz.beta,
        mz_r2=mz.r2,
        mz_wald_pvalue=mz.wald_pvalue,
        min_pred=float(np.min(yp)) if yp.size > 0 else float("nan"),
        max_pred=float(np.max(yp)) if yp.size > 0 else float("nan"),
    )
    return row, dedup


def _build_yearly_comparison(
    dedup_frames: dict[str, pl.DataFrame],
) -> pl.DataFrame:
    """Compute per-year RMSE & QLIKE across primary and baseline models."""
    base = (
        dedup_frames["har_primary"]
        .select(["date", "y_true", pl.col("y_pred").alias("har_primary")])
        .join(
            dedup_frames["har_exp_lvl"].select(["date", pl.col("y_pred").alias("har_exp_lvl")]),
            on="date",
            how="inner",
        )
        .join(
            dedup_frames["har_exp_log"].select(["date", pl.col("y_pred").alias("har_exp_log")]),
            on="date",
            how="inner",
        )
        .join(
            dedup_frames["ewma_rv"].select(["date", pl.col("y_pred").alias("ewma_rv")]),
            on="date",
            how="inner",
        )
        .join(
            dedup_frames["naive_last_rv"].select(
                ["date", pl.col("y_pred").alias("naive_last_rv")]
            ),
            on="date",
            how="inner",
        )
        .with_columns(pl.col("date").dt.year().cast(pl.Int32).alias("year"))
        .sort("date")
    )

    rows: list[dict[str, object]] = []
    for (yr,), grp in base.group_by(["year"], maintain_order=True):
        yt = grp.get_column("y_true").to_numpy()
        rows.append(
            {
                "year": int(yr),
                "n_obs": int(grp.height),
                "mean_true_rv": float(np.mean(yt)),
                "rmse_har_exp_log": compute_rmse(yt, grp.get_column("har_exp_log").to_numpy()),
                "rmse_har_exp_lvl": compute_rmse(yt, grp.get_column("har_exp_lvl").to_numpy()),
                "rmse_ewma": compute_rmse(yt, grp.get_column("ewma_rv").to_numpy()),
                "rmse_naive": compute_rmse(yt, grp.get_column("naive_last_rv").to_numpy()),
                "qlike_har_exp_log": compute_qlike(yt, grp.get_column("har_exp_log").to_numpy()),
                "qlike_har_exp_lvl": compute_qlike(yt, grp.get_column("har_exp_lvl").to_numpy()),
                "qlike_ewma": compute_qlike(yt, grp.get_column("ewma_rv").to_numpy()),
                "qlike_naive": compute_qlike(yt, grp.get_column("naive_last_rv").to_numpy()),
            }
        )
    return pl.DataFrame(rows).sort("year")


def _format_report(
    *,
    first_date: date,
    last_date: date,
    num_days: int,
    estimator: RvEstimatorKind,
    rv_stats: dict[str, tuple[float, float, float]],
    primary_fold_count: int,
    oos_count: int,
    horizon_days: int,
    primary_fold_agg: pl.DataFrame,
    benchmark_rows: tuple[ModelBenchmarkRow, ...],
    yearly_df: pl.DataFrame,
    truncation_passed: bool,
    truncation_cutoff: date | None,
) -> str:
    trunc_str = "PASSED" if truncation_passed else "FAILED"
    cutoff_str = truncation_cutoff.isoformat() if truncation_cutoff else "N/A"
    lines: list[str] = [
        "# Real NSE NIFTY Volatility Model Training & Walk-Forward Evaluation Report",
        "",
        "## Dataset & RV Estimator Overview",
        (
            f"- **Date Span**: `{first_date.isoformat()}` to `{last_date.isoformat()}` "
            f"(`{num_days}` trading days)"
        ),
        (
            f"- **Primary Estimator (`model.yaml`)**: `{estimator.value}` "
            "(rollover-safe near `FUTIDX` OHLC)"
        ),
        (
            f"- **Purged Walk-Forward Geometry**: `{primary_fold_count}` folds | "
            f"`horizon={horizon_days}d` | `purge={horizon_days}d` | "
            f"`embargo={horizon_days}d` | OOS dates: `{oos_count}`"
        ),
        f"- **Causality & Truncation Invariance Check**: `{trunc_str}` (cutoff=`{cutoff_str}`)",
        "",
        "| Daily Estimator (252d ann.) | Mean | Median | Max |",
        "|---|---:|---:|---:|",
    ]
    for est_name, (m_val, med_val, mx_val) in rv_stats.items():
        lines.append(f"| `{est_name}` | `{m_val:.4f}` | `{med_val:.4f}` | `{mx_val:.4f}` |")

    lines.extend(
        [
            "",
            "## Fold-Aggregate Metrics (`run_purged_walk_forward_rv`, Configured Primary Run)",
            "| Model | Fold-Obs | RMSE | QLIKE | MZ Alpha | MZ Beta | MZ R^2 | MZ Wald p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in primary_fold_agg.sort("rmse").iter_rows(named=True):
        lines.append(
            f"| `{r['model_name']}` | {r['n_obs']} | {r['rmse']:.5f} | {r['qlike']:.5f} | "
            f"{r['mz_alpha']:+.4f} | {r['mz_beta']:.4f} | "
            f"{r['mz_r2']:.4f} | {r['mz_wald_pvalue']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Deduplicated Out-of-Sample Comparison (Latest Forecast Per Trading Day)",
            (
                "| Specification | Estimator | Window | N | RMSE | QLIKE | MAE | "
                "MZ Alpha | MZ Beta | MZ R^2 | MZ p | Pred Range |"
            ),
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for b in benchmark_rows:
        lines.append(
            f"| `{b.spec_label}` | `{b.estimator}` | `{b.window_mode}` | {b.n_obs} | "
            f"{b.rmse:.5f} | {b.qlike:.5f} | {b.mae:.5f} | {b.mz_alpha:+.4f} | {b.mz_beta:.4f} | "
            f"{b.mz_r2:.4f} | {b.mz_wald_pvalue:.4f} | `[{b.min_pred:.4f}, {b.max_pred:.4f}]` |"
        )

    lines.extend(
        [
            "",
            "## Yearly Regime Performance (Garman-Klass, Expanding HAR vs Baselines)",
            (
                "| Year | N | Mean RV | RMSE Log-HAR | RMSE Lvl-HAR | RMSE EWMA | RMSE Naive | "
                "QLIKE Log-HAR | QLIKE Lvl-HAR | QLIKE EWMA | QLIKE Naive |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in yearly_df.iter_rows(named=True):
        lines.append(
            f"| {r['year']} | {r['n_obs']} | {r['mean_true_rv']:.4f} | "
            f"{r['rmse_har_exp_log']:.4f} | {r['rmse_har_exp_lvl']:.4f} | "
            f"{r['rmse_ewma']:.4f} | {r['rmse_naive']:.4f} | "
            f"{r['qlike_har_exp_log']:.4f} | {r['qlike_har_exp_lvl']:.4f} | "
            f"{r['qlike_ewma']:.4f} | {r['qlike_naive']:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_real_rv_pipeline(
    *,
    bhavcopy_dir: Path | None = None,
    spot_csv_path: Path | None = None,
    cache_dir: Path | None = None,
    model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH,
    symbol: str = "NIFTY",
    output_dir: Path | None = None,
) -> RealRvPipelineOutput:
    """Train & benchmark HAR-RV and baselines across cached real NSE NIFTY futures OHLC."""
    eff_bhavcopy_dir = nse_fo_bronze_dir() if bhavcopy_dir is None else bhavcopy_dir
    eff_spot_csv = nifty_spot_csv_path() if spot_csv_path is None else spot_csv_path
    model_svc = ForecastModelService(model_config_path=model_config_path)
    mcfg = model_svc.get_model_config()
    eff_est = RvEstimatorKind(mcfg.rv_estimator)

    ohlc = _load_futures_ohlc_from_cache(
        bhavcopy_dir=eff_bhavcopy_dir,
        spot_csv_path=eff_spot_csv,
        cache_dir=cache_dir,
        symbol=symbol,
    )
    dates = [d for d in ohlc.get_column("trade_date").to_list() if isinstance(d, date)]
    if len(dates) != ohlc.height:
        raise ValueError("Non-date value encountered in trade_date column.")

    ohlc_rv_all = compute_ohlc_rv_series(
        ohlc.get_column("open").to_numpy(),
        ohlc.get_column("high").to_numpy(),
        ohlc.get_column("low").to_numpy(),
        ohlc.get_column("close").to_numpy(),
        prev_close_px=ohlc.get_column("prev_close_same_contract").to_numpy(),
        window_days=mcfg.horizon_days,
        trading_days_per_year=252,
    )
    rv_stats: dict[str, tuple[float, float, float]] = {}
    for k_name, arr in (
        ("garman_klass", ohlc_rv_all.garman_klass_daily),
        ("parkinson", ohlc_rv_all.parkinson_daily),
        ("close_to_close", ohlc_rv_all.close_to_close_daily),
    ):
        fin = arr[np.isfinite(arr)]
        rv_stats[k_name] = (
            float(np.mean(fin)),
            float(np.median(fin)),
            float(np.max(fin)),
        )

    daily_rv = select_daily_rv_estimator(
        open_px=ohlc.get_column("open").to_numpy(),
        high_px=ohlc.get_column("high").to_numpy(),
        low_px=ohlc.get_column("low").to_numpy(),
        close_px=ohlc.get_column("close").to_numpy(),
        prev_close_px=ohlc.get_column("prev_close_same_contract").to_numpy(),
        estimator=eff_est,
        trading_days_per_year=252,
    )

    # 1. Configured primary run via ForecastModelService
    primary_eval = model_svc.evaluate_walk_forward(dates=dates, daily_rv=daily_rv)
    primary_fold_agg = primary_eval.metrics_table.filter(pl.col("scope") == "AGGREGATE")

    # 2. Causality / truncation invariance verification directly on real futures data
    cutoff_idx = max(len(dates) // 2, min(len(dates) - 2, mcfg.walk_forward.train_window_days + 90))
    trunc_passed = False
    cutoff_date: date | None = None
    if cutoff_idx < len(dates) - 1:
        cutoff_date = dates[cutoff_idx]
        trunc_eval = model_svc.evaluate_walk_forward(
            dates=dates[: cutoff_idx + 1],
            daily_rv=daily_rv[: cutoff_idx + 1],
        )
        full_prefix = primary_eval.oos_forecast_table.filter(pl.col("date") <= cutoff_date)
        if trunc_eval.oos_forecast_table.height > 0:
            assert_frame_equal(full_prefix, trunc_eval.oos_forecast_table)
            trunc_passed = True

    # 3. Benchmark matrix over exact purged splits
    def _eval_variant(
        *,
        est: RvEstimatorKind,
        expanding: bool,
        log_space: bool,
        min_vol: float,
    ) -> WalkForwardEvaluationOutput:
        rv_var = select_daily_rv_estimator(
            open_px=ohlc.get_column("open").to_numpy(),
            high_px=ohlc.get_column("high").to_numpy(),
            low_px=ohlc.get_column("low").to_numpy(),
            close_px=ohlc.get_column("close").to_numpy(),
            prev_close_px=ohlc.get_column("prev_close_same_contract").to_numpy(),
            estimator=est,
            trading_days_per_year=252,
        )
        wf_cfg = PurgedWalkForwardConfig(
            train_window_days=mcfg.walk_forward.train_window_days,
            test_window_days=mcfg.walk_forward.test_window_days,
            step_days=mcfg.walk_forward.step_days,
            horizon_days=mcfg.horizon_days,
            purge_days=mcfg.walk_forward.purge_days,
            embargo_days=mcfg.walk_forward.embargo_days,
            expanding=expanding,
        )
        har_cfg = HarRvConfig(
            weekly_lag=mcfg.weekly_lag,
            monthly_lag=mcfg.monthly_lag,
            horizon_days=mcfg.horizon_days,
            ridge_alpha=mcfg.ridge_alpha,
            fit_in_log_space=log_space,
            min_forecast_vol=min_vol,
        )
        return run_purged_walk_forward_rv(
            dates=dates,
            daily_rv=rv_var,
            wf_config=wf_cfg,
            har_config=har_cfg,
            allow_partial_final_test=mcfg.allow_partial_final_test,
        )

    eval_exp_log = _eval_variant(
        est=eff_est, expanding=True, log_space=True, min_vol=mcfg.min_forecast_vol
    )
    eval_exp_lvl = _eval_variant(
        est=eff_est, expanding=True, log_space=False, min_vol=1e-4
    )
    eval_roll_log = _eval_variant(
        est=eff_est, expanding=False, log_space=True, min_vol=mcfg.min_forecast_vol
    )
    eval_roll_lvl = _eval_variant(
        est=eff_est, expanding=False, log_space=False, min_vol=1e-4
    )
    eval_pk = _eval_variant(
        est=RvEstimatorKind.PARKINSON,
        expanding=mcfg.expanding_window,
        log_space=mcfg.fit_in_log_space,
        min_vol=mcfg.min_forecast_vol,
    )
    eval_cc = _eval_variant(
        est=RvEstimatorKind.CLOSE_TO_CLOSE,
        expanding=mcfg.expanding_window,
        log_space=mcfg.fit_in_log_space,
        min_vol=mcfg.min_forecast_vol,
    )

    benchmark_rows: list[ModelBenchmarkRow] = []
    dedup_map: dict[str, pl.DataFrame] = {}

    win_mode = "expanding" if mcfg.expanding_window else "rolling"
    _row_p, df_p = _summarize_dedup_oos(
        primary_eval.raw_oos_predictions,
        model_name="har_rv",
        spec_label="HAR-RV (Configured Primary)",
        estimator=eff_est.value,
        window_mode=win_mode,
        fold_count=len(primary_eval.folds),
        horizon_days=mcfg.horizon_days,
    )
    dedup_map["har_primary"] = df_p

    specs = [
        (
            eval_exp_log,
            "har_rv",
            "har_exp_log",
            "HAR-RV (Log, Expanding)",
            eff_est.value,
            "expanding",
        ),
        (
            eval_exp_lvl,
            "har_rv",
            "har_exp_lvl",
            "HAR-RV (Level, Expanding)",
            eff_est.value,
            "expanding",
        ),
        (
            eval_roll_log,
            "har_rv",
            "har_roll_log",
            "HAR-RV (Log, Rolling 252d)",
            eff_est.value,
            "rolling",
        ),
        (
            eval_roll_lvl,
            "har_rv",
            "har_roll_lvl",
            "HAR-RV (Level, Rolling 252d)",
            eff_est.value,
            "rolling",
        ),
        (
            primary_eval,
            "naive_last_rv",
            "naive_last_rv",
            "Naive Last-RV (22d Mean)",
            eff_est.value,
            "causal",
        ),
        (
            primary_eval,
            "ewma_rv",
            "ewma_rv",
            "EWMA Vol Baseline",
            eff_est.value,
            win_mode,
        ),
        (
            eval_pk,
            "har_rv",
            "har_pk",
            "HAR-RV (Configured Spec)",
            "parkinson",
            win_mode,
        ),
        (
            eval_cc,
            "har_rv",
            "har_cc",
            "HAR-RV (Configured Spec)",
            "close_to_close",
            win_mode,
        ),
    ]
    for ev_out, m_name, key, label, est_lbl, win_lbl in specs:
        b_row, d_df = _summarize_dedup_oos(
            ev_out.raw_oos_predictions,
            model_name=m_name,
            spec_label=label,
            estimator=est_lbl,
            window_mode=win_lbl,
            fold_count=len(ev_out.folds),
            horizon_days=mcfg.horizon_days,
        )
        benchmark_rows.append(b_row)
        dedup_map[key] = d_df

    yearly_df = _build_yearly_comparison(dedup_map)
    report_text = _format_report(
        first_date=dates[0],
        last_date=dates[-1],
        num_days=len(dates),
        estimator=eff_est,
        rv_stats=rv_stats,
        primary_fold_count=len(primary_eval.folds),
        oos_count=primary_eval.oos_forecast_table.height,
        horizon_days=mcfg.horizon_days,
        primary_fold_agg=primary_fold_agg,
        benchmark_rows=tuple(benchmark_rows),
        yearly_df=yearly_df,
        truncation_passed=trunc_passed,
        truncation_cutoff=cutoff_date,
    )

    oos_path: Path | None = None
    raw_path: Path | None = None
    metrics_path: Path | None = None
    report_path: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        oos_path = write_oos_forecasts_parquet(
            primary_eval.oos_forecast_table,
            output_dir / "oos_rv_forecasts.parquet",
        )
        raw_path = output_dir / "raw_oos_predictions.parquet"
        primary_eval.raw_oos_predictions.write_parquet(
            raw_path, compression="zstd", use_pyarrow=True
        )
        metrics_path = output_dir / "walk_forward_metrics.parquet"
        primary_eval.metrics_table.write_parquet(
            metrics_path, compression="zstd", use_pyarrow=True
        )
        report_path = output_dir / "real_rv_evaluation_report.md"
        report_path.write_text(report_text, encoding="utf-8")
        logger.info("Saved real RV evaluation artifacts to %s", output_dir)

    return RealRvPipelineOutput(
        primary_eval=primary_eval,
        benchmark_summary=tuple(benchmark_rows),
        yearly_comparison_df=yearly_df,
        truncation_check_passed=trunc_passed,
        truncation_cutoff_date=cutoff_date,
        oos_forecasts_path=oos_path,
        raw_predictions_path=raw_path,
        metrics_path=metrics_path,
        report_path=report_path,
        report_text=report_text,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training & evaluating volatility models on cached NSE data."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Train and benchmark HAR-RV vs baselines on cached NSE bhavcopy data."
    )
    parser.add_argument("--bhavcopy-dir", type=Path, default=nse_fo_bronze_dir())
    parser.add_argument("--spot-csv", type=Path, default=nifty_spot_csv_path())
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG_PATH)
    parser.add_argument("--symbol", type=str, default="NIFTY")
    parser.add_argument("--output-dir", type=Path, default=gold_models_dir() / "har_rv_h21")
    args = parser.parse_args(argv)

    out = run_real_rv_pipeline(
        bhavcopy_dir=args.bhavcopy_dir,
        spot_csv_path=args.spot_csv,
        cache_dir=args.cache_dir,
        model_config_path=args.model_config,
        symbol=args.symbol,
        output_dir=args.output_dir,
    )
    print(out.report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
