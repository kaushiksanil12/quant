"""Real-data NSE bhavcopy validation pipeline composer."""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.stats import spearmanr

from contracts.models import StrategyConfig
from contracts.processing import LiquidityFilterConfig
from data_loading.bhavcopy import BhavcopyLoader, IndiaVixLoader
from data_loading.config import (
    DEFAULT_BHAVCOPY_CONFIG_PATH,
    DEFAULT_REFERENCE_DIR,
    load_bhavcopy_config,
)
from data_processing.service import DataProcessingService
from models.config import DEFAULT_STRATEGY_CONFIG_PATH, load_strategy_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VixComparisonStats:
    """Correlation and level-gap summary between model IV (%) and India VIX."""

    iv_column: str
    n_matched_days: int
    pearson_corr: float
    spearman_corr: float
    mean_iv_pct: float
    mean_vix: float
    mean_level_gap_pts: float
    median_level_gap_pts: float
    rmse_pts: float
    n_diff_days: int = 0
    daily_diff_pearson_corr: float = float("nan")
    daily_diff_spearman_corr: float = float("nan")
    five_day_diff_pearson_corr: float = float("nan")


@dataclass(frozen=True, slots=True)
class StressPeriodCheck:
    """Coverage check for historical Indian volatility stress regimes."""

    name: str
    start_date: date
    end_date: date
    covered_trading_days: int
    is_covered: bool


@dataclass(frozen=True, slots=True)
class RealDataValidationReport:
    """Complete validation output bundle for real NSE bhavcopy datasets."""

    first_date: date
    last_date: date
    num_trading_days: int
    atm_vix_comparison: VixComparisonStats | None
    cm30_vix_comparison: VixComparisonStats | None
    stress_periods: tuple[StressPeriodCheck, ...]
    forward_source_by_year: pl.DataFrame
    report_text: str
    yearly_vix_breakdown: pl.DataFrame | None = None
    expiry_week_vix_breakdown: pl.DataFrame | None = None


def _safe_pearson(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> float:
    if x.size >= 2 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
        return float(np.corrcoef(x, y)[0, 1])
    return float("nan")


def _safe_spearman(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> float:
    if x.size >= 2 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
        res = spearmanr(x, y)
        return float(res.statistic)
    return float("nan")


def _compare_iv_col_with_vix(
    daily_features_df: pl.DataFrame,
    vix_df: pl.DataFrame,
    iv_col: str,
) -> VixComparisonStats:
    joined = (
        daily_features_df.select(["trade_date", iv_col])
        .join(vix_df.select(["trade_date", "india_vix"]), on="trade_date", how="inner")
        .drop_nulls()
        .sort("trade_date")
        .with_columns((pl.col(iv_col) * 100.0).alias("iv_pct"))
    )
    if joined.height == 0:
        return VixComparisonStats(
            iv_column=iv_col,
            n_matched_days=0,
            pearson_corr=float("nan"),
            spearman_corr=float("nan"),
            mean_iv_pct=float("nan"),
            mean_vix=float("nan"),
            mean_level_gap_pts=float("nan"),
            median_level_gap_pts=float("nan"),
            rmse_pts=float("nan"),
        )

    iv_pct = joined.get_column("iv_pct").to_numpy()
    vix = joined.get_column("india_vix").to_numpy()
    gap = iv_pct - vix
    pearson = _safe_pearson(iv_pct, vix)
    spearman = _safe_spearman(iv_pct, vix)

    if iv_pct.size >= 3:
        d_iv = np.diff(iv_pct)
        d_vix = np.diff(vix)
        diff_pearson = _safe_pearson(d_iv, d_vix)
        diff_spearman = _safe_spearman(d_iv, d_vix)
    else:
        diff_pearson = float("nan")
        diff_spearman = float("nan")

    if iv_pct.size >= 7:
        d5_iv = iv_pct[5:] - iv_pct[:-5]
        d5_vix = vix[5:] - vix[:-5]
        d5_pearson = _safe_pearson(d5_iv, d5_vix)
    else:
        d5_pearson = float("nan")

    return VixComparisonStats(
        iv_column=iv_col,
        n_matched_days=int(joined.height),
        pearson_corr=pearson,
        spearman_corr=spearman,
        mean_iv_pct=float(np.mean(iv_pct)),
        mean_vix=float(np.mean(vix)),
        mean_level_gap_pts=float(np.mean(gap)),
        median_level_gap_pts=float(np.median(gap)),
        rmse_pts=float(np.sqrt(np.mean(gap * gap))),
        n_diff_days=max(0, int(joined.height) - 1),
        daily_diff_pearson_corr=diff_pearson,
        daily_diff_spearman_corr=diff_spearman,
        five_day_diff_pearson_corr=d5_pearson,
    )


def compute_vix_error_breakdowns(
    daily_features_df: pl.DataFrame,
    raw_chain: pl.DataFrame,
    vix_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute IV-vs-VIX correlation & error breakdowns by year and monthly expiry week."""
    monthly_dte_df = (
        raw_chain.filter(
            (pl.col("instrument_type") == "OPTIDX")
            & (pl.col("expiry_type") == "MONTHLY")
            & (pl.col("dte") >= 0)
        )
        .group_by("trade_date")
        .agg(pl.col("dte").min().alias("monthly_dte"))
    )
    base = (
        daily_features_df.select(["trade_date", "atm_iv", "cm_30d_atm_iv"])
        .join(vix_df.select(["trade_date", "india_vix"]), on="trade_date", how="inner")
        .join(monthly_dte_df, on="trade_date", how="left")
        .sort("trade_date")
        .with_columns(
            (pl.col("atm_iv") * 100.0).alias("atm_iv_pct"),
            (pl.col("cm_30d_atm_iv") * 100.0).alias("cm30_iv_pct"),
            (pl.col("atm_iv") * 100.0 - pl.col("atm_iv").shift(1) * 100.0).alias("d_atm"),
            (pl.col("cm_30d_atm_iv") * 100.0 - pl.col("cm_30d_atm_iv").shift(1) * 100.0).alias(
                "d_cm30"
            ),
            (pl.col("india_vix") - pl.col("india_vix").shift(1)).alias("d_vix"),
            pl.col("trade_date").dt.year().cast(pl.Int32).alias("year"),
            pl.when(pl.col("monthly_dte") == 0)
            .then(pl.lit("EXPIRY_DAY (m_dte=0)"))
            .when(pl.col("monthly_dte").is_between(1, 4))
            .then(pl.lit("EXPIRY_WEEK (m_dte 1..4)"))
            .when(pl.col("monthly_dte").is_between(5, 15))
            .then(pl.lit("MID_MONTH (m_dte 5..15)"))
            .otherwise(pl.lit("FAR_MONTH (m_dte > 15)"))
            .alias("expiry_bucket"),
        )
    )

    def _agg_slice(sub: pl.DataFrame, key_name: str, key_val: object) -> dict[str, object]:
        valid_cm = sub.drop_nulls(subset=["cm30_iv_pct", "india_vix"])
        valid_cm_d = valid_cm.drop_nulls(subset=["d_cm30", "d_vix"])
        valid_atm = sub.drop_nulls(subset=["atm_iv_pct", "india_vix"])
        valid_atm_d = valid_atm.drop_nulls(subset=["d_atm", "d_vix"])

        cm_iv = valid_cm.get_column("cm30_iv_pct").to_numpy()
        cm_vx = valid_cm.get_column("india_vix").to_numpy()
        cm_gap = cm_iv - cm_vx
        atm_iv = valid_atm.get_column("atm_iv_pct").to_numpy()
        atm_vx = valid_atm.get_column("india_vix").to_numpy()
        atm_gap = atm_iv - atm_vx

        return {
            key_name: key_val,
            "n_days": int(valid_cm.height),
            "atm_level_corr": _safe_pearson(atm_iv, atm_vx),
            "atm_diff_corr": _safe_pearson(
                valid_atm_d.get_column("d_atm").to_numpy(),
                valid_atm_d.get_column("d_vix").to_numpy(),
            ),
            "atm_mean_gap": float(np.mean(atm_gap)) if atm_gap.size > 0 else float("nan"),
            "atm_rmse": (
                float(np.sqrt(np.mean(atm_gap * atm_gap))) if atm_gap.size > 0 else float("nan")
            ),
            "cm30_level_corr": _safe_pearson(cm_iv, cm_vx),
            "cm30_diff_corr": _safe_pearson(
                valid_cm_d.get_column("d_cm30").to_numpy(),
                valid_cm_d.get_column("d_vix").to_numpy(),
            ),
            "cm30_mean_gap": float(np.mean(cm_gap)) if cm_gap.size > 0 else float("nan"),
            "cm30_rmse": (
                float(np.sqrt(np.mean(cm_gap * cm_gap))) if cm_gap.size > 0 else float("nan")
            ),
        }

    yr_rows = [
        _agg_slice(grp, "year", int(yr))
        for (yr,), grp in base.group_by(["year"], maintain_order=True)
    ]
    yr_df = pl.DataFrame(yr_rows).sort("year") if yr_rows else pl.DataFrame()

    b_rows = [
        _agg_slice(grp, "expiry_bucket", str(bk))
        for (bk,), grp in base.group_by(["expiry_bucket"], maintain_order=True)
    ]
    b_df = pl.DataFrame(b_rows) if b_rows else pl.DataFrame()
    return yr_df, b_df


def compute_forward_source_mix_by_year(enriched_df: pl.DataFrame) -> pl.DataFrame:
    """Compute yearly forward_source mix (FUTIDX / PCP_IMPLIED / CARRY) across active contracts."""
    opts = (
        enriched_df.filter(
            (pl.col("instrument_type") == "OPTIDX")
            & (pl.col("dte") >= 1)
            & pl.col("forward_source").is_not_null()
        )
        .unique(subset=["trade_date", "expiry_date"])
        .with_columns(
            pl.col("trade_date").dt.year().cast(pl.Int32).alias("year"),
            pl.when(pl.col("forward_source") == "CARRY_THEORETICAL")
            .then(pl.lit("CARRY"))
            .otherwise(pl.col("forward_source"))
            .alias("forward_source_bucket"),
        )
    )
    if opts.height == 0:
        return pl.DataFrame(
            schema={
                "year": pl.Int32(),
                "forward_source": pl.String(),
                "expiry_sessions": pl.Int64(),
                "share_pct": pl.Float64(),
            }
        )

    counts = (
        opts.group_by(["year", "forward_source_bucket"])
        .agg(pl.len().cast(pl.Int64).alias("expiry_sessions"))
        .with_columns(
            (
                pl.col("expiry_sessions").cast(pl.Float64)
                * 100.0
                / pl.col("expiry_sessions").sum().over("year").cast(pl.Float64)
            ).alias("share_pct")
        )
        .rename({"forward_source_bucket": "forward_source"})
        .sort(["year", "forward_source"])
    )
    return counts


def validate_real_data_frame(
    raw_chain: pl.DataFrame,
    *,
    strategy_config: StrategyConfig,
    vix_df: pl.DataFrame | None = None,
    filter_config: LiquidityFilterConfig | None = None,
    price_source: Literal["close", "settle_price", "mid"] = "settle_price",
) -> RealDataValidationReport:
    """Validate real bhavcopy dataset coverage, IV-vs-VIX co-movement, stress, & forward sources."""
    if raw_chain.height == 0:
        raise ValueError("Cannot validate an empty EOD chain frame.")

    processing_svc = DataProcessingService()
    eff_filter = filter_config if filter_config is not None else LiquidityFilterConfig()
    enriched = processing_svc.enrich_chain(
        raw_chain, strategy_config, price_source=price_source
    )
    daily_feats, _ = processing_svc.build_daily_features(
        enriched,
        strategy_config,
        price_source=price_source,
        filter_config=eff_filter,
    )

    dates = sorted(
        d for d in raw_chain.get_column("trade_date").unique().to_list() if isinstance(d, date)
    )
    first_d, last_d = dates[0], dates[-1]

    atm_vix: VixComparisonStats | None = None
    cm30_vix: VixComparisonStats | None = None
    yr_vix_df: pl.DataFrame | None = None
    exp_vix_df: pl.DataFrame | None = None
    if vix_df is not None:
        atm_vix = _compare_iv_col_with_vix(daily_feats, vix_df, "atm_iv")
        cm30_vix = _compare_iv_col_with_vix(daily_feats, vix_df, "cm_30d_atm_iv")
        yr_vix_df, exp_vix_df = compute_vix_error_breakdowns(daily_feats, raw_chain, vix_df)

    windows = (
        ("March 2020 (COVID Crash)", date(2020, 3, 1), date(2020, 3, 31)),
        ("2022 (Rate/Geopolitical Vol)", date(2022, 1, 1), date(2022, 12, 31)),
    )
    stress_checks: list[StressPeriodCheck] = []
    for name, s_dt, e_dt in windows:
        cov = sum(1 for d in dates if s_dt <= d <= e_dt)
        is_cov = cov > 0
        if not is_cov:
            logger.warning(
                "Stress period %s [%s..%s] is NOT covered in dataset (0 trading days).",
                name,
                s_dt.isoformat(),
                e_dt.isoformat(),
            )
        stress_checks.append(
            StressPeriodCheck(
                name=name,
                start_date=s_dt,
                end_date=e_dt,
                covered_trading_days=cov,
                is_covered=is_cov,
            )
        )

    fwd_mix = compute_forward_source_mix_by_year(enriched)

    lines: list[str] = [
        "# Real NSE Bhavcopy Validation Report",
        "",
        f"- **Date Span**: `{first_d.isoformat()}` to `{last_d.isoformat()}` "
        f"(`{len(dates)}` trading days)",
        "",
        "## Stress Period Coverage",
    ]
    for sp in stress_checks:
        status = f"COVERED ({sp.covered_trading_days} days)" if sp.is_covered else "MISSING WARNING"
        lines.append(
            f"- **{sp.name}** (`{sp.start_date.isoformat()}..{sp.end_date.isoformat()}`): "
            f"`{status}`"
        )

    lines.extend(["", "## Forward Source Mix By Year (`FUTIDX` / `PCP_IMPLIED` / `CARRY`)"])
    if fwd_mix.height == 0:
        lines.append("- No active options found.")
    else:
        for r in fwd_mix.iter_rows(named=True):
            lines.append(
                f"- `{r['year']}` | `{r['forward_source']}`: "
                f"`{r['expiry_sessions']}` expiry-days (`{r['share_pct']:.1f}%`)"
            )

    lines.extend(["", "## ATM IV vs India VIX"])
    if vix_df is None:
        lines.append("- No India VIX CSV supplied (`--vix-csv`).")
    else:
        for comp in (atm_vix, cm30_vix):
            assert comp is not None
            corr_s = f"{comp.pearson_corr:.4f}" if math.isfinite(comp.pearson_corr) else "N/A"
            sp_s = f"{comp.spearman_corr:.4f}" if math.isfinite(comp.spearman_corr) else "N/A"
            d_corr = (
                f"{comp.daily_diff_pearson_corr:.4f}"
                if math.isfinite(comp.daily_diff_pearson_corr)
                else "N/A"
            )
            d_sp = (
                f"{comp.daily_diff_spearman_corr:.4f}"
                if math.isfinite(comp.daily_diff_spearman_corr)
                else "N/A"
            )
            d5_corr = (
                f"{comp.five_day_diff_pearson_corr:.4f}"
                if math.isfinite(comp.five_day_diff_pearson_corr)
                else "N/A"
            )
            lines.append(
                f"- `{comp.iv_column}` vs `india_vix` (n={comp.n_matched_days}): "
                f"Level Pearson=`{corr_s}`, Spearman=`{sp_s}`, "
                f"Daily-Diff Pearson=`{d_corr}`, Daily-Diff Spearman=`{d_sp}`, "
                f"5d-Diff Pearson=`{d5_corr}`, "
                f"mean_gap(IV-VIX)=`{comp.mean_level_gap_pts:+.2f}` pts, "
                f"median_gap=`{comp.median_level_gap_pts:+.2f}` pts, "
                f"RMSE=`{comp.rmse_pts:.2f}` pts"
            )

        if yr_vix_df is not None and yr_vix_df.height > 0:
            lines.extend(
                [
                    "",
                    "### IV vs India VIX Error Breakdown By Year",
                    "| Year | N | ATM Lvl | ATM Diff | ATM Gap | ATM RMSE | "
                    "CM30 Lvl | CM30 Diff | CM30 Gap | CM30 RMSE |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in yr_vix_df.iter_rows(named=True):
                lines.append(
                    f"| {row['year']} | {row['n_days']} | "
                    f"{row['atm_level_corr']:.3f} | {row['atm_diff_corr']:.3f} | "
                    f"{row['atm_mean_gap']:+.2f} | {row['atm_rmse']:.2f} | "
                    f"{row['cm30_level_corr']:.3f} | {row['cm30_diff_corr']:.3f} | "
                    f"{row['cm30_mean_gap']:+.2f} | {row['cm30_rmse']:.2f} |"
                )

        if exp_vix_df is not None and exp_vix_df.height > 0:
            lines.extend(
                [
                    "",
                    "### IV vs India VIX Breakdown By Monthly Expiry Cycle",
                    "| Expiry Bucket | N | ATM Lvl | ATM Diff | ATM Gap | ATM RMSE | "
                    "CM30 Lvl | CM30 Diff | CM30 Gap | CM30 RMSE |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in exp_vix_df.iter_rows(named=True):
                lines.append(
                    f"| {row['expiry_bucket']} | {row['n_days']} | "
                    f"{row['atm_level_corr']:.3f} | {row['atm_diff_corr']:.3f} | "
                    f"{row['atm_mean_gap']:+.2f} | {row['atm_rmse']:.2f} | "
                    f"{row['cm30_level_corr']:.3f} | {row['cm30_diff_corr']:.3f} | "
                    f"{row['cm30_mean_gap']:+.2f} | {row['cm30_rmse']:.2f} |"
                )

    report_text = "\n".join(lines) + "\n"
    return RealDataValidationReport(
        first_date=first_d,
        last_date=last_d,
        num_trading_days=len(dates),
        atm_vix_comparison=atm_vix,
        cm30_vix_comparison=cm30_vix,
        stress_periods=tuple(stress_checks),
        forward_source_by_year=fwd_mix,
        report_text=report_text,
        yearly_vix_breakdown=yr_vix_df,
        expiry_week_vix_breakdown=exp_vix_df,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint validating a real NSE F&O bhavcopy archive + spot + India VIX."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Validate real NSE bhavcopy dataset against India VIX, stress regimes, & fwds."
    )
    parser.add_argument("--bhavcopy-dir", type=Path, required=True)
    parser.add_argument("--spot-csv", type=Path, default=None)
    parser.add_argument("--vix-csv", type=Path, default=None)
    parser.add_argument("--bhavcopy-config", type=Path, default=DEFAULT_BHAVCOPY_CONFIG_PATH)
    parser.add_argument("--strategy-config", type=Path, default=DEFAULT_STRATEGY_CONFIG_PATH)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--symbol", type=str, default="NIFTY")
    parser.add_argument("--output-report", type=Path, default=None)
    args = parser.parse_args(argv)

    bhav_cfg = load_bhavcopy_config(args.bhavcopy_config)
    strat_cfg = load_strategy_config(args.strategy_config)
    processing_svc = DataProcessingService()
    loader = BhavcopyLoader(
        bhavcopy_dir=args.bhavcopy_dir,
        spot_csv_path=args.spot_csv,
        bhavcopy_config=bhav_cfg,
        strategy_config=strat_cfg,
        reference_dir=args.reference_dir,
        cache_dir=args.cache_dir,
        quality_checker=processing_svc,
    )
    d_start, d_end = loader.available_date_range(args.symbol)
    raw_chain = loader.load_eod_chain(d_start, d_end, symbol=args.symbol)
    if loader.last_coverage_summary is not None:
        print(loader.last_coverage_summary.format_banner())

    vix_df = (
        IndiaVixLoader(bhav_cfg.india_vix).load(args.vix_csv)
        if args.vix_csv is not None
        else None
    )
    val_price_src: Literal["close", "settle_price"] = (
        "settle_price" if bhav_cfg.reference_price_mode == "SETTLE" else "close"
    )
    report = validate_real_data_frame(
        raw_chain,
        strategy_config=strat_cfg,
        vix_df=vix_df,
        price_source=val_price_src,
    )
    print(report.report_text)
    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(report.report_text, encoding="utf-8")
        logger.info("Wrote real-data validation report to %s", args.output_report)
    return 0
