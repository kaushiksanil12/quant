"""Real-data validation script: ATM IV vs India VIX, stress windows, & forward_source mix."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.loader import (  # noqa: E402
    DEFAULT_BHAVCOPY_CONFIG_PATH,
    DEFAULT_STRATEGY_CONFIG_PATH,
    load_bhavcopy_config,
    load_strategy_config,
)
from configs.schemas import StrategyConfig  # noqa: E402
from data.bhavcopy.loader import BhavcopyLoader  # noqa: E402
from data.bhavcopy.spot import IndiaVixLoader  # noqa: E402
from data.reference_tables import DEFAULT_REFERENCE_DIR  # noqa: E402
from features.chain_features import (  # noqa: E402
    LiquidityFilterConfig,
    build_daily_features_with_report,
    enrich_chain_with_black76,
)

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


def _compare_iv_col_with_vix(
    daily_features_df: pl.DataFrame,
    vix_df: pl.DataFrame,
    iv_col: str,
) -> VixComparisonStats:
    joined = (
        daily_features_df.select(["trade_date", iv_col])
        .join(vix_df.select(["trade_date", "india_vix"]), on="trade_date", how="inner")
        .drop_nulls()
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

    if joined.height >= 2 and float(np.std(iv_pct)) > 1e-12 and float(np.std(vix)) > 1e-12:
        pearson = float(np.corrcoef(iv_pct, vix)[0, 1])
        sp_res = spearmanr(iv_pct, vix)
        spearman = float(sp_res.statistic)
    else:
        pearson = float("nan")
        spearman = float("nan")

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
    )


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
) -> RealDataValidationReport:
    """Validate real bhavcopy dataset coverage, IV-vs-VIX co-movement, stress, & forward sources."""
    if raw_chain.height == 0:
        raise ValueError("Cannot validate an empty EOD chain frame.")

    eff_filter = filter_config if filter_config is not None else LiquidityFilterConfig()
    enriched = enrich_chain_with_black76(raw_chain, strategy_config)
    daily_feats, _ = build_daily_features_with_report(
        enriched,
        strategy_config,
        min_iv_rank_history_days=20,
        filter_config=eff_filter,
    )

    dates = sorted(
        d for d in raw_chain.get_column("trade_date").unique().to_list() if isinstance(d, date)
    )
    first_d, last_d = dates[0], dates[-1]

    atm_vix: VixComparisonStats | None = None
    cm30_vix: VixComparisonStats | None = None
    if vix_df is not None:
        atm_vix = _compare_iv_col_with_vix(daily_feats, vix_df, "atm_iv")
        cm30_vix = _compare_iv_col_with_vix(daily_feats, vix_df, "cm_30d_atm_iv")

    # Required stress windows: March 2020 and 2022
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
            corr_s = (
                f"{comp.pearson_corr:.4f}" if math.isfinite(comp.pearson_corr) else "N/A"
            )
            sp_s = f"{comp.spearman_corr:.4f}" if math.isfinite(comp.spearman_corr) else "N/A"
            lines.append(
                f"- `{comp.iv_column}` vs `india_vix` (n={comp.n_matched_days}): "
                f"Pearson=`{corr_s}`, Spearman=`{sp_s}`, "
                f"mean_gap(IV-VIX)=`{comp.mean_level_gap_pts:+.2f}` pts, "
                f"median_gap=`{comp.median_level_gap_pts:+.2f}` pts, "
                f"RMSE=`{comp.rmse_pts:.2f}` pts"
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
    loader = BhavcopyLoader(
        bhavcopy_dir=args.bhavcopy_dir,
        spot_csv_path=args.spot_csv,
        bhavcopy_config=bhav_cfg,
        strategy_config=strat_cfg,
        reference_dir=args.reference_dir,
        cache_dir=args.cache_dir,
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
    report = validate_real_data_frame(
        raw_chain,
        strategy_config=strat_cfg,
        vix_df=vix_df,
    )
    print(report.report_text)
    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(report.report_text, encoding="utf-8")
        logger.info("Wrote real-data validation report to %s", args.output_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
