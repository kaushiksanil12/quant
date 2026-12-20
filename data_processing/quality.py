"""Per-load NSE F&O bhavcopy data-quality gate, logging, and Parquet persistence."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from contracts.market_data import InstrumentType, OptionType, ReferenceTables
from contracts.processing import (
    BhavcopyQualityConfig,
    BhavcopyQualityReport,
    DataQualityGateError,
)
from data_processing.pricing import implied_volatility_black76

logger = logging.getLogger(__name__)


def _expected_trading_days(
    start_date: date,
    end_date: date,
    holidays: frozenset[date],
) -> list[date]:
    days: list[date] = []
    curr = start_date
    while curr <= end_date:
        if curr.weekday() < 5 and curr not in holidays:
            days.append(curr)
        curr += timedelta(days=1)
    return days


def _add_anomaly_rows(
    out_rows: list[dict[str, object]],
    frame: pl.DataFrame,
    *,
    check_name: str,
    reason: str,
    detail_col: str | None = None,
) -> None:
    if frame.height == 0:
        return
    for row in frame.iter_rows(named=True):
        detail = str(row[detail_col]) if detail_col and detail_col in row else reason
        out_rows.append(
            {
                "trade_date": row["trade_date"],
                "contract_symbol": str(row.get("contract_symbol", "")),
                "check_name": check_name,
                "reason": reason,
                "detail": detail,
            }
        )


def _compute_daily_parity_and_iv_stats(
    valid_df: pl.DataFrame,
    *,
    ref_tables: ReferenceTables,
    quality_cfg: BhavcopyQualityConfig,
    reference_price_mode: str,
    dividend_yield: float,
    calendar_days_per_year: int,
    anomalies_out: list[dict[str, object]],
) -> dict[date, tuple[int, int, int, float]]:
    """Evaluate per-day put-call parity violations and Black-76 IV solver failures."""
    if valid_df.height == 0:
        return {}

    ref_col = "settle_price" if reference_price_mode == "SETTLE" else "close"
    results: dict[date, tuple[int, int, int, float]] = {}

    for (td_raw,), day_df in valid_df.group_by(["trade_date"], maintain_order=True):
        assert isinstance(td_raw, date)
        r_rate = ref_tables.resolve_risk_free_rate_on_date(td_raw)

        opts = day_df.filter(
            (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
            & (pl.col("dte") >= 1)
            & (pl.col(ref_col) > 0.0)
        )
        if opts.height == 0:
            results[td_raw] = (0, 0, 0, 0.0)
            continue

        # 1. Determine reference forward per expiry: FUTIDX first, else parity median, else carry
        fut_fwds = (
            day_df.filter(pl.col("instrument_type") == InstrumentType.FUTIDX.value)
            .group_by("expiry_date")
            .agg(pl.col(ref_col).first().alias("fut_fwd"))
        )

        # Pair active CE/PE by (expiry_date, strike_price)
        calls = opts.filter(pl.col("option_type") == OptionType.CE.value).select(
            "expiry_date",
            "strike_price",
            "contract_symbol",
            pl.col(ref_col).alias("call_px"),
            pl.col("volume_contracts").alias("call_vol"),
            "dte",
            "underlying_spot",
        )
        puts = opts.filter(pl.col("option_type") == OptionType.PE.value).select(
            "expiry_date",
            "strike_price",
            pl.col(ref_col).alias("put_px"),
            pl.col("volume_contracts").alias("put_vol"),
        )
        pairs = calls.join(puts, on=["expiry_date", "strike_price"], how="inner").with_columns(
            (pl.col("dte").cast(pl.Float64) / float(calendar_days_per_year)).alias("t_years")
        )
        pairs = pairs.join(fut_fwds, on="expiry_date", how="left").with_columns(
            (
                pl.col("strike_price")
                + ((r_rate * pl.col("t_years")).exp() * (pl.col("call_px") - pl.col("put_px")))
            ).alias("pair_implied_fwd"),
            (
                pl.col("underlying_spot")
                * (((r_rate - dividend_yield) * pl.col("t_years")).exp())
            ).alias("carry_fwd"),
        )

        exp_median_fwd = (
            pairs.filter((pl.col("call_vol") > 0) & (pl.col("put_vol") > 0))
            .group_by("expiry_date")
            .agg(pl.col("pair_implied_fwd").median().alias("pcp_med_fwd"))
        )
        pairs = pairs.join(exp_median_fwd, on="expiry_date", how="left").with_columns(
            pl.coalesce(["fut_fwd", "pcp_med_fwd", "carry_fwd"]).alias("ref_fwd")
        )

        # Put-call parity check on liquid active pairs (never mutates prices)
        liquid_pairs = pairs.filter((pl.col("call_vol") > 0) & (pl.col("put_vol") > 0))
        parity_viol_count = 0
        if liquid_pairs.height > 0:
            checked_pairs = liquid_pairs.with_columns(
                (
                    (pl.col("call_px") - pl.col("put_px"))
                    - (
                        (-r_rate * pl.col("t_years")).exp()
                        * (pl.col("ref_fwd") - pl.col("strike_price"))
                    )
                )
                .abs()
                .alias("parity_residual"),
                pl.max_horizontal(
                    pl.lit(quality_cfg.parity_violation_abs_inr_tol),
                    pl.col("underlying_spot") * quality_cfg.parity_violation_pct_tol,
                ).alias("parity_tol"),
            )
            bad_parity = checked_pairs.filter(pl.col("parity_residual") > pl.col("parity_tol"))
            parity_viol_count = bad_parity.height
            if parity_viol_count > 0:
                logger.warning(
                    "Put-call parity violations on %s: %d pair(s) exceeded tolerance.",
                    td_raw.isoformat(),
                    parity_viol_count,
                )
                bad_parity_detail = bad_parity.with_columns(
                    pl.lit(td_raw).alias("trade_date"),
                    pl.format(
                        "expiry={} strike={} |residual|={}",
                        pl.col("expiry_date"),
                        pl.col("strike_price"),
                        pl.col("parity_residual").round(2),
                    ).alias("detail"),
                )
                _add_anomaly_rows(
                    anomalies_out,
                    bad_parity_detail,
                    check_name="PUT_CALL_PARITY_VIOLATION",
                    reason="Call-put parity residual exceeds configured tolerance",
                    detail_col="detail",
                )

        # 2. IV solver failure rate per day
        exp_ref_fwds = (
            pairs.select(["expiry_date", "ref_fwd"])
            .unique(subset=["expiry_date"])
            .join(fut_fwds, on="expiry_date", how="full", coalesce=True)
            .with_columns(pl.coalesce(["fut_fwd", "ref_fwd"]).alias("expiry_fwd"))
            .select(["expiry_date", "expiry_fwd"])
        )
        opts_with_fwd = opts.join(exp_ref_fwds, on="expiry_date", how="left").with_columns(
            (pl.col("dte").cast(pl.Float64) / float(calendar_days_per_year)).alias("t_years"),
        ).with_columns(
            pl.coalesce(
                [
                    pl.col("expiry_fwd"),
                    pl.col("underlying_spot")
                    * (((r_rate - dividend_yield) * pl.col("t_years")).exp()),
                ]
            ).alias("model_fwd")
        )

        # Check all non-zero-volume active options (or all positive active options if zero vol)
        iv_eval_opts = opts_with_fwd.filter(pl.col("volume_contracts") > 0)
        if iv_eval_opts.height == 0:
            iv_eval_opts = opts_with_fwd

        px_arr = iv_eval_opts.get_column(ref_col).to_numpy()
        fwd_arr = iv_eval_opts.get_column("model_fwd").to_numpy()
        k_arr = iv_eval_opts.get_column("strike_price").to_numpy()
        t_arr = iv_eval_opts.get_column("t_years").to_numpy()
        is_c_arr = (iv_eval_opts.get_column("option_type") == OptionType.CE.value).to_numpy()

        solved_ivs = implied_volatility_black76(
            market_price=px_arr,
            forward=fwd_arr,
            strike=k_arr,
            time_to_expiry_years=t_arr,
            risk_free_rate=r_rate,
            is_call=is_c_arr,
        )
        n_active = int(iv_eval_opts.height)
        n_fail = int(np.sum(~np.isfinite(solved_ivs)))
        fail_rate = float(n_fail) / float(n_active) if n_active > 0 else 0.0

        if n_fail > 0:
            fail_mask = pl.Series("_iv_fail", ~np.isfinite(solved_ivs))
            fail_rows = iv_eval_opts.filter(fail_mask).with_columns(
                pl.format(
                    "px={} fwd={} strike={}",
                    pl.col(ref_col),
                    pl.col("model_fwd").round(2),
                    pl.col("strike_price"),
                ).alias("detail")
            )
            _add_anomaly_rows(
                anomalies_out,
                fail_rows,
                check_name="IV_SOLVER_FAILURE",
                reason="Black-76 implied volatility solver returned NaN / arbitrage violation",
                detail_col="detail",
            )

        results[td_raw] = (parity_viol_count, n_active, n_fail, fail_rate)

    return results


def evaluate_bhavcopy_quality(
    candidate_df: pl.DataFrame,
    *,
    ref_tables: ReferenceTables,
    quality_cfg: BhavcopyQualityConfig,
    reference_price_mode: str,
    dividend_yield: float = 0.012,
    calendar_days_per_year: int = 365,
    expected_start_date: date | None = None,
    expected_end_date: date | None = None,
    report_dir: Path | None = None,
    raise_on_failure_threshold: bool = True,
) -> BhavcopyQualityReport:
    """Run all 7 bhavcopy data-quality checks, log counts & reasons, and persist Parquet reports."""
    anomalies_rows: list[dict[str, object]] = []

    if candidate_df.height == 0:
        empty_summary = pl.DataFrame(
            schema={
                "trade_date": pl.Date(),
                "total_rows": pl.Int64(),
                "valid_rows": pl.Int64(),
                "opt_rows": pl.Int64(),
                "fut_rows": pl.Int64(),
                "duplicate_contract_rows": pl.Int64(),
                "zero_settle_rows": pl.Int64(),
                "stale_settle_rows": pl.Int64(),
                "zero_volume_option_rows": pl.Int64(),
                "negative_price_rows": pl.Int64(),
                "zero_price_rows": pl.Int64(),
                "ohlc_violation_rows": pl.Int64(),
                "settle_close_anomaly_rows": pl.Int64(),
                "oi_jump_outlier_rows": pl.Int64(),
                "parity_violation_rows": pl.Int64(),
                "parity_flagged": pl.Boolean(),
                "iv_active_opt_count": pl.Int64(),
                "iv_solver_failures": pl.Int64(),
                "iv_solver_failure_rate": pl.Float64(),
                "quality_gate_passed": pl.Boolean(),
            }
        )
        empty_anom = pl.DataFrame(
            schema={
                "trade_date": pl.Date(),
                "contract_symbol": pl.String(),
                "check_name": pl.String(),
                "reason": pl.String(),
                "detail": pl.String(),
            }
        )
        return BhavcopyQualityReport(
            clean_df=candidate_df,
            daily_summary_df=empty_summary,
            anomalies_df=empty_anom,
            missing_trading_dates=(),
            dropped_dates=(),
            daily_report_parquet_path=None,
            anomalies_parquet_path=None,
        )

    present_dates = sorted(
        d for d in candidate_df.get_column("trade_date").unique().to_list() if isinstance(d, date)
    )
    win_start = expected_start_date if expected_start_date is not None else present_dates[0]
    win_end = expected_end_date if expected_end_date is not None else present_dates[-1]
    expected_days = _expected_trading_days(win_start, win_end, ref_tables.holidays)
    present_set = set(present_dates)
    missing_dates = tuple(d for d in expected_days if d not in present_set)
    if missing_dates:
        logger.warning(
            "Missing %d expected NSE trading day(s) in [%s..%s]: %s",
            len(missing_dates),
            win_start.isoformat(),
            win_end.isoformat(),
            [d.isoformat() for d in missing_dates[:20]],
        )
        for m_date in missing_dates:
            anomalies_rows.append(
                {
                    "trade_date": m_date,
                    "contract_symbol": "",
                    "check_name": "MISSING_TRADING_DAY",
                    "reason": "Expected non-holiday weekday missing from bhavcopy archive",
                    "detail": f"missing_date={m_date.isoformat()}",
                }
            )

    # Row-level checks (all strictly flag / log before any schema quarantine)
    with_flags = candidate_df.with_row_index("_row_idx").with_columns(
        pl.struct(["trade_date", "contract_symbol"])
        .is_duplicated()
        .alias("_is_dup_any"),
        (
            pl.col("_row_idx")
            != pl.col("_row_idx").min().over(["trade_date", "contract_symbol"])
        ).alias("_is_dup_extra"),
        (
            (pl.col("open") < 0.0)
            | (pl.col("high") < 0.0)
            | (pl.col("low") < 0.0)
            | (pl.col("close") < 0.0)
            | (pl.col("settle_price") < 0.0)
            | (pl.col("bid") < 0.0)
            | (pl.col("ask") < 0.0)
        ).alias("_is_negative_price"),
        ((pl.col("close") <= 0.0) | (pl.col("settle_price") <= 0.0)).alias("_is_zero_price"),
        (pl.col("settle_price") <= 0.0).alias("_is_zero_settle"),
        (
            (pl.col("volume_contracts") == 0)
            & (pl.col("open") == pl.col("high"))
            & (pl.col("high") == pl.col("low"))
        ).alias("_is_stale_settle"),
        (
            (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
            & (pl.col("volume_contracts") == 0)
        ).alias("_is_zero_vol_opt"),
        (
            (pl.col("volume_contracts") == 0)
            & (pl.col("open") == 0.0)
            & (pl.col("high") == 0.0)
            & (pl.col("low") == 0.0)
            & (pl.col("close") > 0.0)
        ).alias("_is_untraded_zero_ohlc"),
        (
            (pl.col("dte") < 0)
            | (
                ~(
                    (pl.col("volume_contracts") == 0)
                    & (pl.col("open") == 0.0)
                    & (pl.col("high") == 0.0)
                    & (pl.col("low") == 0.0)
                    & (pl.col("close") > 0.0)
                )
                & (
                    (pl.col("low") > pl.min_horizontal("open", "close"))
                    | (pl.col("high") < pl.max_horizontal("open", "close"))
                )
            )
            | (pl.col("high") < pl.col("low"))
            | (pl.col("ask") < pl.col("bid"))
        ).alias("_is_ohlc_bad"),
        (
            (pl.col("dte") >= 1)
            & (pl.col("close") > 0.0)
            & (
                (pl.col("settle_price") - pl.col("close")).abs() / pl.col("close")
                > quality_cfg.max_settle_vs_close_pct_diff
            )
        ).alias("_is_settle_close_diff"),
        pl.max_horizontal(
            pl.lit(0, dtype=pl.Int64),
            pl.col("open_interest_contracts") - pl.col("oi_change_contracts"),
        ).alias("_prev_oi"),
    ).with_columns(
        (
            (pl.col("_prev_oi") >= quality_cfg.min_oi_base_contracts)
            & (
                pl.col("oi_change_contracts").abs().cast(pl.Float64)
                / pl.col("_prev_oi").cast(pl.Float64)
                > quality_cfg.max_oi_jump_multiple
            )
        ).alias("_is_oi_jump")
    )

    for col_flag, check_name, reason in (
        ("_is_dup_extra", "DUPLICATE_CONTRACT", "Duplicate (trade_date, contract_symbol) row"),
        ("_is_negative_price", "NEGATIVE_PRICE", "Negative OHLC/settle/quote price"),
        ("_is_ohlc_bad", "OHLC_VIOLATION", "OHLC or bid/ask ordering invariant violated"),
        ("_is_settle_close_diff", "SETTLE_CLOSE_DIVERGENCE", "Settle vs close diverges beyond tol"),
        ("_is_oi_jump", "OI_JUMP_OUTLIER", "Single-day OI change exceeds jump multiple"),
    ):
        flagged = with_flags.filter(pl.col(col_flag))
        if flagged.height > 0:
            logger.warning(
                "Data-quality flag %s: %d row(s) (%s)",
                check_name,
                flagged.height,
                reason,
            )
            _add_anomaly_rows(anomalies_rows, flagged, check_name=check_name, reason=reason)

    zero_settle_total = int(with_flags.filter(pl.col("_is_zero_settle")).height)
    stale_settle_total = int(with_flags.filter(pl.col("_is_stale_settle")).height)
    zero_vol_total = int(with_flags.filter(pl.col("_is_zero_vol_opt")).height)
    untraded_zero_ohlc = with_flags.filter(pl.col("_is_untraded_zero_ohlc"))
    if untraded_zero_ohlc.height > 0:
        logger.info(
            "Explicit OHLC carry: %d untraded (volume=0) row(s) had open=high=low=0 with close>0; "
            "setting open/high/low=close to preserve open interest while logging audit entries.",
            untraded_zero_ohlc.height,
        )
        _add_anomaly_rows(
            anomalies_rows,
            untraded_zero_ohlc,
            check_name="ZERO_OHLC_CARRIED_CLOSE",
            reason="Untraded strike had open=high=low=0; carried close into OHLC with audit log",
        )

    if zero_settle_total > 0 or stale_settle_total > 0 or zero_vol_total > 0:
        logger.info(
            "Liquidity/settle flags across batch: zero_settle=%d, stale_settle=%d, zero_vol_opt=%d",
            zero_settle_total,
            stale_settle_total,
            zero_vol_total,
        )

    schema_invalid_expr = (
        pl.col("_is_dup_extra") | pl.col("_is_negative_price") | pl.col("_is_ohlc_bad")
    )
    schema_bad_count = int(with_flags.filter(schema_invalid_expr).height)
    if schema_bad_count > 0:
        if not quality_cfg.quarantine_schema_anomalies:
            raise DataQualityGateError(
                f"Detected {schema_bad_count} row(s) violating duplicate/negative/OHLC schema "
                "invariants with quarantine_schema_anomalies=False."
            )
        logger.warning(
            "Quarantining %d schema-invalid row(s) (duplicates/negative/OHLC violations) from "
            "clean output; full details logged to quality_anomalies.parquet.",
            schema_bad_count,
        )
        clean_with_flags = with_flags.filter(~schema_invalid_expr)
    else:
        clean_with_flags = with_flags

    clean_with_flags = clean_with_flags.with_columns(
        pl.when(pl.col("_is_untraded_zero_ohlc"))
        .then(pl.col("close"))
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when(pl.col("_is_untraded_zero_ohlc"))
        .then(pl.col("close"))
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.col("_is_untraded_zero_ohlc"))
        .then(pl.col("close"))
        .otherwise(pl.col("low"))
        .alias("low"),
    )

    clean_df = clean_with_flags.select(candidate_df.columns)

    # Parity & IV failure rate checks on non-schema-broken rows
    parity_iv_map = _compute_daily_parity_and_iv_stats(
        clean_df,
        ref_tables=ref_tables,
        quality_cfg=quality_cfg,
        reference_price_mode=reference_price_mode,
        dividend_yield=dividend_yield,
        calendar_days_per_year=calendar_days_per_year,
        anomalies_out=anomalies_rows,
    )

    per_day_agg = (
        with_flags.group_by("trade_date")
        .agg(
            pl.len().cast(pl.Int64).alias("total_rows"),
            (~schema_invalid_expr).sum().cast(pl.Int64).alias("valid_rows"),
            (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
            .sum()
            .cast(pl.Int64)
            .alias("opt_rows"),
            (pl.col("instrument_type") == InstrumentType.FUTIDX.value)
            .sum()
            .cast(pl.Int64)
            .alias("fut_rows"),
            pl.col("_is_dup_extra").sum().cast(pl.Int64).alias("duplicate_contract_rows"),
            pl.col("_is_zero_settle").sum().cast(pl.Int64).alias("zero_settle_rows"),
            pl.col("_is_stale_settle").sum().cast(pl.Int64).alias("stale_settle_rows"),
            pl.col("_is_zero_vol_opt").sum().cast(pl.Int64).alias("zero_volume_option_rows"),
            pl.col("_is_negative_price").sum().cast(pl.Int64).alias("negative_price_rows"),
            pl.col("_is_zero_price").sum().cast(pl.Int64).alias("zero_price_rows"),
            pl.col("_is_ohlc_bad").sum().cast(pl.Int64).alias("ohlc_violation_rows"),
            pl.col("_is_settle_close_diff")
            .sum()
            .cast(pl.Int64)
            .alias("settle_close_anomaly_rows"),
            pl.col("_is_oi_jump").sum().cast(pl.Int64).alias("oi_jump_outlier_rows"),
        )
        .sort("trade_date")
    )

    summary_rows: list[dict[str, Any]] = []
    dropped_dates_list: list[date] = []
    breached_iv_days: list[tuple[date, float, int, int]] = []

    for row in per_day_agg.iter_rows(named=True):
        td_val = row["trade_date"]
        assert isinstance(td_val, date)
        if int(row["valid_rows"]) == 0:
            dropped_dates_list.append(td_val)

        p_viol, iv_act, iv_fail, iv_rate = parity_iv_map.get(td_val, (0, 0, 0, 0.0))
        iv_ok = not (iv_act > 0 and iv_rate > quality_cfg.max_iv_solver_failure_rate)
        if not iv_ok:
            breached_iv_days.append((td_val, iv_rate, iv_fail, iv_act))

        row_out = dict(row)
        row_out["parity_violation_rows"] = int(p_viol)
        row_out["parity_flagged"] = bool(p_viol > 0)
        row_out["iv_active_opt_count"] = int(iv_act)
        row_out["iv_solver_failures"] = int(iv_fail)
        row_out["iv_solver_failure_rate"] = float(iv_rate)
        row_out["quality_gate_passed"] = bool(iv_ok and int(row["valid_rows"]) > 0)
        summary_rows.append(row_out)

    daily_summary_df = pl.DataFrame(
        summary_rows,
        schema={
            "trade_date": pl.Date(),
            "total_rows": pl.Int64(),
            "valid_rows": pl.Int64(),
            "opt_rows": pl.Int64(),
            "fut_rows": pl.Int64(),
            "duplicate_contract_rows": pl.Int64(),
            "zero_settle_rows": pl.Int64(),
            "stale_settle_rows": pl.Int64(),
            "zero_volume_option_rows": pl.Int64(),
            "negative_price_rows": pl.Int64(),
            "zero_price_rows": pl.Int64(),
            "ohlc_violation_rows": pl.Int64(),
            "settle_close_anomaly_rows": pl.Int64(),
            "oi_jump_outlier_rows": pl.Int64(),
            "parity_violation_rows": pl.Int64(),
            "parity_flagged": pl.Boolean(),
            "iv_active_opt_count": pl.Int64(),
            "iv_solver_failures": pl.Int64(),
            "iv_solver_failure_rate": pl.Float64(),
            "quality_gate_passed": pl.Boolean(),
        },
    )

    anomalies_schema: dict[str, pl.DataType] = {
        "trade_date": pl.Date(),
        "contract_symbol": pl.String(),
        "check_name": pl.String(),
        "reason": pl.String(),
        "detail": pl.String(),
    }
    anomalies_df = (
        pl.DataFrame(anomalies_rows, schema=anomalies_schema).sort(
            ["trade_date", "check_name", "contract_symbol"]
        )
        if anomalies_rows
        else pl.DataFrame(schema=anomalies_schema)
    )

    daily_path: Path | None = None
    anom_path: Path | None = None
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        daily_path = report_dir / "daily_quality_report.parquet"
        anom_path = report_dir / "quality_anomalies.parquet"
        daily_summary_df.write_parquet(daily_path, compression="zstd", use_pyarrow=True)
        anomalies_df.write_parquet(anom_path, compression="zstd", use_pyarrow=True)
        logger.info(
            "Wrote bhavcopy quality reports (%d days, %d anomalies) to %s",
            daily_summary_df.height,
            anomalies_df.height,
            report_dir,
        )

    if breached_iv_days and raise_on_failure_threshold:
        details = ", ".join(
            f"{d.isoformat()}={rate:.1%} ({fail}/{act})" for d, rate, fail, act in breached_iv_days
        )
        logger.error(
            "Data-quality gate STOPPED load: IV failure rate threshold exceeded: %s",
            details,
        )
        raise DataQualityGateError(
            f"IV solver failure rate exceeded max_iv_solver_failure_rate "
            f"({quality_cfg.max_iv_solver_failure_rate:.1%}) on day(s): {details}."
        )

    return BhavcopyQualityReport(
        clean_df=clean_df,
        daily_summary_df=daily_summary_df,
        anomalies_df=anomalies_df,
        missing_trading_dates=missing_dates,
        dropped_dates=tuple(sorted(dropped_dates_list)),
        daily_report_parquet_path=daily_path,
        anomalies_parquet_path=anom_path,
    )
