"""Live tick bid/ask spread sampler and costs.yaml calibration reporter.

Depends strictly on ``contracts/`` and ``spreads.config`` (zero cross-imports into
``backtest/`` or broker adapter packages).
"""

from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from backend.broker.spreads.config import SpreadsConfig, load_spreads_config
from core.contracts.config_base import ConfigLoadError, read_yaml_mapping
from core.contracts.execution import CostConfig, CostScheduleVersion
from core.contracts.paths import CONFIGS_DOMAIN_DIR, gold_spreads_dir, spread_samples_silver_dir

logger = logging.getLogger(__name__)
_IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")
_DEFAULT_COSTS_PATH = CONFIGS_DOMAIN_DIR / "costs.yaml"


class TickFrameLoader(Protocol):
    """Minimal protocol satisfied by ``TickParquetStore`` without importing broker adapters."""

    def load_ticks(self, *, trade_date: date | None = None) -> pl.DataFrame:
        """Load saved L1 market ticks into a Polars DataFrame."""
        ...


SPREAD_SAMPLE_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date(),
    "received_at_ist": pl.Datetime("us"),
    "exchange_time_ist": pl.Datetime("us"),
    "instrument_kind": pl.String(),
    "instrument_bucket": pl.String(),
    "time_bucket_ist": pl.String(),
    "trading_symbol": pl.String(),
    "instrument_token": pl.String(),
    "expiry_date": pl.Date(),
    "strike_price": pl.Float64(),
    "option_type": pl.String(),
    "spot_at_tick": pl.Float64(),
    "moneyness_pts": pl.Float64(),
    "bid": pl.Float64(),
    "ask": pl.Float64(),
    "bid_qty": pl.Int64(),
    "ask_qty": pl.Int64(),
    "mid_price": pl.Float64(),
    "spread_abs": pl.Float64(),
    "spread_bps": pl.Float64(),
    "half_spread_bps": pl.Float64(),
    "is_valid_quote": pl.Boolean(),
    "flag_reason": pl.String(),
}

SPREAD_SUMMARY_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date(),
    "instrument_bucket": pl.String(),
    "time_bucket_ist": pl.String(),
    "total_quotes": pl.Int64(),
    "valid_quotes": pl.Int64(),
    "unique_symbols": pl.Int64(),
    "zero_or_crossed_count": pl.Int64(),
    "stale_count": pl.Int64(),
    "mean_spread_abs": pl.Float64(),
    "mean_spread_bps": pl.Float64(),
    "median_spread_bps": pl.Float64(),
    "p75_spread_bps": pl.Float64(),
    "p90_spread_bps": pl.Float64(),
    "p95_spread_bps": pl.Float64(),
    "max_spread_bps": pl.Float64(),
    "mean_half_spread_bps": pl.Float64(),
    "median_half_spread_bps": pl.Float64(),
    "mean_bid_qty": pl.Float64(),
    "mean_ask_qty": pl.Float64(),
}


def _normalize_naive_ist(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(_IST_ZONE).replace(tzinfo=None)


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _resolve_cost_schedule_from_yaml(
    as_of_date: date,
    costs_yaml_path: Path = _DEFAULT_COSTS_PATH,
) -> CostScheduleVersion:
    raw = read_yaml_mapping(costs_yaml_path)
    cfg = CostConfig.model_validate(raw)
    matches = [v for v in cfg.versions if v.applies_on(as_of_date)]
    if not matches:
        raise ConfigLoadError(f"No cost schedule version covers {as_of_date.isoformat()}.")
    if len(matches) > 1:
        raise ConfigLoadError(
            f"Multiple cost schedule versions match {as_of_date.isoformat()}: "
            f"{[m.version for m in matches]}"
        )
    return matches[0]


def _classify_time_bucket(ts: datetime) -> str:
    t = ts.time()
    if time(9, 15) <= t < time(9, 45):
        return "open_0915_0945"
    if time(9, 45) <= t < time(15, 0):
        return "mid_0945_1500"
    if time(15, 0) <= t <= time(15, 30):
        return "close_1500_1530"
    return "after_hours"


def _classify_instrument_bucket(
    *,
    instrument_kind: str,
    strike_price: float | None,
    spot_at_tick: float | None,
    atm_band_points: float,
    near_band_points: float,
) -> tuple[str, float | None]:
    if instrument_kind == "FUTURE":
        return "FUTURE", None
    if strike_price is None or spot_at_tick is None or spot_at_tick <= 0.0:
        return "OPTION_UNKNOWN_MONEYNESS", None
    moneyness = strike_price - spot_at_tick
    dist = abs(moneyness)
    if dist <= atm_band_points + 1e-9:
        return "ATM_OPTION", moneyness
    if dist <= near_band_points + 1e-9:
        return "NEAR_ATM_OPTION", moneyness
    return "WING_OPTION", moneyness


def compute_spread_samples_frame(
    ticks_df: pl.DataFrame,
    *,
    atm_band_points: float | None = None,
    near_band_points: float | None = None,
    max_quote_age_sec: float | None = None,
    spreads_config: SpreadsConfig | None = None,
) -> pl.DataFrame:
    """Compute per-tick L1 bid/ask spread observations for options and futures ticks."""
    if ticks_df.is_empty():
        return pl.DataFrame(schema=SPREAD_SAMPLE_POLARS_SCHEMA)

    quote_df = ticks_df.filter(pl.col("instrument_kind").is_in(["OPTION", "FUTURE"]))
    if quote_df.is_empty():
        return pl.DataFrame(schema=SPREAD_SAMPLE_POLARS_SCHEMA)

    cfg = load_spreads_config() if spreads_config is None else spreads_config
    atm_band = cfg.buckets.atm_option_band_points if atm_band_points is None else atm_band_points
    near_band = (
        cfg.buckets.near_option_band_points if near_band_points is None else near_band_points
    )
    max_age = cfg.buckets.max_quote_age_sec if max_quote_age_sec is None else max_quote_age_sec

    rows: list[dict[str, Any]] = []
    for row in quote_df.iter_rows(named=True):
        recv = _normalize_naive_ist(row["received_at_ist"])
        exch = _normalize_naive_ist(row["exchange_time_ist"])
        kind = str(row["instrument_kind"])
        bid = float(row["bid"] or 0.0)
        ask = float(row["ask"] or 0.0)
        spot_raw = row.get("spot_at_tick")
        spot = float(spot_raw) if spot_raw is not None and math.isfinite(float(spot_raw)) else None
        strike_raw = row.get("strike_price")
        strike = (
            float(strike_raw)
            if strike_raw is not None and math.isfinite(float(strike_raw))
            else None
        )

        bucket, moneyness = _classify_instrument_bucket(
            instrument_kind=kind,
            strike_price=strike,
            spot_at_tick=spot,
            atm_band_points=atm_band,
            near_band_points=near_band,
        )
        time_bucket = _classify_time_bucket(exch if row.get("has_exchange_time", True) else recv)

        is_valid = True
        flag_reason = "OK"
        mid: float | None = None
        spread_abs: float | None = None
        spread_bps: float | None = None
        half_bps: float | None = None

        if not (math.isfinite(bid) and math.isfinite(ask)) or bid <= 0.0 or ask <= 0.0:
            is_valid = False
            flag_reason = "ZERO_OR_NONPOSITIVE_QUOTE"
        elif ask < bid:
            is_valid = False
            flag_reason = "CROSSED_QUOTE"
        else:
            age_sec = max(0.0, (recv - exch).total_seconds())
            if age_sec > max_age:
                is_valid = False
                flag_reason = "STALE_QUOTE"
            else:
                mid = 0.5 * (bid + ask)
                spread_abs = ask - bid
                spread_bps = 10_000.0 * spread_abs / mid
                half_bps = 0.5 * spread_bps

        rows.append(
            {
                "trade_date": row["trade_date"],
                "received_at_ist": recv,
                "exchange_time_ist": exch,
                "instrument_kind": kind,
                "instrument_bucket": bucket,
                "time_bucket_ist": time_bucket,
                "trading_symbol": str(row["trading_symbol"]),
                "instrument_token": str(row["instrument_token"]),
                "expiry_date": row.get("expiry_date"),
                "strike_price": strike,
                "option_type": row.get("option_type"),
                "spot_at_tick": spot,
                "moneyness_pts": moneyness,
                "bid": bid,
                "ask": ask,
                "bid_qty": int(row.get("bid_qty") or 0),
                "ask_qty": int(row.get("ask_qty") or 0),
                "mid_price": mid,
                "spread_abs": spread_abs,
                "spread_bps": spread_bps,
                "half_spread_bps": half_bps,
                "is_valid_quote": is_valid,
                "flag_reason": flag_reason,
            }
        )

    return pl.DataFrame(rows, schema=SPREAD_SAMPLE_POLARS_SCHEMA).sort(
        ["trade_date", "instrument_bucket", "received_at_ist", "trading_symbol"]
    )


def summarize_spread_samples(samples_df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate spread samples by ``(trade_date, instrument_bucket, time_bucket_ist)``."""
    if samples_df.is_empty():
        return pl.DataFrame(schema=SPREAD_SUMMARY_POLARS_SCHEMA)

    rows: list[dict[str, Any]] = []
    grouped = samples_df.group_by(
        ["trade_date", "instrument_bucket", "time_bucket_ist"],
        maintain_order=True,
    )
    for key, part in grouped:
        t_date, inst_bucket, time_bucket = key
        valid = part.filter(pl.col("is_valid_quote"))
        zero_crossed = part.filter(
            pl.col("flag_reason").is_in(["ZERO_OR_NONPOSITIVE_QUOTE", "CROSSED_QUOTE"])
        ).height
        stale = part.filter(pl.col("flag_reason") == "STALE_QUOTE").height

        if valid.is_empty():
            rows.append(
                {
                    "trade_date": t_date,
                    "instrument_bucket": str(inst_bucket),
                    "time_bucket_ist": str(time_bucket),
                    "total_quotes": part.height,
                    "valid_quotes": 0,
                    "unique_symbols": part.get_column("trading_symbol").n_unique(),
                    "zero_or_crossed_count": zero_crossed,
                    "stale_count": stale,
                    "mean_spread_abs": None,
                    "mean_spread_bps": None,
                    "median_spread_bps": None,
                    "p75_spread_bps": None,
                    "p90_spread_bps": None,
                    "p95_spread_bps": None,
                    "max_spread_bps": None,
                    "mean_half_spread_bps": None,
                    "median_half_spread_bps": None,
                    "mean_bid_qty": None,
                    "mean_ask_qty": None,
                }
            )
            continue

        bps_col = valid.get_column("spread_bps")
        half_col = valid.get_column("half_spread_bps")
        rows.append(
            {
                "trade_date": t_date,
                "instrument_bucket": str(inst_bucket),
                "time_bucket_ist": str(time_bucket),
                "total_quotes": part.height,
                "valid_quotes": valid.height,
                "unique_symbols": valid.get_column("trading_symbol").n_unique(),
                "zero_or_crossed_count": zero_crossed,
                "stale_count": stale,
                "mean_spread_abs": float(valid.get_column("spread_abs").mean() or 0.0),  # type: ignore[arg-type]
                "mean_spread_bps": float(bps_col.mean() or 0.0),  # type: ignore[arg-type]
                "median_spread_bps": float(bps_col.median() or 0.0),  # type: ignore[arg-type]
                "p75_spread_bps": float(bps_col.quantile(0.75) or 0.0),
                "p90_spread_bps": float(bps_col.quantile(0.90) or 0.0),
                "p95_spread_bps": float(bps_col.quantile(0.95) or 0.0),
                "max_spread_bps": float(bps_col.max() or 0.0),  # type: ignore[arg-type]
                "mean_half_spread_bps": float(half_col.mean() or 0.0),  # type: ignore[arg-type]
                "median_half_spread_bps": float(half_col.median() or 0.0),  # type: ignore[arg-type]
                "mean_bid_qty": float(valid.get_column("bid_qty").mean() or 0.0),  # type: ignore[arg-type]
                "mean_ask_qty": float(valid.get_column("ask_qty").mean() or 0.0),  # type: ignore[arg-type]
            }
        )

    return pl.DataFrame(rows, schema=SPREAD_SUMMARY_POLARS_SCHEMA).sort(
        ["trade_date", "instrument_bucket", "time_bucket_ist"]
    )


def build_spread_calibration_report(
    samples_df: pl.DataFrame,
    *,
    as_of_date: date | None = None,
    costs_yaml_path: Path = _DEFAULT_COSTS_PATH,
    spreads_config: SpreadsConfig | None = None,
) -> dict[str, Any]:
    """Compare observed live L1 spreads against placeholder ``configs/domain/costs.yaml``."""
    cfg = load_spreads_config() if spreads_config is None else spreads_config
    ref_date = as_of_date or date.today()
    schedule = _resolve_cost_schedule_from_yaml(ref_date, costs_yaml_path=costs_yaml_path)

    min_days = cfg.calibration_thresholds.min_trading_days
    min_quotes = cfg.calibration_thresholds.min_total_valid_quotes

    valid_all = (
        samples_df.filter(pl.col("is_valid_quote"))
        if not samples_df.is_empty()
        else pl.DataFrame(schema=SPREAD_SAMPLE_POLARS_SCHEMA)
    )
    distinct_days = (
        int(valid_all.get_column("trade_date").n_unique()) if not valid_all.is_empty() else 0
    )
    total_valid = valid_all.height

    bucket_stats: dict[str, dict[str, Any]] = {}
    for bucket in ("FUTURE", "ATM_OPTION", "NEAR_ATM_OPTION", "WING_OPTION"):
        sub = valid_all.filter(pl.col("instrument_bucket") == bucket)
        if sub.is_empty():
            continue
        bps_s = sub.get_column("spread_bps")
        half_s = sub.get_column("half_spread_bps")
        bucket_stats[bucket] = {
            "days": int(sub.get_column("trade_date").n_unique()),
            "valid_quotes": sub.height,
            "mean_spread_bps": round(float(bps_s.mean() or 0.0), 4),  # type: ignore[arg-type]
            "median_spread_bps": round(float(bps_s.median() or 0.0), 4),  # type: ignore[arg-type]
            "p75_spread_bps": round(float(bps_s.quantile(0.75) or 0.0), 4),
            "p90_spread_bps": round(float(bps_s.quantile(0.90) or 0.0), 4),
            "median_half_spread_bps": round(float(half_s.median() or 0.0), 4),  # type: ignore[arg-type]
            "p90_half_spread_bps": round(float(half_s.quantile(0.90) or 0.0), 4),
        }

    warnings: list[str] = []
    if distinct_days < min_days:
        warnings.append(
            f"Only {distinct_days} trading day(s) sampled (recommend >= {min_days} "
            "days across regimes before updating costs.yaml)."
        )
    if total_valid < min_quotes:
        warnings.append(
            f"Only {total_valid} valid L1 quotes sampled (recommend >= {min_quotes})."
        )
    if "FUTURE" not in bucket_stats:
        warnings.append(
            "No valid NIFTY futures L1 quotes captured yet; futures spread remains unmeasured."
        )
    if "ATM_OPTION" not in bucket_stats:
        warnings.append(
            "No valid ATM NIFTY option L1 quotes captured yet; option spread remains unmeasured."
        )

    return {
        "as_of_date": ref_date.isoformat(),
        "total_valid_quotes": total_valid,
        "distinct_trading_days": distinct_days,
        "calibration_ready": (
            distinct_days >= min_days
            and total_valid >= min_quotes
            and "FUTURE" in bucket_stats
            and "ATM_OPTION" in bucket_stats
        ),
        "costs_yaml_reference": {
            "version": schedule.version,
            "is_placeholder": schedule.is_placeholder,
            "options_spread_fraction": schedule.options.slippage.spread_fraction,
            "futures_spread_fraction": schedule.futures.slippage.spread_fraction,
        },
        "observed_by_bucket": bucket_stats,
        "warnings": warnings,
    }


def persist_spread_artifacts(
    tick_store: TickFrameLoader,
    output_dir: Path | None = None,
    *,
    samples_root_dir: Path | None = None,
    trade_date: date | None = None,
    atm_band_points: float | None = None,
    near_band_points: float | None = None,
    max_quote_age_sec: float | None = None,
    spreads_config: SpreadsConfig | None = None,
) -> dict[str, Any]:
    """Compute and save silver spread samples and gold summary/calibration report."""
    cfg = load_spreads_config() if spreads_config is None else spreads_config
    silver_root = (
        spread_samples_silver_dir() if samples_root_dir is None else Path(samples_root_dir)
    )
    gold_root = gold_spreads_dir() if output_dir is None else Path(output_dir)

    ticks_df = tick_store.load_ticks(trade_date=trade_date)
    samples_df = compute_spread_samples_frame(
        ticks_df,
        atm_band_points=atm_band_points,
        near_band_points=near_band_points,
        max_quote_age_sec=max_quote_age_sec,
        spreads_config=cfg,
    )

    if not samples_df.is_empty():
        for (part_date,), part_df in samples_df.group_by(["trade_date"], maintain_order=True):
            assert isinstance(part_date, date)
            out_path = silver_root / f"date={part_date.isoformat()}" / "spread_samples.parquet"
            _atomic_write_parquet(out_path, part_df)

    all_sample_files = sorted(silver_root.glob("date=*/spread_samples.parquet"))
    if all_sample_files:
        all_samples_df = pl.concat([pl.read_parquet(p) for p in all_sample_files], how="vertical")
    else:
        all_samples_df = pl.DataFrame(schema=SPREAD_SAMPLE_POLARS_SCHEMA)

    summary_df = summarize_spread_samples(all_samples_df)
    _atomic_write_parquet(gold_root / "spread_summary.parquet", summary_df)
    report = build_spread_calibration_report(
        all_samples_df, as_of_date=trade_date, spreads_config=cfg
    )
    _atomic_write_text(
        gold_root / "spread_calibration_report.json",
        json.dumps(report, indent=2),
    )
    logger.info(
        "Persisted spread summary (%d rows, %d valid quotes across %d day(s)) under %s.",
        summary_df.height,
        report["total_valid_quotes"],
        report["distinct_trading_days"],
        gold_root,
    )
    return report
