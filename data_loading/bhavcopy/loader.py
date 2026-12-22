"""Real NSE F&O Bhavcopy loader with point-in-time references, port-based QA, & Parquet cache."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import polars as pl

from contracts.market_data import (
    DERIVATIVE_TICK_POLARS_SCHEMA,
    InstrumentType,
    MarketDataLoader,
    ReferenceTables,
    validate_eod_chain_frame,
)
from contracts.models import StrategyConfig
from contracts.paths import nse_fo_bronze_dir, nse_fo_silver_dir, quality_silver_dir
from contracts.processing import BhavcopyConfig, BhavcopyQualityReport, DataQualityChecker
from data_loading.bhavcopy.formats import BhavcopyFormatKind, parse_bhavcopy_file
from data_loading.bhavcopy.spot import IndexSpotLoader, join_spot_by_trade_date
from data_loading.config import DEFAULT_REFERENCE_DIR, load_bhavcopy_config
from data_loading.reference_tables import (
    classify_contract_expiry_type_pit,
    expected_trading_days,
    load_reference_tables,
    resolve_lot_size_for_contract,
)

logger = logging.getLogger(__name__)

_MANIFEST_FILENAME = "_cache_manifest.json"
_INGEST_SUMMARY_FILENAME = "_ingest_daily_summary.parquet"
_INGEST_ANOMALIES_FILENAME = "_ingest_anomalies.parquet"
_CACHE_FORMAT_VERSION = "2.0.0"


class StaleCacheError(RuntimeError):
    """Raised when the on-disk bhavcopy Parquet cache is missing, outdated, or corrupt."""


@dataclass(frozen=True, slots=True)
class BhavcopyCoverageSummary:
    """Coverage & cache diagnostic summary recorded on every bhavcopy load."""

    first_date: date | None
    last_date: date | None
    num_trading_days: int
    num_days_dropped: int
    missing_trading_dates: tuple[date, ...]
    dropped_dates: tuple[date, ...]
    total_rows: int
    files_discovered: int
    files_parsed_now: int
    served_from_cache: bool
    cache_dir: Path
    daily_report_parquet_path: Path | None
    anomalies_parquet_path: Path | None

    def format_banner(self) -> str:
        """Render one-line human-readable coverage summary for runner startup logs."""
        first_s = self.first_date.isoformat() if self.first_date is not None else "N/A"
        last_s = self.last_date.isoformat() if self.last_date is not None else "N/A"
        return (
            f"NSE BHAVCOPY DATA COVERAGE: first_date={first_s}, last_date={last_s}, "
            f"trading_days={self.num_trading_days}, days_dropped={self.num_days_dropped} "
            f"(missing_calendar_days={len(self.missing_trading_dates)}, rows={self.total_rows}, "
            f"cache_reused={self.served_from_cache})"
        )


def _normalize_benign_untraded_zero_ohlc(frame: pl.DataFrame) -> pl.DataFrame:
    """When running standalone without QA service, carry close onto untraded 0-OHLC rows."""
    if frame.height == 0:
        return frame
    mask = (
        (pl.col("volume_contracts") == 0)
        & (pl.col("open") == 0.0)
        & (pl.col("high") == 0.0)
        & (pl.col("low") == 0.0)
        & (pl.col("close") > 0.0)
    )
    count = int(frame.filter(mask).height)
    if count > 0:
        logger.info(
            "Explicit OHLC carry (standalone ingest): %d untraded (volume=0) row(s) had "
            "open=high=low=0 with close>0; setting open/high/low=close.",
            count,
        )
        return frame.with_columns(
            pl.when(mask).then(pl.col("close")).otherwise(pl.col("open")).alias("open"),
            pl.when(mask).then(pl.col("close")).otherwise(pl.col("high")).alias("high"),
            pl.when(mask).then(pl.col("close")).otherwise(pl.col("low")).alias("low"),
        )
    return frame


def _derive_pit_fields(
    joined_df: pl.DataFrame,
    *,
    format_kind: BhavcopyFormatKind,
    bhavcopy_cfg: BhavcopyConfig,
    ref_tables: ReferenceTables,
    reference_price_mode: Literal["SETTLE", "CLOSE"],
) -> pl.DataFrame:
    """Compute contract-series lot_size, dte, expiry_type, volumes, and proxy quotes."""
    if joined_df.height == 0:
        return pl.DataFrame(schema=DERIVATIVE_TICK_POLARS_SCHEMA)

    unique_contract_keys = (
        joined_df.select(["trade_date", "symbol", "expiry_date"])
        .unique()
        .sort(["trade_date", "symbol", "expiry_date"])
    )
    lot_rows: list[dict[str, object]] = []
    for row in unique_contract_keys.iter_rows(named=True):
        td_val = row["trade_date"]
        sym_val = str(row["symbol"])
        exp_val = row["expiry_date"]
        assert isinstance(td_val, date) and isinstance(exp_val, date)
        lot_rows.append(
            {
                "trade_date": td_val,
                "symbol": sym_val,
                "expiry_date": exp_val,
                "lot_size": resolve_lot_size_for_contract(
                    ref_tables, sym_val, td_val, exp_val
                ),
            }
        )
    lot_map_df = pl.DataFrame(
        lot_rows,
        schema={
            "trade_date": pl.Date(),
            "symbol": pl.String(),
            "expiry_date": pl.Date(),
            "lot_size": pl.Int32(),
        },
    )

    unique_exp_keys = joined_df.select(
        ["trade_date", "symbol", "instrument_type", "expiry_date"]
    ).unique()
    exp_rows: list[dict[str, object]] = []
    for row in unique_exp_keys.iter_rows(named=True):
        td_val = row["trade_date"]
        sym_val = str(row["symbol"])
        inst_val = InstrumentType(str(row["instrument_type"]))
        exp_val = row["expiry_date"]
        assert isinstance(td_val, date) and isinstance(exp_val, date)
        exp_type = classify_contract_expiry_type_pit(
            trade_date=td_val,
            expiry_date=exp_val,
            instrument_type=inst_val,
            tables=ref_tables,
            symbol=sym_val,
        )
        exp_rows.append(
            {
                "trade_date": td_val,
                "symbol": sym_val,
                "instrument_type": inst_val.value,
                "expiry_date": exp_val,
                "expiry_type": exp_type.value,
            }
        )
    exp_map_df = pl.DataFrame(
        exp_rows,
        schema={
            "trade_date": pl.Date(),
            "symbol": pl.String(),
            "instrument_type": pl.String(),
            "expiry_date": pl.Date(),
            "expiry_type": pl.String(),
        },
    )

    fmt_cfg = (
        bhavcopy_cfg.old_format
        if format_kind == BhavcopyFormatKind.OLD
        else bhavcopy_cfg.new_format
    )

    enriched = (
        joined_df.join(lot_map_df, on=["trade_date", "symbol", "expiry_date"], how="left")
        .join(exp_map_df, on=["trade_date", "symbol", "instrument_type", "expiry_date"], how="left")
    )
    if format_kind == BhavcopyFormatKind.UDIFF:
        lot_diff = enriched.filter(
            pl.col("raw_lot_size").is_not_null() & (pl.col("raw_lot_size") != pl.col("lot_size"))
        )
        if lot_diff.height > 0:
            logger.warning(
                "UDiFF NewBrdLotQty disagrees with contract-series reference table on %d row(s); "
                "using contract-series reference table lot_size.",
                lot_diff.height,
            )

    vol_expr = (
        (pl.col("raw_volume") // pl.col("lot_size").cast(pl.Int64))
        if fmt_cfg.volume_in_units
        else pl.col("raw_volume")
    )
    oi_expr = (
        (pl.col("raw_oi") // pl.col("lot_size").cast(pl.Int64))
        if fmt_cfg.oi_in_units
        else pl.col("raw_oi")
    )
    oi_chg_expr = (
        (
            pl.col("raw_oi_chg").cast(pl.Float64)
            / pl.col("lot_size").cast(pl.Float64)
        )
        .round(0)
        .cast(pl.Int64)
        if fmt_cfg.oi_in_units
        else pl.col("raw_oi_chg")
    )

    ref_px_expr = pl.col("settle_price") if reference_price_mode == "SETTLE" else pl.col("close")
    pq = bhavcopy_cfg.proxy_quotes
    tick = pq.tick_size
    fut_bps = pq.effective_futures_spread_bps
    fut_min_spr = pq.effective_futures_min_spread_inr
    raw_spread_expr = (
        pl.when(pl.col("instrument_type") == InstrumentType.FUTIDX.value)
        .then(pl.max_horizontal(pl.lit(fut_min_spr), ref_px_expr.abs() * (fut_bps / 10_000.0)))
        .otherwise(
            pl.max_horizontal(
                pl.lit(pq.min_spread_inr),
                ref_px_expr.abs() * (pq.spread_bps / 10_000.0),
            )
        )
    )
    spread_expr = (raw_spread_expr / tick).round(0) * tick

    out = (
        enriched.with_columns(
            (pl.col("expiry_date") - pl.col("trade_date"))
            .dt.total_days()
            .cast(pl.Int32)
            .alias("dte"),
            vol_expr.cast(pl.Int64).alias("volume_contracts"),
            oi_expr.cast(pl.Int64).alias("open_interest_contracts"),
            oi_chg_expr.cast(pl.Int64).alias("oi_change_contracts"),
            spread_expr.alias("_spread"),
            ref_px_expr.alias("_ref_px"),
        )
        .with_columns(
            pl.max_horizontal(pl.lit(0.0), pl.col("_ref_px") - 0.5 * pl.col("_spread")).alias(
                "bid"
            )
        )
        .with_columns((pl.col("bid") + pl.col("_spread")).alias("ask"))
        .select(list(DERIVATIVE_TICK_POLARS_SCHEMA.keys()))
        .cast(DERIVATIVE_TICK_POLARS_SCHEMA)
    )
    pq_cfg = bhavcopy_cfg.proxy_quotes
    tick = float(pq_cfg.tick_size)
    spot_tol_expr = pl.max_horizontal(pl.lit(1.0), pl.col("underlying_spot") * 0.002)
    needs_d0_fix = (
        (pl.col("instrument_type") == "OPTIDX")
        & (pl.col("dte") == 0)
        & (
            (pl.col("settle_price") <= 0.0)
            | ((pl.col("settle_price") - pl.col("underlying_spot")).abs() <= spot_tol_expr)
        )
    )
    final_spot_expr = (
        pl.when(
            (pl.col("settle_price") > 0.0)
            & ((pl.col("settle_price") - pl.col("underlying_spot")).abs() <= spot_tol_expr)
        )
        .then(pl.col("settle_price"))
        .otherwise(pl.col("underlying_spot"))
    )
    intrinsic_expr = (
        pl.when(pl.col("option_type") == "CE")
        .then(pl.max_horizontal(pl.lit(0.0), final_spot_expr - pl.col("strike_price")))
        .otherwise(pl.max_horizontal(pl.lit(0.0), pl.col("strike_price") - final_spot_expr))
    )
    out = (
        out.with_columns(needs_d0_fix.alias("_needs_d0_fix"))
        .with_columns(
            pl.when(pl.col("_needs_d0_fix"))
            .then(intrinsic_expr)
            .otherwise(pl.col("settle_price"))
            .alias("settle_price")
        )
    )
    if reference_price_mode == "SETTLE":
        eff_sp_d0 = (
            pl.when(pl.col("settle_price") > 0.0)
            .then(
                (
                    pl.max_horizontal(
                        pl.col("settle_price") * (float(pq_cfg.spread_bps) / 10_000.0),
                        pl.lit(float(pq_cfg.min_spread_inr)),
                    )
                    / tick
                ).round(0)
                * tick
            )
            .otherwise(pl.lit(0.0))
        )
        out = (
            out.with_columns(eff_sp_d0.alias("_d0_sp"))
            .with_columns(
                pl.when(pl.col("_needs_d0_fix"))
                .then(
                    pl.max_horizontal(
                        pl.lit(0.0), pl.col("settle_price") - 0.5 * pl.col("_d0_sp")
                    )
                )
                .otherwise(pl.col("bid"))
                .alias("bid")
            )
            .with_columns(
                pl.when(pl.col("_needs_d0_fix"))
                .then(pl.col("bid") + pl.col("_d0_sp"))
                .otherwise(pl.col("ask"))
                .alias("ask")
            )
            .drop("_d0_sp")
        )
    out = out.drop("_needs_d0_fix")
    return out


class BhavcopyLoader(MarketDataLoader):
    """Dual-format NSE F&O Bhavcopy loader with injectable QA port and Parquet cache."""

    def __init__(
        self,
        bhavcopy_dir: Path,
        *,
        spot_csv_path: Path | None = None,
        bhavcopy_config: BhavcopyConfig | None = None,
        strategy_config: StrategyConfig | None = None,
        reference_dir: Path = DEFAULT_REFERENCE_DIR,
        cache_dir: Path | None = None,
        quality_report_dir: Path | None = None,
        quality_checker: DataQualityChecker | None = None,
        symbols: tuple[str, ...] | None = None,
        reference_price_mode: Literal["SETTLE", "CLOSE"] | None = None,
        warn_on_placeholder_reference: bool = True,
        strict_cache: bool = False,
    ) -> None:
        self._bhavcopy_dir = Path(bhavcopy_dir)
        self._spot_csv_path = Path(spot_csv_path) if spot_csv_path is not None else None
        base_cfg = bhavcopy_config if bhavcopy_config is not None else load_bhavcopy_config()
        eff_symbols = tuple(s.upper() for s in symbols) if symbols is not None else base_cfg.symbols
        eff_ref_mode: Literal["SETTLE", "CLOSE"] = (
            reference_price_mode
            if reference_price_mode is not None
            else base_cfg.reference_price_mode
        )
        self._config = base_cfg.model_copy(
            update={"symbols": eff_symbols, "reference_price_mode": eff_ref_mode}
        )
        self._strategy_config = strategy_config
        self._quality_checker = quality_checker
        self._reference_dir = Path(reference_dir)
        self._ref_tables = load_reference_tables(
            self._reference_dir,
            warn_on_placeholder=warn_on_placeholder_reference,
        )
        is_default_bronze = self._bhavcopy_dir.resolve() == nse_fo_bronze_dir().resolve()
        self._cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else (
                nse_fo_silver_dir()
                if is_default_bronze
                else self._bhavcopy_dir / "_parquet_cache"
            )
        )
        self._quality_dir = (
            Path(quality_report_dir)
            if quality_report_dir is not None
            else (
                quality_silver_dir()
                if is_default_bronze and cache_dir is None
                else self._cache_dir / "_quality"
            )
        )
        self._last_quality_report: BhavcopyQualityReport | None = None
        self._last_coverage_summary: BhavcopyCoverageSummary | None = None
        self._quarantined_dates: set[date] = set()
        self._strict_cache = bool(strict_cache)

    @property
    def source_name(self) -> str:
        return "nse_bhavcopy"

    @property
    def is_synthetic(self) -> bool:
        return False

    @property
    def bhavcopy_dir(self) -> Path:
        return self._bhavcopy_dir

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def bhavcopy_config(self) -> BhavcopyConfig:
        return self._config

    @property
    def reference_tables(self) -> ReferenceTables:
        return self._ref_tables

    @property
    def last_quality_report(self) -> BhavcopyQualityReport | None:
        return self._last_quality_report

    @property
    def last_coverage_summary(self) -> BhavcopyCoverageSummary | None:
        return self._last_coverage_summary

    def _discover_source_files(self) -> list[Path]:
        if not self._bhavcopy_dir.exists():
            raise FileNotFoundError(f"Bhavcopy directory does not exist: {self._bhavcopy_dir}")
        cache_resolved = self._cache_dir.resolve()
        qual_resolved = self._quality_dir.resolve()
        candidates: list[Path] = []
        for path in self._bhavcopy_dir.rglob("*"):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if cache_resolved in resolved.parents or qual_resolved in resolved.parents:
                continue
            if path.suffix.lower() in {".csv", ".zip"}:
                candidates.append(path)
        return sorted(candidates, key=lambda p: self._file_sort_key(p))

    def _file_sort_key(self, path: Path) -> tuple[date, str]:
        """Sort archive files chronologically so year-partition merges touch one year per batch."""
        rel = path.relative_to(self._bhavcopy_dir).as_posix()
        name = path.name
        parsed_d: date | None = None
        if name.startswith("fo") and "bhav" in name and len(name) >= 11:
            try:
                parsed_d = datetime.strptime(name[2:11], "%d%b%Y").date()
            except ValueError:
                parsed_d = None
        elif name.startswith("BhavCopy_NSE_FO_"):
            m_ymd = re.search(r"_(\d{8})_", name)
            if m_ymd:
                try:
                    parsed_d = datetime.strptime(m_ymd.group(1), "%Y%m%d").date()
                except ValueError:
                    parsed_d = None
        if parsed_d is None:
            m_iso = re.search(r"(\d{4}-\d{2}-\d{2})", name)
            if m_iso:
                try:
                    parsed_d = date.fromisoformat(m_iso.group(1))
                except ValueError:
                    parsed_d = None
        return (parsed_d if parsed_d is not None else date.max, rel)

    def _manifest_path(self) -> Path:
        return self._cache_dir / _MANIFEST_FILENAME

    def _proxy_signature(self) -> dict[str, object]:
        pq = self._config.proxy_quotes
        return {
            "cache_format_version": _CACHE_FORMAT_VERSION,
            "expiry_settle_normalized_v2": True,
            "spread_bps": pq.spread_bps,
            "min_spread_inr": pq.min_spread_inr,
            "futures_spread_bps": pq.effective_futures_spread_bps,
            "futures_min_spread_inr": pq.effective_futures_min_spread_inr,
            "tick_size": pq.tick_size,
            "contract_series_lots": True,
        }

    def _wipe_cache_partitions(self) -> None:
        for yr_dir in self._cache_dir.glob("year=*"):
            if yr_dir.is_dir():
                shutil.rmtree(yr_dir, ignore_errors=True)
        for q_file in (
            self._quality_dir / _INGEST_SUMMARY_FILENAME,
            self._quality_dir / _INGEST_ANOMALIES_FILENAME,
        ):
            if q_file.exists():
                q_file.unlink()

    def verify_cache_integrity(self) -> tuple[bool, str]:
        """Check manifest, source mtimes/sizes, and dte==0 normalization on disk."""
        if not self._cache_files_exist():
            return False, f"Parquet cache partitions missing under {self._cache_dir}."
        m_path = self._manifest_path()
        if not m_path.exists():
            return False, f"Cache manifest missing at {m_path}."
        try:
            payload = json.loads(m_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"Corrupt cache manifest JSON at {m_path}: {exc}"

        proxy_sig = self._proxy_signature()
        if (
            payload.get("reference_price_mode") != self._config.reference_price_mode
            or payload.get("symbols") != list(self._config.symbols)
            or payload.get("proxy_signature") != proxy_sig
        ):
            return False, "Manifest mode/symbols/proxy_signature does not match current config."

        source_files = self._discover_source_files()
        cached_meta: dict[str, dict[str, Any]] = payload.get("files", {})
        if not isinstance(cached_meta, dict):
            return False, "Manifest files index is malformed."

        seen_rels: set[str] = set()
        for path in source_files:
            rel = path.relative_to(self._bhavcopy_dir).as_posix()
            seen_rels.add(rel)
            entry = cached_meta.get(rel)
            if entry is None:
                return False, f"Uncached source file detected: {rel}"
            st = path.stat()
            if int(entry.get("size", -1)) != int(st.st_size) or int(
                entry.get("mtime_ns", -1)
            ) != int(st.st_mtime_ns):
                return False, f"Source file modified since cache build: {rel}"
            if not all(self._year_partition_path(int(y)).exists() for y in entry.get("years", [])):
                return False, f"Missing Parquet partition referenced by {rel}"

        extra_rels = set(cached_meta.keys()) - seen_rels
        if extra_rels:
            return False, f"Source file(s) deleted since cache build: {sorted(extra_rels)[:3]}"

        spot_tol = pl.max_horizontal(pl.lit(1.0), pl.col("underlying_spot") * 0.002)
        intrinsic_itm = (
            pl.when(pl.col("option_type") == "CE")
            .then(pl.col("underlying_spot") - pl.col("strike_price"))
            .otherwise(pl.col("strike_price") - pl.col("underlying_spot"))
        )
        corrupt_rows = (
            pl.scan_parquet(self._partition_glob(), hive_partitioning=True)
            .filter(
                (pl.col("instrument_type") == "OPTIDX")
                & (pl.col("dte") == 0)
                & (
                    (
                        (pl.col("settle_price") - pl.col("underlying_spot")).abs() <= spot_tol
                    )
                    | ((pl.col("settle_price") <= 0.0) & (intrinsic_itm > 1.0))
                )
            )
            .limit(1)
            .collect()
        )
        if corrupt_rows.height > 0:
            return (
                False,
                "Detected un-normalized dte==0 OPTIDX settle_price rows in Parquet cache.",
            )
        return True, "ok"

    def assert_cache_fresh(self) -> None:
        """Raise ``StaleCacheError`` if the on-disk Parquet cache is missing or stale."""
        ok, reason = self.verify_cache_integrity()
        if not ok:
            raise StaleCacheError(f"Stale bhavcopy Parquet cache: {reason}")

    def _load_manifest(self) -> dict[str, Any]:
        m_path = self._manifest_path()
        proxy_sig = self._proxy_signature()
        if not m_path.exists():
            if self._cache_files_exist():
                has_sources = (
                    self._bhavcopy_dir.exists()
                    and len(self._discover_source_files()) > 0
                )
                if has_sources:
                    logger.warning(
                        "Parquet partitions exist without manifest; clearing stale cache in %s.",
                        self._cache_dir,
                    )
                    self._wipe_cache_partitions()
                else:
                    logger.info(
                        "Parquet partitions exist without manifest or raw sources in %s; "
                        "preserving pre-populated cache.",
                        self._cache_dir,
                    )
            return {
                "schema_version": self._config.schema_version,
                "reference_price_mode": self._config.reference_price_mode,
                "symbols": list(self._config.symbols),
                "proxy_signature": proxy_sig,
                "files": {},
            }
        payload = json.loads(m_path.read_text(encoding="utf-8"))
        if (
            payload.get("reference_price_mode") != self._config.reference_price_mode
            or payload.get("symbols") != list(self._config.symbols)
            or payload.get("proxy_signature") != proxy_sig
        ):
            logger.warning(
                "Cache settings changed (mode/symbols/proxy_quotes/version); clearing stale "
                "partitions and rebuilding bhavcopy Parquet cache in %s.",
                self._cache_dir,
            )
            self._wipe_cache_partitions()
            return {
                "schema_version": self._config.schema_version,
                "reference_price_mode": self._config.reference_price_mode,
                "symbols": list(self._config.symbols),
                "proxy_signature": proxy_sig,
                "files": {},
            }
        return dict(payload)

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._manifest_path().with_suffix(".tmp.json")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._manifest_path())

    def _year_partition_path(self, year: int) -> Path:
        return self._cache_dir / f"year={year}" / "data.parquet"

    def _write_year_partition_atomic(self, year: int, df: pl.DataFrame) -> None:
        part_path = self._year_partition_path(year)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = part_path.with_name("data.tmp.parquet")
        sorted_df = df.sort(
            ["trade_date", "expiry_date", "instrument_type", "strike_price", "option_type"],
            nulls_last=False,
        )
        sorted_df.write_parquet(tmp_path, compression="zstd", use_pyarrow=True)
        os.replace(tmp_path, part_path)

    def _partition_glob(self) -> str:
        return str((self._cache_dir / "year=*" / "*.parquet").as_posix())

    def _cache_files_exist(self) -> bool:
        return any(self._cache_dir.glob("year=*/*.parquet"))

    def _persist_ingest_quality_audit(self, batch_rep: BhavcopyQualityReport) -> None:
        self._quality_dir.mkdir(parents=True, exist_ok=True)
        sum_path = self._quality_dir / _INGEST_SUMMARY_FILENAME
        anom_path = self._quality_dir / _INGEST_ANOMALIES_FILENAME

        new_sum = batch_rep.daily_summary_df
        if sum_path.exists() and new_sum.height > 0:
            prev_sum = pl.read_parquet(sum_path)
            combined_sum = (
                pl.concat([prev_sum, new_sum], how="vertical")
                .unique(subset=["trade_date"], keep="last")
                .sort("trade_date")
            )
        else:
            combined_sum = new_sum
        combined_sum.write_parquet(sum_path, compression="zstd", use_pyarrow=True)

        new_anom = batch_rep.anomalies_df.filter(pl.col("check_name") != "MISSING_TRADING_DAY")
        if anom_path.exists():
            prev_anom = pl.read_parquet(anom_path)
            combined_anom = (
                pl.concat([prev_anom, new_anom], how="vertical")
                .unique(subset=["trade_date", "contract_symbol", "check_name", "detail"])
                .sort(["trade_date", "check_name", "contract_symbol"])
            )
        else:
            combined_anom = new_anom
        combined_anom.write_parquet(anom_path, compression="zstd", use_pyarrow=True)

    def _merge_ingest_quality_audit(
        self,
        win_rep: BhavcopyQualityReport,
        *,
        start_date: date,
        end_date: date,
    ) -> BhavcopyQualityReport:
        sum_path = self._quality_dir / _INGEST_SUMMARY_FILENAME
        anom_path = self._quality_dir / _INGEST_ANOMALIES_FILENAME

        merged_summary = win_rep.daily_summary_df
        if sum_path.exists() and merged_summary.height > 0:
            ing_sum = pl.read_parquet(sum_path).filter(
                (pl.col("trade_date") >= start_date) & (pl.col("trade_date") <= end_date)
            )
            if ing_sum.height > 0:
                cols_to_max = [
                    "total_rows",
                    "duplicate_contract_rows",
                    "zero_settle_rows",
                    "stale_settle_rows",
                    "zero_volume_option_rows",
                    "negative_price_rows",
                    "zero_price_rows",
                    "ohlc_violation_rows",
                    "settle_close_anomaly_rows",
                    "oi_jump_outlier_rows",
                    "parity_violation_rows",
                    "iv_solver_failures",
                ]
                joined = merged_summary.join(
                    ing_sum.select(["trade_date", *cols_to_max]),
                    on="trade_date",
                    how="left",
                    suffix="_ing",
                )
                merged_summary = joined.with_columns(
                    *[
                        pl.max_horizontal(col, pl.col(f"{col}_ing").fill_null(0)).alias(col)
                        for col in cols_to_max
                    ]
                ).with_columns(
                    (pl.col("parity_violation_rows") > 0).alias("parity_flagged")
                ).select(win_rep.daily_summary_df.columns)

        merged_anomalies = win_rep.anomalies_df
        if anom_path.exists():
            ing_anom = pl.read_parquet(anom_path).filter(
                (pl.col("trade_date") >= start_date) & (pl.col("trade_date") <= end_date)
            )
            if ing_anom.height > 0:
                merged_anomalies = (
                    pl.concat([merged_anomalies, ing_anom], how="vertical")
                    .unique(subset=["trade_date", "contract_symbol", "check_name", "detail"])
                    .sort(["trade_date", "check_name", "contract_symbol"])
                )

        if win_rep.daily_report_parquet_path is not None:
            merged_summary.write_parquet(
                win_rep.daily_report_parquet_path, compression="zstd", use_pyarrow=True
            )
        if win_rep.anomalies_parquet_path is not None:
            merged_anomalies.write_parquet(
                win_rep.anomalies_parquet_path, compression="zstd", use_pyarrow=True
            )

        return BhavcopyQualityReport(
            clean_df=win_rep.clean_df,
            daily_summary_df=merged_summary,
            anomalies_df=merged_anomalies,
            missing_trading_dates=win_rep.missing_trading_dates,
            dropped_dates=win_rep.dropped_dates,
            daily_report_parquet_path=win_rep.daily_report_parquet_path,
            anomalies_parquet_path=win_rep.anomalies_parquet_path,
        )

    def sync_cache(
        self,
        *,
        commit_batch_size: int = 25,
        max_files_to_ingest: int | None = None,
    ) -> tuple[int, int]:
        """Convert uncached daily .csv/.zip bhavcopy files to year-partitioned Parquet."""
        if commit_batch_size < 1:
            raise ValueError("commit_batch_size must be >= 1.")

        if self._strict_cache:
            self.assert_cache_fresh()

        source_files = self._discover_source_files()
        manifest = self._load_manifest()
        cached_meta: dict[str, dict[str, Any]] = manifest.get("files", {})

        pending: list[tuple[Path, str, int, int]] = []
        for path in source_files:
            rel = path.relative_to(self._bhavcopy_dir).as_posix()
            st = path.stat()
            entry = cached_meta.get(rel)
            years_ok = entry is not None and all(
                self._year_partition_path(int(y)).exists() for y in entry.get("years", [])
            )
            if (
                entry is not None
                and years_ok
                and int(entry.get("size", -1)) == int(st.st_size)
                and int(entry.get("mtime_ns", -1)) == int(st.st_mtime_ns)
            ):
                continue
            pending.append((path, rel, int(st.st_size), int(st.st_mtime_ns)))

        if max_files_to_ingest is not None:
            pending = pending[:max_files_to_ingest]

        if not pending:
            return len(source_files), 0

        spot_df: pl.DataFrame | None = None
        if self._spot_csv_path is not None:
            spot_df = IndexSpotLoader(self._config.index_spot).load(self._spot_csv_path)

        div_yield = (
            self._strategy_config.pricing.dividend_yield
            if self._strategy_config is not None
            else 0.012
        )
        cal_days = (
            self._strategy_config.pricing.calendar_days_per_year
            if self._strategy_config is not None
            else 365
        )

        parsed_count = 0
        for b_start in range(0, len(pending), commit_batch_size):
            batch = pending[b_start : b_start + commit_batch_size]
            batch_frames: list[pl.DataFrame] = []
            batch_file_info: list[tuple[str, int, int, list[int], list[str]]] = []

            for f_path, rel, f_size, f_mtime in batch:
                fmt_kind, parsed_raw = parse_bhavcopy_file(f_path, self._config)
                joined = join_spot_by_trade_date(parsed_raw, spot_df)
                pit_df = _derive_pit_fields(
                    joined,
                    format_kind=fmt_kind,
                    bhavcopy_cfg=self._config,
                    ref_tables=self._ref_tables,
                    reference_price_mode=self._config.reference_price_mode,
                )
                years = sorted(
                    {
                        d.year
                        for d in pit_df.get_column("trade_date").unique().to_list()
                        if isinstance(d, date)
                    }
                )
                dates_iso = sorted(
                    {
                        d.isoformat()
                        for d in pit_df.get_column("trade_date").unique().to_list()
                        if isinstance(d, date)
                    }
                )
                if pit_df.height > 0:
                    batch_frames.append(pit_df)
                batch_file_info.append((rel, f_size, f_mtime, years, dates_iso))

            if batch_frames:
                batch_combined = pl.concat(batch_frames, how="vertical")
                if self._quality_checker is not None:
                    q_rep = self._quality_checker.evaluate(
                        batch_combined,
                        ref_tables=self._ref_tables,
                        quality_cfg=self._config.quality,
                        reference_price_mode=self._config.reference_price_mode,
                        dividend_yield=div_yield,
                        calendar_days_per_year=cal_days,
                        raise_on_failure_threshold=True,
                    )
                    self._quarantined_dates.update(q_rep.dropped_dates)
                    self._persist_ingest_quality_audit(q_rep)
                    clean_batch = validate_eod_chain_frame(q_rep.clean_df)
                else:
                    clean_batch = validate_eod_chain_frame(
                        _normalize_benign_untraded_zero_ohlc(batch_combined)
                    )

                touched_years = sorted(
                    {
                        d.year
                        for d in clean_batch.get_column("trade_date").unique().to_list()
                        if isinstance(d, date)
                    }
                )
                for yr in touched_years:
                    yr_new = clean_batch.filter(pl.col("trade_date").dt.year() == yr)
                    part_path = self._year_partition_path(yr)
                    if part_path.exists():
                        existing = pl.read_parquet(part_path).cast(DERIVATIVE_TICK_POLARS_SCHEMA)
                        merged = pl.concat([existing, yr_new], how="vertical").unique(
                            subset=["trade_date", "contract_symbol"],
                            keep="last",
                        )
                    else:
                        merged = yr_new.unique(
                            subset=["trade_date", "contract_symbol"],
                            keep="last",
                        )
                    validated_yr = validate_eod_chain_frame(merged)
                    self._write_year_partition_atomic(yr, validated_yr)

            for rel, f_size, f_mtime, years, dates_iso in batch_file_info:
                cached_meta[rel] = {
                    "size": f_size,
                    "mtime_ns": f_mtime,
                    "years": years,
                    "dates": dates_iso,
                }
            manifest["files"] = cached_meta
            self._save_manifest(manifest)
            parsed_count += len(batch)
            logger.info(
                "Cached bhavcopy batch (%d/%d files converted) -> %s",
                parsed_count,
                len(pending),
                self._cache_dir,
            )

        return len(source_files), parsed_count

    def available_date_range(self, symbol: str = "NIFTY") -> tuple[date, date]:
        """Return ``(min_date, max_date)`` available in the synced cache for ``symbol``."""
        self.sync_cache()
        if not self._cache_files_exist():
            raise ValueError(f"No cached bhavcopy rows available in {self._cache_dir}.")
        sym = symbol.upper()
        stats = (
            pl.scan_parquet(self._partition_glob(), hive_partitioning=True)
            .filter(pl.col("symbol") == sym)
            .select(
                pl.col("trade_date").min().alias("min_date"),
                pl.col("trade_date").max().alias("max_date"),
            )
            .collect()
        )
        min_d = stats["min_date"][0]
        max_d = stats["max_date"][0]
        if min_d is None or max_d is None:
            raise ValueError(f"No bhavcopy rows found for symbol {sym!r} in {self._cache_dir}.")
        return min_d, max_d

    def load_eod_chain(
        self,
        start_date: date,
        end_date: date,
        symbol: str = "NIFTY",
    ) -> pl.DataFrame:
        """Load validated EOD bhavcopy chain over ``[start_date, end_date]``."""
        if end_date < start_date:
            raise ValueError("end_date must be >= start_date.")
        sym = symbol.upper()
        if sym not in {s.upper() for s in self._config.symbols}:
            raise ValueError(
                f"Configured bhavcopy symbols are {self._config.symbols}, got {sym!r}."
            )

        total_files, parsed_now = self.sync_cache()
        if not self._cache_files_exist():
            raise ValueError(f"No bhavcopy data cached from {self._bhavcopy_dir}.")

        loaded = (
            pl.scan_parquet(self._partition_glob(), hive_partitioning=True)
            .filter(
                (pl.col("symbol") == sym)
                & (pl.col("trade_date") >= start_date)
                & (pl.col("trade_date") <= end_date)
            )
            .collect()
            .select(list(DERIVATIVE_TICK_POLARS_SCHEMA.keys()))
            .cast(DERIVATIVE_TICK_POLARS_SCHEMA)
            .sort(
                ["trade_date", "expiry_date", "instrument_type", "strike_price", "option_type"],
                nulls_last=False,
            )
        )

        div_yield = (
            self._strategy_config.pricing.dividend_yield
            if self._strategy_config is not None
            else 0.012
        )
        cal_days = (
            self._strategy_config.pricing.calendar_days_per_year
            if self._strategy_config is not None
            else 365
        )

        if self._quality_checker is not None:
            q_report = self._quality_checker.evaluate(
                loaded,
                ref_tables=self._ref_tables,
                quality_cfg=self._config.quality,
                reference_price_mode=self._config.reference_price_mode,
                dividend_yield=div_yield,
                calendar_days_per_year=cal_days,
                expected_start_date=None,
                expected_end_date=None,
                report_dir=self._quality_dir,
                raise_on_failure_threshold=True,
            )
            q_report = self._merge_ingest_quality_audit(
                q_report, start_date=start_date, end_date=end_date
            )
            self._last_quality_report = q_report
            validated = validate_eod_chain_frame(q_report.clean_df)
            missing_dates = q_report.missing_trading_dates
            dropped_dates = q_report.dropped_dates
            daily_rep_path = q_report.daily_report_parquet_path
            anom_rep_path = q_report.anomalies_parquet_path
        else:
            validated = validate_eod_chain_frame(loaded)
            self._last_quality_report = None
            present_set = {
                d
                for d in validated.get_column("trade_date").unique().to_list()
                if isinstance(d, date)
            }
            if present_set:
                p_min, p_max = min(present_set), max(present_set)
                missing_dates = tuple(
                    d for d in expected_trading_days(p_min, p_max, self._ref_tables.holidays)
                    if d not in present_set
                )
            else:
                missing_dates = ()
            dropped_dates = ()
            daily_rep_path = None
            anom_rep_path = None

        present_dates = sorted(
            d for d in validated.get_column("trade_date").unique().to_list() if isinstance(d, date)
        )
        dropped_in_win = tuple(
            sorted(
                {
                    d
                    for d in (set(dropped_dates) | self._quarantined_dates)
                    if start_date <= d <= end_date
                }
            )
        )
        self._last_coverage_summary = BhavcopyCoverageSummary(
            first_date=present_dates[0] if present_dates else None,
            last_date=present_dates[-1] if present_dates else None,
            num_trading_days=len(present_dates),
            num_days_dropped=len(dropped_in_win),
            missing_trading_dates=missing_dates,
            dropped_dates=dropped_in_win,
            total_rows=validated.height,
            files_discovered=total_files,
            files_parsed_now=parsed_now,
            served_from_cache=(parsed_now == 0 and total_files > 0),
            cache_dir=self._cache_dir,
            daily_report_parquet_path=daily_rep_path,
            anomalies_parquet_path=anom_rep_path,
        )
        return validated

    def query_cache_duckdb(
        self,
        sql: str,
        *,
        table_name: str = "bhavcopy_eod",
    ) -> pl.DataFrame:
        """Query the year-partitioned bhavcopy Parquet cache directly via DuckDB."""
        self.sync_cache()
        if not self._cache_files_exist():
            raise FileNotFoundError(
                f"No year-partitioned Parquet cache found under {self._cache_dir}."
            )
        glob_escaped = self._partition_glob().replace("'", "''")
        conn = duckdb.connect(":memory:")
        try:
            conn.execute(
                f"CREATE OR REPLACE VIEW {table_name} AS "
                f"SELECT * FROM read_parquet('{glob_escaped}', hive_partitioning=true)"
            )
            arrow_tbl = conn.sql(sql).to_arrow_table()
            out = pl.from_arrow(arrow_tbl)
            if not isinstance(out, pl.DataFrame):
                raise TypeError("Expected Polars DataFrame from DuckDB query result.")
            return out
        finally:
            conn.close()
