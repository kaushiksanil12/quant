"""Live L1 broker bid/ask quote collector and empirical spread calibration module.

NSE EOD bhavcopy CSVs do not publish orderbook bid/ask quotes. This module defines:
1. ``SpreadSnapshotRecord`` and Hive-partitioned Parquet persistence
   (``data/live_spreads/year=YYYY/snapshots.parquet``).
2. ``BrokerL1QuoteProvider`` protocol plus file-drop (CSV/JSON) ingestion and
   environment-authenticated Zerodha Kite Connect / Dhan API adapters (without
   hard-coding credentials or undocumented endpoints).
3. Pure Polars/NumPy ``calibrate_spreads_pure`` aggregating empirical median, P75,
   and P90 bid-ask spreads in basis points across instrument type, DTE, and VIX
   regimes so ``backtest/configs/costs.yaml`` placeholder spreads can be replaced
   after sufficient multi-week live quote logging.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import duckdb
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.market_data import InstrumentType, OptionType

logger = logging.getLogger(__name__)
IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")


class SpreadCalibrationInsufficientError(RuntimeError):
    """Raised when logged live L1 snapshots do not yet meet calibration minimums."""


class SpreadSnapshotRecord(BaseModel):
    """Validated L1 orderbook snapshot for one NIFTY option or futures contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    captured_at_ist: datetime
    trade_date: date
    symbol: str = Field(default="NIFTY", min_length=1, max_length=16)
    contract_symbol: str = Field(min_length=1, max_length=64)
    instrument_type: InstrumentType
    expiry_date: date
    dte: int = Field(ge=0)
    strike_price: float | None = Field(default=None, gt=0.0)
    option_type: OptionType | None = None
    underlying_spot: float = Field(gt=0.0)
    india_vix: float | None = Field(default=None, gt=0.0)
    bid: float = Field(gt=0.0)
    ask: float = Field(gt=0.0)
    mid: float = Field(gt=0.0)
    spread_abs: float = Field(ge=0.0)
    spread_bps: float = Field(ge=0.0)
    spread_ticks: float = Field(ge=0.0)
    bid_qty: int = Field(ge=0)
    ask_qty: int = Field(ge=0)
    last_price: float = Field(ge=0.0)
    volume_contracts: int = Field(ge=0)
    open_interest_contracts: int = Field(ge=0)
    moneyness_pct: float | None = None
    broker_source: str = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def _validate_quote_and_contract(self) -> SpreadSnapshotRecord:
        if self.ask < self.bid:
            raise ValueError(f"Crossed/inverted L1 quote: ask ({self.ask}) < bid ({self.bid}).")
        if self.expiry_date < self.trade_date:
            raise ValueError("expiry_date cannot precede trade_date.")
        if self.instrument_type == InstrumentType.OPTIDX:
            if self.strike_price is None or self.option_type is None:
                raise ValueError("OPTIDX snapshot requires positive strike_price and option_type.")
        elif self.strike_price is not None or self.option_type is not None:
            raise ValueError("FUTIDX snapshot must have strike_price=None and option_type=None.")
        return self

    @classmethod
    def from_raw_quote(
        cls,
        *,
        captured_at_ist: datetime,
        trade_date: date,
        contract_symbol: str,
        instrument_type: InstrumentType,
        expiry_date: date,
        underlying_spot: float,
        bid: float,
        ask: float,
        bid_qty: int = 0,
        ask_qty: int = 0,
        last_price: float = 0.0,
        volume_contracts: int = 0,
        open_interest_contracts: int = 0,
        strike_price: float | None = None,
        option_type: OptionType | None = None,
        india_vix: float | None = None,
        tick_size: float = 0.05,
        broker_source: str = "csv_drop",
        symbol: str = "NIFTY",
    ) -> SpreadSnapshotRecord:
        """Normalize raw L1 bid/ask prices into spread bps, ticks, and moneyness."""
        mid_px = 0.5 * (float(bid) + float(ask))
        spr_abs = max(0.0, float(ask) - float(bid))
        spr_bps = (spr_abs / mid_px) * 10_000.0 if mid_px > 0.0 else 0.0
        spr_ticks = spr_abs / tick_size if tick_size > 0.0 else 0.0
        dte_val = max(0, (expiry_date - trade_date).days)
        mon_pct = (
            ((float(strike_price) / float(underlying_spot)) - 1.0) * 100.0
            if (instrument_type == InstrumentType.OPTIDX and strike_price is not None)
            else None
        )
        return cls(
            captured_at_ist=captured_at_ist,
            trade_date=trade_date,
            symbol=symbol.strip().upper(),
            contract_symbol=contract_symbol.strip().upper(),
            instrument_type=instrument_type,
            expiry_date=expiry_date,
            dte=dte_val,
            strike_price=strike_price,
            option_type=option_type,
            underlying_spot=float(underlying_spot),
            india_vix=float(india_vix) if india_vix is not None else None,
            bid=float(bid),
            ask=float(ask),
            mid=mid_px,
            spread_abs=spr_abs,
            spread_bps=spr_bps,
            spread_ticks=spr_ticks,
            bid_qty=int(bid_qty),
            ask_qty=int(ask_qty),
            last_price=float(last_price),
            volume_contracts=int(volume_contracts),
            open_interest_contracts=int(open_interest_contracts),
            moneyness_pct=mon_pct,
            broker_source=broker_source,
        )


SPREAD_SNAPSHOT_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "captured_at_ist": pl.Datetime("us"),
        "trade_date": pl.Date(),
        "symbol": pl.String(),
        "contract_symbol": pl.String(),
        "instrument_type": pl.String(),
        "expiry_date": pl.Date(),
        "dte": pl.Int32(),
        "strike_price": pl.Float64(),
        "option_type": pl.String(),
        "underlying_spot": pl.Float64(),
        "india_vix": pl.Float64(),
        "bid": pl.Float64(),
        "ask": pl.Float64(),
        "mid": pl.Float64(),
        "spread_abs": pl.Float64(),
        "spread_bps": pl.Float64(),
        "spread_ticks": pl.Float64(),
        "bid_qty": pl.Int64(),
        "ask_qty": pl.Int64(),
        "last_price": pl.Float64(),
        "volume_contracts": pl.Int64(),
        "open_interest_contracts": pl.Int64(),
        "moneyness_pct": pl.Float64(),
        "broker_source": pl.String(),
    }
)


def snapshots_to_polars(records: Sequence[SpreadSnapshotRecord]) -> pl.DataFrame:
    """Convert validated ``SpreadSnapshotRecord`` entries into a strongly typed Polars DataFrame."""
    if not records:
        return pl.DataFrame(schema=SPREAD_SNAPSHOT_POLARS_SCHEMA)
    rows = []
    for rec in records:
        ts = (
            rec.captured_at_ist.astimezone(IST_ZONE).replace(tzinfo=None)
            if rec.captured_at_ist.tzinfo is not None
            else rec.captured_at_ist
        )
        rows.append(
            {
                "captured_at_ist": ts,
                "trade_date": rec.trade_date,
                "symbol": rec.symbol,
                "contract_symbol": rec.contract_symbol,
                "instrument_type": rec.instrument_type.value,
                "expiry_date": rec.expiry_date,
                "dte": rec.dte,
                "strike_price": rec.strike_price,
                "option_type": rec.option_type.value if rec.option_type is not None else None,
                "underlying_spot": rec.underlying_spot,
                "india_vix": rec.india_vix,
                "bid": rec.bid,
                "ask": rec.ask,
                "mid": rec.mid,
                "spread_abs": rec.spread_abs,
                "spread_bps": rec.spread_bps,
                "spread_ticks": rec.spread_ticks,
                "bid_qty": rec.bid_qty,
                "ask_qty": rec.ask_qty,
                "last_price": rec.last_price,
                "volume_contracts": rec.volume_contracts,
                "open_interest_contracts": rec.open_interest_contracts,
                "moneyness_pct": rec.moneyness_pct,
                "broker_source": rec.broker_source,
            }
        )
    return pl.DataFrame(rows, schema=SPREAD_SNAPSHOT_POLARS_SCHEMA)


@runtime_checkable
class BrokerL1QuoteProvider(Protocol):
    """Abstract L1 quote collector protocol implemented by file drops or broker API adapters."""

    def fetch_snapshots(
        self,
        *,
        symbol: str = "NIFTY",
        tick_size: float = 0.05,
    ) -> list[SpreadSnapshotRecord]:
        """Fetch current L1 orderbook bid/ask snapshots for futures and near-ATM options."""
        ...


class FileDropL1QuoteProvider:
    """Import pre-captured L1 broker snapshots from CSV or JSON drop files."""

    def __init__(self, source_path: Path, *, broker_source: str = "file_drop") -> None:
        self._path = Path(source_path)
        self._broker_source = broker_source

    def fetch_snapshots(
        self,
        *,
        symbol: str = "NIFTY",
        tick_size: float = 0.05,
    ) -> list[SpreadSnapshotRecord]:
        """Parse and validate CSV or JSON rows into ``SpreadSnapshotRecord`` instances."""
        if not self._path.exists():
            raise FileNotFoundError(f"L1 quote file not found: {self._path}")
        if self._path.suffix.lower() == ".json":
            raw_rows: list[dict[str, Any]] = json.loads(self._path.read_text(encoding="utf-8"))
        else:
            raw_rows = pl.read_csv(self._path).to_dicts()

        out: list[SpreadSnapshotRecord] = []
        for row in raw_rows:
            inst = InstrumentType(str(row["instrument_type"]).strip().upper())
            opt_raw = row.get("option_type")
            opt = (
                OptionType(str(opt_raw).strip().upper())
                if opt_raw is not None and str(opt_raw).strip() not in ("", "XX", "None", "null")
                else None
            )
            strike_raw = row.get("strike_price")
            strike_val = (
                float(strike_raw)
                if (
                    inst == InstrumentType.OPTIDX
                    and strike_raw is not None
                    and str(strike_raw) != ""
                )
                else None
            )
            vix_raw = row.get("india_vix")
            vix_val = float(vix_raw) if vix_raw is not None and str(vix_raw) != "" else None
            ts_raw = row.get("captured_at_ist")
            ts_val = (
                datetime.fromisoformat(str(ts_raw))
                if ts_raw is not None and str(ts_raw).strip()
                else datetime.now(tz=IST_ZONE)
            )
            td_raw = row.get("trade_date")
            td_val = date.fromisoformat(str(td_raw)) if td_raw else ts_val.date()
            exp_val = date.fromisoformat(str(row["expiry_date"]))
            out.append(
                SpreadSnapshotRecord.from_raw_quote(
                    captured_at_ist=ts_val,
                    trade_date=td_val,
                    symbol=str(row.get("symbol") or symbol),
                    contract_symbol=str(row["contract_symbol"]),
                    instrument_type=inst,
                    expiry_date=exp_val,
                    strike_price=strike_val,
                    option_type=opt,
                    underlying_spot=float(row["underlying_spot"]),
                    india_vix=vix_val,
                    bid=float(row["bid"]),
                    ask=float(row["ask"]),
                    bid_qty=int(row.get("bid_qty") or 0),
                    ask_qty=int(row.get("ask_qty") or 0),
                    last_price=float(row.get("last_price") or 0.0),
                    volume_contracts=int(row.get("volume_contracts") or 0),
                    open_interest_contracts=int(row.get("open_interest_contracts") or 0),
                    tick_size=tick_size,
                    broker_source=str(row.get("broker_source") or self._broker_source),
                )
            )
        return out


class KiteEnvL1QuoteProvider:
    """Environment-authenticated Zerodha Kite Connect L1 quote adapter stub.

    Requires ``KITE_API_KEY`` and ``KITE_ACCESS_TOKEN`` plus ``kiteconnect`` installed;
    fails loudly if unconfigured instead of fabricating fallback quotes.
    """

    def __init__(self, trading_symbols: Sequence[str] = ()) -> None:
        self._symbols = tuple(trading_symbols)

    def fetch_snapshots(
        self,
        *,
        symbol: str = "NIFTY",
        tick_size: float = 0.05,
    ) -> list[SpreadSnapshotRecord]:
        """Fetch live quotes from Kite Connect if credentials & client are configured."""
        del symbol, tick_size
        api_key = os.environ.get("KITE_API_KEY", "").strip()
        access_token = os.environ.get("KITE_ACCESS_TOKEN", "").strip()
        if not api_key or not access_token:
            raise RuntimeError(
                "KITE_API_KEY and KITE_ACCESS_TOKEN environment variables are required for "
                "live Kite L1 spread logging."
            )
        if not self._symbols:
            raise ValueError("Provide explicit NSE NFO tradingsymbols (e.g. NFO:NIFTY...) to poll.")
        try:
            from kiteconnect import KiteConnect  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Install optional broker dependency `kiteconnect` or drop CSV/JSON broker "
                "snapshots using `--provider csv_json`."
            ) from exc

        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)
        raw_quotes: dict[str, Any] = kite.quote(list(self._symbols))
        raise NotImplementedError(
            f"Received {len(raw_quotes)} Kite quote(s); map instrument token metadata to "
            "SpreadSnapshotRecord.from_raw_quote() for your subscribed expiry/strike universe."
        )


class SpreadSnapshotLogger:
    """Append-only Hive-partitioned Parquet logger & DuckDB calibrator for live spreads."""

    def __init__(self, root_dir: Path = Path("data/live_spreads")) -> None:
        self._root_dir = Path(root_dir)

    @property
    def root_dir(self) -> Path:
        """Directory holding year-partitioned live bid/ask snapshot Parquet files."""
        return self._root_dir

    def append(self, records: Sequence[SpreadSnapshotRecord]) -> int:
        """Validate, deduplicate, and atomically append snapshots per trade year."""
        if not records:
            return 0
        new_df = snapshots_to_polars(records)
        years = sorted(
            {
                int(y)
                for y in new_df.get_column("trade_date").dt.year().unique().to_list()
                if y is not None
            }
        )
        total_written = 0
        for yr in years:
            sub = new_df.filter(pl.col("trade_date").dt.year() == yr)
            part_path = self._root_dir / f"year={yr}" / "snapshots.parquet"
            part_path.parent.mkdir(parents=True, exist_ok=True)
            if part_path.exists():
                prev = pl.read_parquet(part_path).cast(SPREAD_SNAPSHOT_POLARS_SCHEMA)
                combined = pl.concat([prev, sub], how="vertical")
            else:
                combined = sub
            combined = combined.unique(
                subset=["captured_at_ist", "contract_symbol", "broker_source"],
                keep="last",
            ).sort(["captured_at_ist", "contract_symbol"])
            tmp_path = part_path.with_name("snapshots.tmp.parquet")
            combined.write_parquet(tmp_path, compression="zstd", use_pyarrow=True)
            os.replace(tmp_path, part_path)
            total_written += sub.height
        logger.info("Logged %d L1 spread snapshot row(s) -> %s", total_written, self._root_dir)
        return total_written

    def load_all(
        self,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pl.DataFrame:
        """Load all recorded live L1 bid/ask snapshots cleanly via Parquet/DuckDB."""
        files = sorted(self._root_dir.glob("year=*/snapshots.parquet"))
        if not files:
            return pl.DataFrame(schema=SPREAD_SNAPSHOT_POLARS_SCHEMA)
        glob_str = str((self._root_dir / "year=*" / "snapshots.parquet").as_posix()).replace(
            "'", "''"
        )
        conn = duckdb.connect(":memory:")
        try:
            where_clauses: list[str] = []
            if start_date is not None:
                where_clauses.append(f"trade_date >= DATE '{start_date.isoformat()}'")
            if end_date is not None:
                where_clauses.append(f"trade_date <= DATE '{end_date.isoformat()}'")
            where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
            arrow_tbl = conn.sql(
                f"SELECT * FROM read_parquet('{glob_str}', hive_partitioning=true){where_sql} "
                "ORDER BY captured_at_ist, contract_symbol"
            ).to_arrow_table()
            out = pl.from_arrow(arrow_tbl)
            if not isinstance(out, pl.DataFrame):
                raise TypeError("Expected Polars DataFrame from spread logger query.")
            return out.select(list(SPREAD_SNAPSHOT_POLARS_SCHEMA.keys()))
        finally:
            conn.close()


def calibrate_spreads_pure(
    snapshots_df: pl.DataFrame,
    *,
    atm_band_pct: float = 2.0,
    min_days: int = 15,
    min_samples_per_bucket: int = 30,
    strict_sufficiency: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Aggregate empirical bid-ask spread statistics across instrument, DTE, and VIX buckets.

    Returns ``(summary_table_df, calibration_dict)`` where ``calibration_dict`` gives
    suggested placeholder-replacement values (median & P75 spread_bps) and flags whether
    sample sufficiency thresholds (``min_days`` and ``min_samples_per_bucket``) are met.
    """
    if snapshots_df.height == 0:
        raise ValueError("Cannot calibrate spreads from an empty snapshot frame.")

    n_days = int(snapshots_df.get_column("trade_date").n_unique())
    enriched = snapshots_df.with_columns(
        pl.when(pl.col("instrument_type") == "FUTIDX")
        .then(pl.lit("FUTURES"))
        .when(pl.col("moneyness_pct").abs() <= atm_band_pct)
        .then(pl.lit("ATM_OPTION"))
        .otherwise(pl.lit("WING_OPTION"))
        .alias("moneyness_bucket"),
        pl.when(pl.col("dte") <= 1)
        .then(pl.lit("EXPIRY_0_1D"))
        .when(pl.col("dte") <= 14)
        .then(pl.lit("WEEKLY_2_14D"))
        .otherwise(pl.lit("MONTHLY_15D_PLUS"))
        .alias("dte_bucket"),
        pl.when(pl.col("india_vix").is_null())
        .then(pl.lit("VIX_UNKNOWN"))
        .when(pl.col("india_vix") < 15.0)
        .then(pl.lit("VIX_CALM_<15"))
        .when(pl.col("india_vix") < 22.0)
        .then(pl.lit("VIX_ELEVATED_15_22"))
        .otherwise(pl.lit("VIX_STRESS_22_PLUS"))
        .alias("vix_bucket"),
    )

    summary = (
        enriched.group_by(["instrument_type", "moneyness_bucket", "dte_bucket", "vix_bucket"])
        .agg(
            pl.len().cast(pl.Int64).alias("samples"),
            pl.col("trade_date").n_unique().cast(pl.Int64).alias("distinct_days"),
            pl.col("spread_bps").median().alias("median_spread_bps"),
            pl.col("spread_bps").quantile(0.75).alias("p75_spread_bps"),
            pl.col("spread_bps").quantile(0.90).alias("p90_spread_bps"),
            pl.col("spread_abs").median().alias("median_spread_pts"),
            pl.col("spread_ticks").median().alias("median_spread_ticks"),
        )
        .sort(["instrument_type", "moneyness_bucket", "dte_bucket", "vix_bucket"])
    )

    def _bucket_stats(inst: str, moneyness: str | None = None) -> dict[str, Any]:
        sub = enriched.filter(pl.col("instrument_type") == inst)
        if moneyness is not None:
            sub = sub.filter(pl.col("moneyness_bucket") == moneyness)
        if sub.height == 0:
            return {"samples": 0, "median_bps": None, "p75_bps": None, "p90_bps": None}
        vals = sub.get_column("spread_bps").to_numpy()
        return {
            "samples": int(sub.height),
            "median_bps": float(np.median(vals)),
            "p75_bps": float(np.quantile(vals, 0.75)),
            "p90_bps": float(np.quantile(vals, 0.90)),
        }

    atm_opt = _bucket_stats("OPTIDX", "ATM_OPTION")
    fut = _bucket_stats("FUTIDX", None)
    sufficient = (
        n_days >= min_days
        and atm_opt["samples"] >= min_samples_per_bucket
        and fut["samples"] >= min_samples_per_bucket
    )
    if strict_sufficiency and not sufficient:
        raise SpreadCalibrationInsufficientError(
            f"Insufficient live spread data for production calibration: days={n_days} "
            f"(need >= {min_days}), atm_opt_samples={atm_opt['samples']} "
            f"(need >= {min_samples_per_bucket}), fut_samples={fut['samples']}."
        )

    calibration = {
        "distinct_days": n_days,
        "total_snapshots": int(snapshots_df.height),
        "sufficient_for_costs_yaml": bool(sufficient),
        "atm_option": atm_opt,
        "futures": fut,
        "min_days_required": int(min_days),
        "min_samples_per_bucket": int(min_samples_per_bucket),
    }
    return summary, calibration
