"""Daily Kotak Neo F&O scrip master downloader, parser, and NIFTY strike-band selector."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from kotak_paper.client import KotakDataClientError, KotakDataOnlyClient

logger = logging.getLogger(__name__)
IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")

SCRIP_MASTER_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "underlying_symbol": pl.String(),
    "option_type": pl.String(),
    "expiry_date": pl.Date(),
    "strike_price": pl.Float64(),
    "lot_size": pl.Int64(),
    "tick_size": pl.Float64(),
}

_LOT_SIZE_COLUMNS = ("lLotSize", "iLotSize", "pLotSize", "lot_size", "iBnfLotSize")
_TICK_SIZE_COLUMNS = ("dTickSize;", "dTickSize", "iTickSize", "tick_size")
_STRIKE_COLUMNS = ("dStrikePrice;", "dStrikePrice", "strike_price")
_EXCHANGE_SEG_COLUMNS = ("pExchSeg", "pExchange", "exchange_segment")


class ScripMasterError(RuntimeError):
    """Raised when scrip master download or header/row validation fails."""


class ScripMasterRecord(BaseModel):
    """Validated derivative instrument entry from Kotak Neo daily scrip master."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_segment: str = Field(min_length=1)
    instrument_token: str = Field(min_length=1)
    trading_symbol: str = Field(min_length=1)
    underlying_symbol: str = Field(min_length=1)
    option_type: Literal["CE", "PE", "XX"]
    expiry_date: date
    strike_price: float = Field(ge=0.0)
    lot_size: int = Field(ge=1)
    tick_size: float = Field(gt=0.0)


@dataclass(frozen=True)
class SelectedOptionUniverse:
    """Nearest-expiry CE/PE contract set within the configured spot strike band."""

    as_of_date: date
    nearest_expiry: date
    spot_reference: float
    strike_band_points: float
    contracts: tuple[ScripMasterRecord, ...]
    token_to_contract: dict[str, ScripMasterRecord]
    symbol_to_contract: dict[str, ScripMasterRecord]
    lot_size: int
    total_candidates_in_band: int
    truncated_for_subscription_limit: bool


def _pick_first_column(columns: set[str], candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    return None


def _parse_expiry_value(
    raw_value: Any,
    *,
    epoch_tz: Literal["UTC", "IST"] = "UTC",
) -> date:
    if raw_value is None:
        raise ScripMasterError("Encountered null pExpiryDate in scrip master.")
    text = str(raw_value).strip()
    if not text:
        raise ScripMasterError("Encountered blank pExpiryDate in scrip master.")

    try:
        epoch = float(text)
        tz = UTC if epoch_tz == "UTC" else IST_ZONE
        return datetime.fromtimestamp(epoch, tz=tz).date()
    except ValueError:
        pass

    for fmt in ("%d%b%Y", "%Y-%m-%d", "%d-%m-%Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ScripMasterError(f"Unrecognized pExpiryDate format in scrip master: {text!r}")


def _scale_kotak_strike(raw_strike: float, source_col: str, sample_median: float) -> float:
    if source_col == "dStrikePrice;":
        return float(raw_strike) / 100.0
    # Kotak stores dStrikePrice*100 without decimal when unscaled; guard only if clearly *100
    if source_col == "dStrikePrice" and sample_median >= 500_000.0:
        return float(raw_strike) / 100.0
    return float(raw_strike)


def parse_nse_fo_scrip_master_csv(
    csv_text: str,
    *,
    underlying_symbol: str = "NIFTY",
    default_exchange_segment: str = "nse_fo",
    include_futures: bool = False,
    expiry_epoch_tz: Literal["UTC", "IST"] = "UTC",
) -> pl.DataFrame:
    """Parse and validate Kotak Neo ``nse_fo`` CSV into typed normalized Polars rows."""
    if not csv_text.strip():
        raise ScripMasterError("Scrip master CSV content is empty.")

    raw_df = pl.read_csv(
        io.StringIO(csv_text),
        infer_schema_length=2000,
        truncate_ragged_lines=False,
    )
    raw_df = raw_df.rename({col: col.strip() for col in raw_df.columns})
    cols = set(raw_df.columns)

    required_core = {"pSymbol", "pTrdSymbol", "pSymbolName", "pOptionType", "pExpiryDate"}
    missing_core = sorted(required_core - cols)
    if missing_core:
        raise ScripMasterError(
            f"Scrip master CSV missing required columns {missing_core}. "
            f"Available columns: {sorted(cols)}"
        )

    strike_col = _pick_first_column(cols, _STRIKE_COLUMNS)
    if strike_col is None:
        raise ScripMasterError(
            f"Scrip master CSV missing strike column (expected one of {_STRIKE_COLUMNS}). "
            f"Available columns: {sorted(cols)}"
        )

    lot_col = _pick_first_column(cols, _LOT_SIZE_COLUMNS)
    if lot_col is None:
        raise ScripMasterError(
            f"Scrip master CSV missing lot size column (expected one of {_LOT_SIZE_COLUMNS}). "
            f"Available columns: {sorted(cols)}"
        )

    tick_col = _pick_first_column(cols, _TICK_SIZE_COLUMNS)
    exch_col = _pick_first_column(cols, _EXCHANGE_SEG_COLUMNS)

    target_symbol = underlying_symbol.strip().upper()
    allowed_opt_types = {"CE", "PE", "XX"} if include_futures else {"CE", "PE"}

    filtered = raw_df.filter(
        pl.col("pSymbolName").cast(pl.String).str.strip_chars().str.to_uppercase() == target_symbol
    ).filter(
        pl.col("pOptionType")
        .cast(pl.String)
        .str.strip_chars()
        .str.to_uppercase()
        .is_in(sorted(allowed_opt_types))
    )
    if filtered.is_empty():
        raise ScripMasterError(
            f"No rows found in scrip master for underlying={target_symbol!r} "
            f"and option_types={sorted(allowed_opt_types)}."
        )

    raw_strikes = (
        filtered.get_column(strike_col).cast(pl.Float64, strict=False).drop_nulls()
    )
    med_val = raw_strikes.median()
    sample_median = float(med_val) if isinstance(med_val, (int, float)) else 0.0

    records: list[dict[str, Any]] = []
    for row in filtered.iter_rows(named=True):
        raw_opt = str(row["pOptionType"]).strip().upper()
        opt_type: Literal["CE", "PE", "XX"]
        if raw_opt == "CE":
            opt_type = "CE"
        elif raw_opt == "PE":
            opt_type = "PE"
        else:
            opt_type = "XX"
        raw_strike_val = row.get(strike_col)
        if opt_type in {"CE", "PE"}:
            if raw_strike_val is None or str(raw_strike_val).strip() == "":
                raise ScripMasterError(
                    f"Missing strike price on option row {row.get('pTrdSymbol')!r}."
                )
            strike_inr = _scale_kotak_strike(
                float(str(raw_strike_val)), strike_col, sample_median
            )
            if strike_inr <= 0.0:
                raise ScripMasterError(
                    f"Non-positive option strike {strike_inr} on {row.get('pTrdSymbol')!r}."
                )
        else:
            strike_inr = (
                0.0
                if raw_strike_val is None or str(raw_strike_val).strip() == ""
                else max(
                    0.0,
                    _scale_kotak_strike(float(str(raw_strike_val)), strike_col, sample_median),
                )
            )

        raw_lot = row.get(lot_col)
        if raw_lot is None or int(float(str(raw_lot))) < 1:
            raise ScripMasterError(
                f"Invalid lot size {raw_lot!r} on row {row.get('pTrdSymbol')!r}."
            )
        lot_size = int(float(str(raw_lot)))

        tick_size = 0.05
        if tick_col is not None and row.get(tick_col) is not None:
            raw_tick = float(str(row[tick_col]))
            if raw_tick > 0.0:
                if tick_col == "dTickSize;" and raw_tick >= 1.0:
                    tick_size = raw_tick / 100.0
                else:
                    tick_size = raw_tick

        exch_seg = (
            str(row[exch_col]).strip().lower()
            if exch_col is not None
            and row.get(exch_col) is not None
            and str(row[exch_col]).strip()
            else default_exchange_segment
        )

        rec = ScripMasterRecord(
            exchange_segment=exch_seg,
            instrument_token=str(row["pSymbol"]).strip(),
            trading_symbol=str(row["pTrdSymbol"]).strip(),
            underlying_symbol=target_symbol,
            option_type=opt_type,
            expiry_date=_parse_expiry_value(row["pExpiryDate"], epoch_tz=expiry_epoch_tz),
            strike_price=round(strike_inr, 4),
            lot_size=lot_size,
            tick_size=tick_size,
        )
        records.append(rec.model_dump())

    df = pl.DataFrame(records, schema=SCRIP_MASTER_POLARS_SCHEMA)
    return df.unique(subset=["instrument_token"], keep="first").sort(
        ["expiry_date", "strike_price", "option_type", "instrument_token"]
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    df.write_parquet(tmp_path)
    tmp_path.replace(path)


def ensure_daily_scrip_master(
    client: KotakDataOnlyClient,
    *,
    trade_date: date,
    cache_dir: Path,
    exchange_segment: str = "nse_fo",
    underlying_symbol: str = "NIFTY",
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Download today's scrip master once per day (or load cached Parquet on restart)."""
    day_dir = cache_dir / f"date={trade_date.isoformat()}"
    parquet_path = day_dir / f"{underlying_symbol.lower()}_{exchange_segment}.parquet"
    csv_path = day_dir / f"{exchange_segment}.csv"

    if parquet_path.exists() and not force_refresh:
        logger.info("Using cached scrip master Parquet for %s from %s.", trade_date, parquet_path)
        return pl.read_parquet(parquet_path)

    urls = client.get_scrip_master_urls(exchange_segment=exchange_segment)
    matching = [u for u in urls if exchange_segment.lower() in u.lower()]
    target_url = matching[0] if matching else (urls[0] if urls else "")
    if not target_url:
        raise KotakDataClientError(
            f"No scrip master CSV URL returned for exchange_segment={exchange_segment!r}."
        )

    csv_text = client.download_text(target_url)
    parsed = parse_nse_fo_scrip_master_csv(
        csv_text,
        underlying_symbol=underlying_symbol,
        default_exchange_segment=exchange_segment,
    )
    _atomic_write_text(csv_path, csv_text)
    _atomic_write_parquet(parquet_path, parsed)
    logger.info(
        "Downloaded and cached %d %s option contracts from scrip master for %s.",
        parsed.height,
        underlying_symbol,
        trade_date,
    )
    return parsed


def select_nearest_expiry_band(
    options_df: pl.DataFrame,
    *,
    as_of_date: date,
    spot_price: float,
    strike_band_points: float = 500.0,
    max_subscriptions: int = 120,
    include_spot_subscription: bool = True,
) -> SelectedOptionUniverse:
    """Select nearest-expiry CE and PE contracts within ``+-strike_band_points`` of spot."""
    if spot_price <= 0.0:
        raise ValueError(f"spot_price must be positive, got {spot_price}.")
    if max_subscriptions < 2:
        raise ValueError(f"max_subscriptions must be >= 2, got {max_subscriptions}.")

    live_expiries = (
        options_df.filter(pl.col("expiry_date") >= as_of_date)
        .filter(pl.col("option_type").is_in(["CE", "PE"]))
    )
    if live_expiries.is_empty():
        raise ScripMasterError(f"No live option expiries found on or after {as_of_date}.")

    nearest_expiry = live_expiries.get_column("expiry_date").min()
    if not isinstance(nearest_expiry, date):
        raise ScripMasterError(f"Unexpected nearest_expiry type: {type(nearest_expiry)}")

    in_band = live_expiries.filter(pl.col("expiry_date") == nearest_expiry).filter(
        (pl.col("strike_price") - spot_price).abs() <= strike_band_points + 1e-9
    )
    if in_band.is_empty():
        raise ScripMasterError(
            f"No options found within +-{strike_band_points} pts of spot {spot_price:.2f} "
            f"for expiry {nearest_expiry}."
        )

    # Sort closest to spot first so if max_subscriptions truncates, ATM wings stay prioritized.
    prioritized = in_band.with_columns(
        (pl.col("strike_price") - spot_price).abs().alias("_dist")
    ).sort(["_dist", "strike_price", "option_type", "instrument_token"])

    total_candidates = prioritized.height
    option_slots = max_subscriptions - (1 if include_spot_subscription else 0)
    truncated = total_candidates > option_slots
    if truncated:
        logger.warning(
            "Option candidate count (%d) exceeds remaining WS subscription budget (%d); "
            "keeping nearest-to-ATM contracts only.",
            total_candidates,
            option_slots,
        )
        prioritized = prioritized.head(option_slots)

    final_df = prioritized.drop("_dist").sort(["strike_price", "option_type"])
    contracts: list[ScripMasterRecord] = [
        ScripMasterRecord.model_validate(row) for row in final_df.iter_rows(named=True)
    ]
    lot_sizes = {c.lot_size for c in contracts}
    if len(lot_sizes) != 1:
        logger.warning(
            "Multiple lot sizes found on nearest expiry %s: %s",
            nearest_expiry,
            lot_sizes,
        )

    token_map = {c.instrument_token: c for c in contracts}
    symbol_map = {c.trading_symbol: c for c in contracts}

    return SelectedOptionUniverse(
        as_of_date=as_of_date,
        nearest_expiry=nearest_expiry,
        spot_reference=float(spot_price),
        strike_band_points=float(strike_band_points),
        contracts=tuple(contracts),
        token_to_contract=token_map,
        symbol_to_contract=symbol_map,
        lot_size=contracts[0].lot_size,
        total_candidates_in_band=total_candidates,
        truncated_for_subscription_limit=truncated,
    )
