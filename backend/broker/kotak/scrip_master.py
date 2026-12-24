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

from backend.broker.kotak.client import KotakDataClientError, KotakDataOnlyClient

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
    expiries: tuple[date, ...] = ()


def _pick_first_column(columns: set[str], candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    return None


NSE_EPOCH_OFFSET_SECONDS = 315_532_800  # 1980-01-01T00:00:00Z - 1970-01-01T00:00:00Z


def _parse_expiry_value(
    raw_value: Any,
    *,
    epoch_tz: Literal["UTC", "IST"] = "UTC",
    epoch_base: Literal["unix1970", "nse1980"] = "unix1970",
) -> date:
    if raw_value is None:
        raise ScripMasterError("Encountered null pExpiryDate in scrip master.")
    text = str(raw_value).strip()
    if not text:
        raise ScripMasterError("Encountered blank pExpiryDate in scrip master.")

    try:
        epoch = float(text)
        if epoch_base == "nse1980":
            epoch += NSE_EPOCH_OFFSET_SECONDS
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
    expiry_epoch_base: Literal["nse1980", "unix1970"] = "nse1980",
) -> pl.DataFrame:
    """Parse and validate Kotak Neo ``nse_fo`` CSV into typed normalized Polars rows."""
    if not csv_text.strip():
        raise ScripMasterError("Scrip master CSV content is empty.")

    raw_df = pl.read_csv(
        io.StringIO(csv_text),
        infer_schema=False,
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
            expiry_date=_parse_expiry_value(
                row["pExpiryDate"],
                epoch_tz=expiry_epoch_tz,
                epoch_base=expiry_epoch_base,
            ),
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


def extract_spot_from_option_chain_payload(payload: dict[str, Any]) -> float | None:
    """Extract positive underlying spot LTP/prevClose from ``option_chain`` payload."""
    spot_obj = payload.get("spot")
    if not isinstance(spot_obj, dict):
        return None
    for key in ("ltp", "prevClose", "close"):
        raw = spot_obj.get(key)
        if raw is None:
            continue
        try:
            val = float(str(raw).strip())
        except ValueError:
            continue
        if val > 0.0:
            return val
    return None


def parse_option_chain_payload(
    payload: dict[str, Any],
    *,
    underlying_symbol: str = "NIFTY",
    default_exchange_segment: str = "nse_fo",
    default_tick_size: float = 0.05,
) -> pl.DataFrame:
    """Normalize Kotak ``option_chain`` JSON payload into ``SCRIP_MASTER_POLARS_SCHEMA``."""
    common = payload.get("common_data")
    common_dict = common if isinstance(common, dict) else {}
    raw_lot = common_dict.get("mktLot", 1)
    try:
        lot_size = int(float(str(raw_lot)))
    except ValueError as exc:
        raise ScripMasterError(f"Invalid mktLot in option_chain common_data: {raw_lot!r}") from exc
    if lot_size < 1:
        raise ScripMasterError(f"Non-positive mktLot in option_chain common_data: {lot_size}")

    common_exch = str(common_dict.get("exSeg") or default_exchange_segment).strip().lower()
    common_exp_str = str(common_dict.get("expiryDt") or "").strip()
    target_symbol = str(common_dict.get("unlSymbol") or underlying_symbol).strip().upper()

    records: list[dict[str, Any]] = []
    for side_key, fallback_opt in (("call", "CE"), ("put", "PE")):
        rows = payload.get(side_key)
        if not isinstance(rows, list):
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            inst = item.get("inst")
            if not isinstance(inst, dict):
                continue
            neo_sym = str(inst.get("neoSymbol") or "").strip()
            if "|" in neo_sym:
                exch_seg, tok = neo_sym.split("|", 1)
                exch_seg = exch_seg.strip().lower() or common_exch
                tok = tok.strip()
            else:
                exch_seg = common_exch
                tok = neo_sym
            trading_symbol = str(inst.get("symbol") or "").strip()
            if not tok or not trading_symbol:
                continue

            raw_opt = str(inst.get("optType") or fallback_opt).strip().upper()
            if raw_opt not in {"CE", "PE"}:
                continue
            opt_lit: Literal["CE", "PE"] = "CE" if raw_opt == "CE" else "PE"

            raw_strike = inst.get("strkPrc")
            if raw_strike is None:
                continue
            strike_val = float(str(raw_strike))
            if strike_val <= 0.0:
                continue

            exp_raw = str(inst.get("exp") or common_exp_str).strip()
            if not exp_raw:
                continue
            expiry_dt = _parse_expiry_value(exp_raw, epoch_tz="UTC")

            rec = ScripMasterRecord(
                exchange_segment=exch_seg,
                instrument_token=tok,
                trading_symbol=trading_symbol,
                underlying_symbol=target_symbol,
                option_type=opt_lit,
                expiry_date=expiry_dt,
                strike_price=round(strike_val, 4),
                lot_size=lot_size,
                tick_size=default_tick_size,
            )
            records.append(rec.model_dump())

    if not records:
        raise ScripMasterError(
            f"option_chain returned zero usable CE/PE contracts for {target_symbol!r}."
        )
    return (
        pl.DataFrame(records, schema=SCRIP_MASTER_POLARS_SCHEMA)
        .unique(subset=["instrument_token"], keep="first")
        .sort(["expiry_date", "strike_price", "option_type", "instrument_token"])
    )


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


def ensure_daily_instruments(
    client: KotakDataOnlyClient,
    *,
    trade_date: date,
    cache_dir: Path,
    exchange_segment: str = "nse_fo",
    underlying_symbol: str = "NIFTY",
    force_refresh: bool = False,
) -> tuple[pl.DataFrame, float | None, str]:
    """Load today's NIFTY option contracts via scrip_master or ``option_chain`` fallback."""
    day_dir = cache_dir / f"date={trade_date.isoformat()}"
    parquet_path = day_dir / f"{underlying_symbol.lower()}_{exchange_segment}.parquet"

    if parquet_path.exists() and not force_refresh:
        logger.info("Using cached instruments Parquet for %s from %s.", trade_date, parquet_path)
        return pl.read_parquet(parquet_path), None, "cache"

    try:
        df = ensure_daily_scrip_master(
            client,
            trade_date=trade_date,
            cache_dir=cache_dir,
            exchange_segment=exchange_segment,
            underlying_symbol=underlying_symbol,
            force_refresh=force_refresh,
        )
        return df, None, "scrip_master"
    except KotakDataClientError as scrip_exc:
        logger.warning(
            "scrip_master unavailable (%s); falling back to market-data expiries + option_chain.",
            scrip_exc,
        )

    exp_payload = client.get_expiries(
        exchange=exchange_segment,
        underlying=underlying_symbol,
        instrument_type="option",
    )
    raw_expiries = exp_payload.get("expiries")
    if not isinstance(raw_expiries, list) or not raw_expiries:
        raise KotakDataClientError(
            f"expiries({exchange_segment}, {underlying_symbol}) returned no expiries."
        )
    live_dates = sorted(
        d
        for d in (_parse_expiry_value(x, epoch_tz="UTC") for x in raw_expiries)
        if d >= trade_date
    )
    if not live_dates:
        raise KotakDataClientError(f"No live expiries found >= {trade_date}.")
    nearest_expiry = live_dates[0]

    oc_payload = client.get_option_chain(
        exchange=exchange_segment,
        underlying=underlying_symbol,
        expiry=nearest_expiry.isoformat(),
        instrument_type="option",
        count=25,
    )
    parsed = parse_option_chain_payload(
        oc_payload,
        underlying_symbol=underlying_symbol,
        default_exchange_segment=exchange_segment,
    )
    _atomic_write_parquet(parquet_path, parsed)
    spot_val = extract_spot_from_option_chain_payload(oc_payload)
    logger.info(
        "Loaded %d %s options (expiry=%s) via option_chain fallback and cached to %s.",
        parsed.height,
        underlying_symbol,
        nearest_expiry,
        parquet_path,
    )
    return parsed, spot_val, "option_chain"


def select_nearest_expiry_band(
    options_df: pl.DataFrame,
    *,
    as_of_date: date,
    spot_price: float,
    strike_band_points: float = 500.0,
    max_subscriptions: int = 1000,
    include_spot_subscription: bool = True,
    expiry_count: int = 1,
) -> SelectedOptionUniverse:
    """Select CE/PE contracts across nearest ``expiry_count`` expiries within strike band."""
    if spot_price <= 0.0:
        raise ValueError(f"spot_price must be positive, got {spot_price}.")
    if max_subscriptions < 2:
        raise ValueError(f"max_subscriptions must be >= 2, got {max_subscriptions}.")
    if expiry_count < 1:
        raise ValueError(f"expiry_count must be >= 1, got {expiry_count}.")

    live_expiries = (
        options_df.filter(pl.col("expiry_date") >= as_of_date)
        .filter(pl.col("option_type").is_in(["CE", "PE"]))
    )
    if live_expiries.is_empty():
        raise ScripMasterError(f"No live option expiries found on or after {as_of_date}.")

    distinct_expiries = sorted(
        d for d in live_expiries.get_column("expiry_date").unique().to_list() if isinstance(d, date)
    )
    if not distinct_expiries:
        raise ScripMasterError(f"No valid expiry dates found on or after {as_of_date}.")
    selected_expiries = tuple(distinct_expiries[:expiry_count])

    in_band = live_expiries.filter(pl.col("expiry_date").is_in(list(selected_expiries))).filter(
        (pl.col("strike_price") - spot_price).abs() <= strike_band_points + 1e-9
    )
    if in_band.is_empty():
        raise ScripMasterError(
            f"No options found within +-{strike_band_points} pts of spot {spot_price:.2f} "
            f"for expiries {list(selected_expiries)}."
        )

    # Prioritize nearest expiry first, then closest to ATM so truncation protects front ATM wings.
    prioritized = in_band.with_columns(
        (pl.col("strike_price") - spot_price).abs().alias("_dist")
    ).sort(["expiry_date", "_dist", "strike_price", "option_type", "instrument_token"])

    total_candidates = prioritized.height
    option_slots = max_subscriptions - (1 if include_spot_subscription else 0)
    truncated = total_candidates > option_slots
    if truncated:
        logger.warning(
            "Option candidate count (%d) exceeds remaining WS subscription budget (%d); "
            "keeping nearest-expiry and nearest-to-ATM contracts only.",
            total_candidates,
            option_slots,
        )
        prioritized = prioritized.head(option_slots)

    final_df = prioritized.drop("_dist").sort(["expiry_date", "strike_price", "option_type"])
    contracts: list[ScripMasterRecord] = [
        ScripMasterRecord.model_validate(row) for row in final_df.iter_rows(named=True)
    ]
    actual_expiries = tuple(sorted({c.expiry_date for c in contracts}))
    lot_sizes = {c.lot_size for c in contracts}
    if len(lot_sizes) != 1:
        logger.warning(
            "Multiple lot sizes found across selected expiries %s: %s",
            list(actual_expiries),
            lot_sizes,
        )

    token_map = {c.instrument_token: c for c in contracts}
    symbol_map = {c.trading_symbol: c for c in contracts}

    return SelectedOptionUniverse(
        as_of_date=as_of_date,
        nearest_expiry=actual_expiries[0],
        spot_reference=float(spot_price),
        strike_band_points=float(strike_band_points),
        contracts=tuple(contracts),
        token_to_contract=token_map,
        symbol_to_contract=symbol_map,
        lot_size=contracts[0].lot_size,
        total_candidates_in_band=total_candidates,
        truncated_for_subscription_limit=truncated,
        expiries=actual_expiries,
    )


def select_nearest_futures_contract(
    instruments_df: pl.DataFrame,
    *,
    as_of_date: date,
) -> ScripMasterRecord | None:
    """Select the nearest unexpired futures (``option_type == 'XX'``) contract, if present."""
    if instruments_df.is_empty():
        return None
    futs = (
        instruments_df.filter(pl.col("expiry_date") >= as_of_date)
        .filter(pl.col("option_type") == "XX")
        .sort(["expiry_date", "instrument_token"])
    )
    if futs.is_empty():
        return None
    return ScripMasterRecord.model_validate(next(futs.iter_rows(named=True)))


def parse_futures_chain_payload(
    payload: dict[str, Any],
    *,
    underlying_symbol: str = "NIFTY",
    default_exchange_segment: str = "nse_fo",
    default_tick_size: float = 0.05,
) -> pl.DataFrame:
    """Defensively parse Kotak ``option_chain(..., instrument_type='fut')`` payload."""
    common = payload.get("common_data")
    common_dict = common if isinstance(common, dict) else {}
    raw_lot = common_dict.get("mktLot", 1)
    try:
        lot_size = max(1, int(float(str(raw_lot))))
    except ValueError:
        lot_size = 1
    common_exch = str(common_dict.get("exSeg") or default_exchange_segment).strip().lower()
    common_exp_str = str(common_dict.get("expiryDt") or "").strip()
    target_symbol = str(common_dict.get("unlSymbol") or underlying_symbol).strip().upper()

    candidate_items: list[dict[str, Any]] = []
    for key in ("future", "futures", "fut", "data", "contracts"):
        val = payload.get(key)
        if isinstance(val, list):
            candidate_items.extend(x for x in val if isinstance(x, dict))
        elif isinstance(val, dict):
            candidate_items.append(val)

    records: list[dict[str, Any]] = []
    for item in candidate_items:
        raw_inst = item.get("inst")
        inst: dict[str, Any] = raw_inst if isinstance(raw_inst, dict) else item
        neo_sym = str(inst.get("neoSymbol") or inst.get("pSymbol") or "").strip()
        if "|" in neo_sym:
            exch_seg, tok = neo_sym.split("|", 1)
            exch_seg = exch_seg.strip().lower() or common_exch
            tok = tok.strip()
        else:
            exch_seg = common_exch
            tok = neo_sym
        trading_symbol = str(inst.get("symbol") or inst.get("pTrdSymbol") or "").strip()
        exp_raw = str(inst.get("exp") or inst.get("expiryDt") or common_exp_str).strip()
        if not tok or not trading_symbol or not exp_raw:
            continue
        try:
            expiry_dt = _parse_expiry_value(exp_raw, epoch_tz="UTC")
        except ScripMasterError:
            continue
        rec_lot = lot_size
        raw_item_lot = inst.get("mktLot") or inst.get("lotSize")
        if raw_item_lot is not None:
            try:
                rec_lot = max(1, int(float(str(raw_item_lot))))
            except ValueError:
                rec_lot = lot_size
        rec = ScripMasterRecord(
            exchange_segment=exch_seg,
            instrument_token=tok,
            trading_symbol=trading_symbol,
            underlying_symbol=target_symbol,
            option_type="XX",
            expiry_date=expiry_dt,
            strike_price=0.0,
            lot_size=rec_lot,
            tick_size=default_tick_size,
        )
        records.append(rec.model_dump())

    if not records:
        return pl.DataFrame(schema=SCRIP_MASTER_POLARS_SCHEMA)
    return (
        pl.DataFrame(records, schema=SCRIP_MASTER_POLARS_SCHEMA)
        .unique(subset=["instrument_token"], keep="first")
        .sort(["expiry_date", "instrument_token"])
    )


def ensure_daily_futures_contract(
    client: KotakDataOnlyClient,
    *,
    trade_date: date,
    cache_dir: Path,
    exchange_segment: str = "nse_fo",
    underlying_symbol: str = "NIFTY",
    force_refresh: bool = False,
) -> ScripMasterRecord | None:
    """Best-effort load/cache of nearest unexpired NIFTY futures contract for spread capture."""
    day_dir = cache_dir / f"date={trade_date.isoformat()}"
    fut_parquet = day_dir / f"{underlying_symbol.lower()}_fut_{exchange_segment}.parquet"
    csv_path = day_dir / f"{exchange_segment}.csv"

    if fut_parquet.exists() and not force_refresh:
        cached = pl.read_parquet(fut_parquet)
        return select_nearest_futures_contract(cached, as_of_date=trade_date)

    # 1. Reuse already-downloaded scrip master CSV if present (zero extra network calls).
    if csv_path.exists():
        try:
            df = parse_nse_fo_scrip_master_csv(
                csv_path.read_text(encoding="utf-8"),
                underlying_symbol=underlying_symbol,
                default_exchange_segment=exchange_segment,
                include_futures=True,
            )
            fut_df = df.filter(pl.col("option_type") == "XX")
            if not fut_df.is_empty():
                _atomic_write_parquet(fut_parquet, fut_df)
                return select_nearest_futures_contract(fut_df, as_of_date=trade_date)
        except Exception as exc:
            logger.debug("Could not extract futures from cached %s: %s", csv_path, exc)

    # 2. Fall back to market-data futures expiries + futures chain endpoint.
    try:
        exp_payload = client.get_expiries(
            exchange=exchange_segment,
            underlying=underlying_symbol,
            instrument_type="fut",
        )
        raw_expiries = exp_payload.get("expiries")
        if isinstance(raw_expiries, list) and raw_expiries:
            live_dates = sorted(
                d
                for d in (_parse_expiry_value(x, epoch_tz="UTC") for x in raw_expiries)
                if d >= trade_date
            )
            if live_dates:
                nearest_exp = live_dates[0]
                chain_payload = client.get_option_chain(
                    exchange=exchange_segment,
                    underlying=underlying_symbol,
                    expiry=nearest_exp.isoformat(),
                    instrument_type="fut",
                )
                fut_df = parse_futures_chain_payload(
                    chain_payload,
                    underlying_symbol=underlying_symbol,
                    default_exchange_segment=exchange_segment,
                )
                if not fut_df.is_empty():
                    _atomic_write_parquet(fut_parquet, fut_df)
                    rec = select_nearest_futures_contract(fut_df, as_of_date=trade_date)
                    if rec is not None:
                        logger.info(
                            "Loaded nearest %s future %s (expiry=%s) for spread capture.",
                            underlying_symbol,
                            rec.trading_symbol,
                            rec.expiry_date,
                        )
                        return rec
    except Exception as exc:
        logger.warning(
            "Nearest %s futures contract unavailable for spread capture (%s); continuing "
            "with spot + options only.",
            underlying_symbol,
            exc,
        )
    return None
