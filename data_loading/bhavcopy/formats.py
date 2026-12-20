"""Column maps, format auto-detection, and pure parsers for OLD and UDiFF NSE F&O files."""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

import polars as pl

from contracts.market_data import InstrumentType, OptionType
from contracts.processing import BhavcopyConfig

logger = logging.getLogger(__name__)


class BhavcopyFormatError(ValueError):
    """Raised when a bhavcopy header or payload cannot be parsed unambiguously."""


class BhavcopyFormatKind(StrEnum):
    """Supported NSE F&O bhavcopy raw schema epochs."""

    OLD = "old"
    UDIFF = "udiff"


PARSED_BHAVCOPY_SCHEMA: pl.Schema = pl.Schema(
    {
        "trade_date": pl.Date(),
        "symbol": pl.String(),
        "instrument_type": pl.String(),
        "expiry_date": pl.Date(),
        "strike_price": pl.Float64(),
        "option_type": pl.String(),
        "open": pl.Float64(),
        "high": pl.Float64(),
        "low": pl.Float64(),
        "close": pl.Float64(),
        "settle_price": pl.Float64(),
        "raw_volume": pl.Int64(),
        "raw_oi": pl.Int64(),
        "raw_oi_chg": pl.Int64(),
        "turnover_inr": pl.Float64(),
        "raw_lot_size": pl.Int32(),
        "raw_underlying_spot": pl.Float64(),
        "contract_symbol": pl.String(),
        "source_format": pl.String(),
    }
)


def detect_bhavcopy_format(
    headers: Sequence[str],
    config: BhavcopyConfig,
    *,
    source_name: str = "<memory>",
) -> BhavcopyFormatKind:
    """Auto-detect OLD vs UDiFF bhavcopy format from CSV header, failing loudly on unknown cols."""
    cleaned = [col.strip() for col in headers]
    if not cleaned or any(col == "" for col in cleaned):
        raise BhavcopyFormatError(
            f"Bhavcopy header in {source_name} is empty or contains blank column names: {cleaned}."
        )
    if len(set(cleaned)) != len(cleaned):
        dupes = sorted({c for c in cleaned if cleaned.count(c) > 1})
        raise BhavcopyFormatError(
            f"Duplicate column name(s) in {source_name}: {dupes}."
        )

    actual_set = set(cleaned)
    old_set = set(config.old_format.columns)
    new_set = set(config.new_format.columns)

    if actual_set == old_set:
        return BhavcopyFormatKind.OLD
    if actual_set == new_set:
        return BhavcopyFormatKind.UDIFF

    old_overlap = len(actual_set & old_set)
    new_overlap = len(actual_set & new_set)
    if new_overlap >= old_overlap:
        closest_name = "UDiFF (new_format)"
        ref_set = new_set
    else:
        closest_name = "legacy (old_format)"
        ref_set = old_set

    unknown = sorted(actual_set - ref_set)
    missing = sorted(ref_set - actual_set)
    raise BhavcopyFormatError(
        f"Unrecognized bhavcopy columns in {source_name} (closest schema: {closest_name}). "
        f"Unknown columns={unknown}, missing expected columns={missing}. "
        "Verify real file column headers against data_loading/configs/bhavcopy.yaml."
    )


def _read_csv_bytes(payload: bytes, source_name: str) -> tuple[list[str], pl.DataFrame]:
    raw_df = pl.read_csv(
        io.BytesIO(payload),
        infer_schema_length=0,
        null_values=["", "NA", "NULL", "null", "NaN"],
        truncate_ragged_lines=False,
    )
    cleaned_headers = [col.strip() for col in raw_df.columns]
    if cleaned_headers != list(raw_df.columns):
        raw_df = raw_df.rename(dict(zip(raw_df.columns, cleaned_headers, strict=True)))
    # Legacy NSE CSV lines end with a trailing comma producing an all-null final "" column.
    if (
        len(cleaned_headers) > 1
        and cleaned_headers[-1] == ""
        and int(raw_df.get_column("").null_count()) == raw_df.height
    ):
        raw_df = raw_df.drop("")
        cleaned_headers = cleaned_headers[:-1]
    if raw_df.width == 0:
        raise BhavcopyFormatError(f"Empty CSV payload in {source_name}.")
    return cleaned_headers, raw_df


def read_raw_bhavcopy_table(path: Path) -> tuple[list[str], pl.DataFrame]:
    """Read a daily NSE F&O CSV or single-CSV ZIP file cleanly into string columns."""
    if not path.exists():
        raise FileNotFoundError(f"Bhavcopy file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _read_csv_bytes(path.read_bytes(), str(path))

    if suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_members = [
                name
                for name in zf.namelist()
                if not name.endswith("/") and Path(name).suffix.lower() == ".csv"
            ]
            if len(csv_members) != 1:
                raise BhavcopyFormatError(
                    f"Expected exactly 1 CSV entry inside {path}, found {csv_members}."
                )
            with zf.open(csv_members[0], "r") as member_fh:
                return _read_csv_bytes(member_fh.read(), f"{path}::{csv_members[0]}")

    raise BhavcopyFormatError(
        f"Unsupported bhavcopy file extension {path.suffix!r} for {path}; expected .csv or .zip."
    )


def _parse_date_expr(col_name: str, formats: Sequence[str]) -> pl.Expr:
    cleaned = pl.col(col_name).cast(pl.String).str.strip_chars()
    candidates = [
        cleaned.str.to_date(format=fmt, strict=False) for fmt in formats
    ]
    return pl.coalesce(candidates)


def _to_float_expr(col_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .cast(pl.String)
        .str.strip_chars()
        .replace("", None)
        .cast(pl.Float64, strict=True)
    )


def _to_int_expr(col_name: str) -> pl.Expr:
    return _to_float_expr(col_name).round(0).cast(pl.Int64, strict=True)


def _format_contract_symbol_expr() -> pl.Expr:
    exp_tag = pl.col("expiry_date").dt.strftime("%Y%m%d")
    strike_rounded = pl.col("strike_price").round(0)
    strike_is_int = (pl.col("strike_price") - strike_rounded).abs() < 1e-6
    strike_tag = (
        pl.when(strike_is_int)
        .then(strike_rounded.cast(pl.Int64).cast(pl.String))
        .otherwise(pl.col("strike_price").cast(pl.String))
    )
    return (
        pl.when(pl.col("instrument_type") == InstrumentType.FUTIDX.value)
        .then(pl.concat_str([pl.col("symbol"), pl.lit("_"), exp_tag, pl.lit("_FUT")]))
        .otherwise(
            pl.concat_str(
                [
                    pl.col("symbol"),
                    pl.lit("_"),
                    exp_tag,
                    pl.lit("_"),
                    strike_tag,
                    pl.lit("_"),
                    pl.col("option_type"),
                ]
            )
        )
    )


def parse_bhavcopy_frame(
    raw_df: pl.DataFrame,
    format_kind: BhavcopyFormatKind,
    config: BhavcopyConfig,
    *,
    source_name: str = "<memory>",
) -> pl.DataFrame:
    """Parse raw OLD or UDiFF Polars DataFrame into canonical intermediate schema without fixes."""
    if raw_df.height == 0:
        return pl.DataFrame(schema=PARSED_BHAVCOPY_SCHEMA)

    cleaned_headers = [col.strip() for col in raw_df.columns]
    if cleaned_headers != list(raw_df.columns):
        raw_df = raw_df.rename(dict(zip(raw_df.columns, cleaned_headers, strict=True)))
    detected = detect_bhavcopy_format(raw_df.columns, config, source_name=source_name)
    if detected != format_kind:
        raise BhavcopyFormatError(
            f"Format mismatch for {source_name}: requested {format_kind.value}, "
            f"detected {detected.value}."
        )

    allowed_symbols = {s.strip().upper() for s in config.symbols}
    fmt_cfg = (
        config.old_format if format_kind == BhavcopyFormatKind.OLD else config.new_format
    )
    inst_map = {k.strip().upper(): v.strip().upper() for k, v in fmt_cfg.instrument_map.items()}

    if format_kind == BhavcopyFormatKind.OLD:
        base = raw_df.select(
            _parse_date_expr("TIMESTAMP", fmt_cfg.date_formats).alias("trade_date"),
            pl.col("SYMBOL").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("INSTRUMENT")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .replace_strict(inst_map, default=None)
            .alias("instrument_type"),
            _parse_date_expr("EXPIRY_DT", fmt_cfg.date_formats).alias("expiry_date"),
            _to_float_expr("STRIKE_PR").alias("_raw_strike"),
            pl.col("OPTION_TYP")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("_raw_opt_type"),
            _to_float_expr("OPEN").alias("open"),
            _to_float_expr("HIGH").alias("high"),
            _to_float_expr("LOW").alias("low"),
            _to_float_expr("CLOSE").alias("close"),
            _to_float_expr("SETTLE_PR").alias("settle_price"),
            _to_int_expr("CONTRACTS").alias("raw_volume"),
            _to_int_expr("OPEN_INT").alias("raw_oi"),
            _to_int_expr("CHG_IN_OI").alias("raw_oi_chg"),
            (_to_float_expr("VAL_INLAKH") * fmt_cfg.turnover_multiplier_to_inr).alias(
                "turnover_inr"
            ),
            pl.lit(None, dtype=pl.Int32).alias("raw_lot_size"),
            pl.lit(None, dtype=pl.Float64).alias("raw_underlying_spot"),
        )
    else:
        base = raw_df.select(
            _parse_date_expr("TradDt", fmt_cfg.date_formats).alias("trade_date"),
            pl.col("TckrSymb")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("symbol"),
            pl.col("FinInstrmTp")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .replace_strict(inst_map, default=None)
            .alias("instrument_type"),
            _parse_date_expr("XpryDt", fmt_cfg.date_formats).alias("expiry_date"),
            _to_float_expr("StrkPric").alias("_raw_strike"),
            pl.col("OptnTp")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("_raw_opt_type"),
            _to_float_expr("OpnPric").alias("open"),
            _to_float_expr("HghPric").alias("high"),
            _to_float_expr("LwPric").alias("low"),
            _to_float_expr("ClsPric").alias("close"),
            _to_float_expr("SttlmPric").alias("settle_price"),
            _to_int_expr("TtlTradgVol").alias("raw_volume"),
            _to_int_expr("OpnIntrst").alias("raw_oi"),
            _to_int_expr("ChngInOpnIntrst").alias("raw_oi_chg"),
            (_to_float_expr("TtlTrfVal") * fmt_cfg.turnover_multiplier_to_inr).alias(
                "turnover_inr"
            ),
            _to_int_expr("NewBrdLotQty").cast(pl.Int32).alias("raw_lot_size"),
            _to_float_expr("UndrlygPric").alias("raw_underlying_spot"),
        )

    if int(base.get_column("trade_date").null_count()) > 0:
        raise BhavcopyFormatError(
            f"Unparseable trade_date row(s) detected in {source_name}; "
            f"expected date formats {fmt_cfg.date_formats}."
        )
    if int(base.get_column("expiry_date").null_count()) > 0:
        raise BhavcopyFormatError(
            f"Unparseable expiry_date row(s) detected in {source_name}; "
            f"expected date formats {fmt_cfg.date_formats}."
        )

    filtered = base.filter(
        pl.col("symbol").is_in(list(allowed_symbols))
        & pl.col("instrument_type").is_not_null()
    )
    if filtered.height == 0:
        return pl.DataFrame(schema=PARSED_BHAVCOPY_SCHEMA)

    t_dates = filtered.get_column("trade_date").unique().sort().to_list()
    min_td, max_td = t_dates[0], t_dates[-1]
    if format_kind == BhavcopyFormatKind.OLD and max_td >= config.udiff_cutover_date:
        logger.warning(
            "File %s uses OLD bhavcopy format on/after configured udiff_cutover_date (%s).",
            source_name,
            config.udiff_cutover_date.isoformat(),
        )
    elif format_kind == BhavcopyFormatKind.UDIFF and min_td < config.udiff_cutover_date:
        logger.warning(
            "File %s uses UDiFF bhavcopy format before configured udiff_cutover_date (%s).",
            source_name,
            config.udiff_cutover_date.isoformat(),
        )

    normalized = (
        filtered.with_columns(
            pl.when(pl.col("instrument_type") == InstrumentType.OPTIDX.value)
            .then(pl.col("_raw_strike"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("strike_price"),
            pl.when(pl.col("instrument_type") == InstrumentType.OPTIDX.value)
            .then(
                pl.when(pl.col("_raw_opt_type").is_in([OptionType.CE.value, OptionType.PE.value]))
                .then(pl.col("_raw_opt_type"))
                .otherwise(pl.lit(None, dtype=pl.String))
            )
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("option_type"),
        )
        .with_columns(
            _format_contract_symbol_expr().alias("contract_symbol"),
            pl.lit(format_kind.value, dtype=pl.String).alias("source_format"),
        )
        .select(list(PARSED_BHAVCOPY_SCHEMA.keys()))
        .cast(PARSED_BHAVCOPY_SCHEMA)
    )

    bad_opt = normalized.filter(
        (pl.col("instrument_type") == InstrumentType.OPTIDX.value)
        & (
            pl.col("strike_price").is_null()
            | (pl.col("strike_price") <= 0.0)
            | pl.col("option_type").is_null()
        )
    )
    if bad_opt.height > 0:
        raise BhavcopyFormatError(
            f"Found {bad_opt.height} OPTIDX row(s) missing valid strike_price or option_type "
            f"in {source_name}."
        )

    return normalized


def parse_bhavcopy_file(
    path: Path,
    config: BhavcopyConfig,
) -> tuple[BhavcopyFormatKind, pl.DataFrame]:
    """Read a daily .csv or .zip bhavcopy archive, auto-detect format, and parse cleanly."""
    headers, raw_df = read_raw_bhavcopy_table(path)
    fmt = detect_bhavcopy_format(headers, config, source_name=str(path))
    parsed = parse_bhavcopy_frame(raw_df, fmt, config, source_name=str(path))
    return fmt, parsed
