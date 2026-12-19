"""Index Spot and India VIX CSV loaders and trade-date join validators."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import polars as pl

from configs.schemas import IndexSeriesCsvConfig, IndiaVixCsvConfig
from data.loaders import DataSchemaError

logger = logging.getLogger(__name__)


class MissingSpotDataError(ValueError):
    """Raised when one or more trading days in bhavcopy data lack underlying spot closes."""


def _parse_series_dates(col_name: str, date_formats: tuple[str, ...]) -> pl.Expr:
    cleaned = pl.col(col_name).cast(pl.String).str.strip_chars()
    return pl.coalesce([cleaned.str.to_date(format=fmt, strict=False) for fmt in date_formats])


class IndexSpotLoader:
    """Reads daily underlying index closes from a user-supplied CSV with configurable columns."""

    def __init__(self, config: IndexSeriesCsvConfig) -> None:
        self._config = config

    def load(self, csv_path: Path) -> pl.DataFrame:
        """Load, validate, and sort unique ``(trade_date, symbol, underlying_spot)`` rows."""
        if not csv_path.exists():
            raise FileNotFoundError(f"Index spot CSV not found: {csv_path}")

        raw = pl.read_csv(
            csv_path,
            infer_schema_length=0,
            null_values=["", "NA", "NULL", "null", "NaN", "-"],
        )
        headers = [c.strip() for c in raw.columns]
        if headers != list(raw.columns):
            raw = raw.rename(dict(zip(raw.columns, headers, strict=True)))

        required = [self._config.date_col, self._config.close_col]
        if self._config.symbol_col is not None:
            required.append(self._config.symbol_col)
        missing_cols = [c for c in required if c not in raw.columns]
        if missing_cols:
            raise DataSchemaError(
                f"Index spot CSV {csv_path} missing configured column(s) {missing_cols}; "
                f"found {raw.columns}."
            )

        sym_expr = (
            pl.col(self._config.symbol_col)
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            if self._config.symbol_col is not None
            else pl.lit(self._config.default_symbol.upper(), dtype=pl.String)
        )

        parsed = raw.select(
            _parse_series_dates(self._config.date_col, self._config.date_formats).alias(
                "trade_date"
            ),
            sym_expr.alias("symbol"),
            pl.col(self._config.close_col)
            .cast(pl.String)
            .str.strip_chars()
            .cast(pl.Float64, strict=True)
            .alias("underlying_spot"),
        )

        if parsed.height == 0:
            raise DataSchemaError(f"Index spot CSV {csv_path} contains 0 rows.")
        if int(parsed.get_column("trade_date").null_count()) > 0:
            raise DataSchemaError(
                f"Index spot CSV {csv_path} has unparseable dates in {self._config.date_col!r}."
            )
        if int(parsed.get_column("underlying_spot").null_count()) > 0:
            raise DataSchemaError(
                f"Index spot CSV {csv_path} has null closes in {self._config.close_col!r}."
            )
        invalid_spot = parsed.filter(
            ~pl.col("underlying_spot").is_finite() | (pl.col("underlying_spot") <= 0.0)
        )
        if invalid_spot.height > 0:
            raise DataSchemaError(
                f"Index spot CSV {csv_path} contains non-positive or non-finite spot prices."
            )

        dupes = parsed.group_by(["trade_date", "symbol"]).len().filter(pl.col("len") > 1)
        if dupes.height > 0:
            raise DataSchemaError(
                f"Index spot CSV {csv_path} contains duplicate (trade_date, symbol) rows: "
                f"{dupes.head(5).to_dicts()}."
            )

        return parsed.sort(["symbol", "trade_date"])


def join_spot_by_trade_date(
    parsed_df: pl.DataFrame,
    spot_df: pl.DataFrame | None,
    *,
    max_udiff_divergence_pct: float = 0.02,
) -> pl.DataFrame:
    """Attach positive ``underlying_spot`` to each bhavcopy row, failing loudly on gaps.

    When ``spot_df`` is provided (required for OLD bhavcopy files which omit spot), joins
    strictly on ``(trade_date, symbol)`` and raises ``MissingSpotDataError`` if any trading
    date lacks a spot close. When ``spot_df`` is None (e.g. pure UDiFF runs), validates
    that every row carries positive ``raw_underlying_spot``.
    """
    if parsed_df.height == 0:
        return parsed_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("underlying_spot"))

    if spot_df is None:
        out = parsed_df.with_columns(pl.col("raw_underlying_spot").alias("underlying_spot"))
        missing_rows = out.filter(
            pl.col("underlying_spot").is_null()
            | ~pl.col("underlying_spot").is_finite()
            | (pl.col("underlying_spot") <= 0.0)
        )
        if missing_rows.height > 0:
            bad_dates = [
                d.isoformat()
                for d in missing_rows.get_column("trade_date").unique().sort().to_list()
                if isinstance(d, date)
            ]
            raise MissingSpotDataError(
                "Missing underlying_spot (supply IndexSpotLoader CSV for OLD bhavcopy files "
                f"or check UDiFF UndrlygPric) on trading date(s): {bad_dates}."
            )
        return out

    spot_clean = spot_df.select(["trade_date", "symbol", "underlying_spot"])
    joined = parsed_df.join(spot_clean, on=["trade_date", "symbol"], how="left")

    missing = joined.filter(
        pl.col("underlying_spot").is_null()
        | ~pl.col("underlying_spot").is_finite()
        | (pl.col("underlying_spot") <= 0.0)
    )
    if missing.height > 0:
        bad_dates = [
            d.isoformat()
            for d in missing.get_column("trade_date").unique().sort().to_list()
            if isinstance(d, date)
        ]
        raise MissingSpotDataError(
            f"Index spot CSV missing close for {len(bad_dates)} bhavcopy trading date(s): "
            f"{bad_dates}."
        )

    udiff_mismatch = joined.filter(
        pl.col("raw_underlying_spot").is_not_null()
        & (pl.col("raw_underlying_spot") > 0.0)
        & (
            (pl.col("raw_underlying_spot") - pl.col("underlying_spot")).abs()
            / pl.col("underlying_spot")
            > max_udiff_divergence_pct
        )
    )
    if udiff_mismatch.height > 0:
        sample_dates = [
            d.isoformat()
            for d in udiff_mismatch.get_column("trade_date").unique().sort().to_list()[:5]
        ]
        logger.warning(
            "UDiFF UndrlygPric diverges by >%.1f%% from IndexSpotLoader on %d row(s) "
            "(dates=%s); retaining IndexSpotLoader close.",
            max_udiff_divergence_pct * 100.0,
            udiff_mismatch.height,
            sample_dates,
        )

    return joined


class IndiaVixLoader:
    """Reads daily India VIX closing levels from a user-supplied CSV."""

    def __init__(self, config: IndiaVixCsvConfig) -> None:
        self._config = config

    def load(self, csv_path: Path) -> pl.DataFrame:
        """Load, validate, and sort ``(trade_date, india_vix)`` rows."""
        if not csv_path.exists():
            raise FileNotFoundError(f"India VIX CSV not found: {csv_path}")

        raw = pl.read_csv(
            csv_path,
            infer_schema_length=0,
            null_values=["", "NA", "NULL", "null", "NaN", "-"],
        )
        headers = [c.strip() for c in raw.columns]
        if headers != list(raw.columns):
            raw = raw.rename(dict(zip(raw.columns, headers, strict=True)))

        for req in (self._config.date_col, self._config.close_col):
            if req not in raw.columns:
                raise DataSchemaError(
                    f"India VIX CSV {csv_path} missing column {req!r}; found {raw.columns}."
                )

        parsed = raw.select(
            _parse_series_dates(self._config.date_col, self._config.date_formats).alias(
                "trade_date"
            ),
            pl.col(self._config.close_col)
            .cast(pl.String)
            .str.strip_chars()
            .cast(pl.Float64, strict=True)
            .alias("india_vix"),
        )
        if int(parsed.get_column("trade_date").null_count()) > 0:
            raise DataSchemaError(f"India VIX CSV {csv_path} has unparseable dates.")
        if int(parsed.get_column("india_vix").null_count()) > 0:
            raise DataSchemaError(f"India VIX CSV {csv_path} has null India VIX values.")
        if int(parsed.filter(pl.col("india_vix") <= 0.0).height) > 0:
            raise DataSchemaError(f"India VIX CSV {csv_path} has non-positive India VIX values.")

        return parsed.unique(subset=["trade_date"], keep="last").sort("trade_date")
