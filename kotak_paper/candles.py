"""Intraday 1-minute candle backfill for NIFTY spot and nearest-expiry options."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import polars as pl

from kotak_paper.client import KotakDataClientError, KotakDataOnlyClient
from kotak_paper.scrip_master import SelectedOptionUniverse

logger = logging.getLogger(__name__)
IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")

CANDLE_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "timestamp_ist": pl.Datetime("us"),
    "trade_date": pl.Date(),
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "interval": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
    "open_interest": pl.Int64(),
    "fetched_at_ist": pl.Datetime("us"),
}


@dataclass(frozen=True)
class CandleBackfillResult:
    """Summary of today's pre-startup 1-minute candle gap backfill."""

    trade_date: date
    interval: str
    candles_df: pl.DataFrame
    spot_bars_count: int
    option_symbols_attempted: int
    option_symbols_succeeded: int
    option_symbols_unsupported_or_empty: tuple[str, ...]


def empty_candle_frame() -> pl.DataFrame:
    """Return an empty typed candle DataFrame."""
    return pl.DataFrame(schema=CANDLE_POLARS_SCHEMA)


def _to_naive_ist(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, (int, float)):
        epoch = float(raw_ts)
        if epoch > 1e12:
            epoch /= 1000.0
        return (
            datetime.fromtimestamp(epoch, tz=UTC).astimezone(IST_ZONE).replace(tzinfo=None)
        )

    text = str(raw_ts).strip()
    if text.isdigit():
        return _to_naive_ist(int(text))

    iso_candidate = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is not None:
            return dt.astimezone(IST_ZONE).replace(tzinfo=None)
        return dt.replace(tzinfo=None)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized historical candle timestamp: {raw_ts!r}")


def _extract_candle_rows(payload: dict[str, Any]) -> list[Any]:
    data = payload.get("data", payload)
    if isinstance(data, dict):
        if isinstance(data.get("candles"), list):
            return list(data["candles"])
        if isinstance(data.get("result"), list):
            return list(data["result"])
    if isinstance(data, list):
        return list(data)
    return []


def parse_historical_candles_payload(
    payload: dict[str, Any],
    *,
    exchange_segment: str,
    instrument_token: str,
    trading_symbol: str,
    interval: str,
    fetched_at_ist: datetime,
) -> pl.DataFrame:
    """Convert raw ``NeoAPI.historical_data`` JSON payload into normalized Polars rows."""
    raw_rows = _extract_candle_rows(payload)
    if not raw_rows:
        return empty_candle_frame()

    naive_fetch = (
        fetched_at_ist.astimezone(IST_ZONE).replace(tzinfo=None)
        if fetched_at_ist.tzinfo is not None
        else fetched_at_ist
    )

    records: list[dict[str, Any]] = []
    for item in raw_rows:
        if isinstance(item, (list, tuple)) and len(item) >= 5:
            ts_naive = _to_naive_ist(item[0])
            o_val = float(item[1])
            h_val = float(item[2])
            l_val = float(item[3])
            c_val = float(item[4])
            vol = int(float(item[5])) if len(item) > 5 and item[5] is not None else 0
            oi = int(float(item[6])) if len(item) > 6 and item[6] is not None else 0
        elif isinstance(item, dict):
            ts_raw = item.get("timestamp") or item.get("time") or item.get("ts")
            if ts_raw is None:
                continue
            ts_naive = _to_naive_ist(ts_raw)
            o_val = float(item["open"])
            h_val = float(item["high"])
            l_val = float(item["low"])
            c_val = float(item["close"])
            vol = int(float(item.get("volume", 0) or 0))
            oi = int(float(item.get("oi", item.get("open_interest", 0)) or 0))
        else:
            continue

        records.append(
            {
                "timestamp_ist": ts_naive,
                "trade_date": ts_naive.date(),
                "exchange_segment": exchange_segment,
                "instrument_token": instrument_token,
                "trading_symbol": trading_symbol,
                "interval": interval,
                "open": o_val,
                "high": h_val,
                "low": l_val,
                "close": c_val,
                "volume": max(0, vol),
                "open_interest": max(0, oi),
                "fetched_at_ist": naive_fetch,
            }
        )

    if not records:
        return empty_candle_frame()
    return (
        pl.DataFrame(records, schema=CANDLE_POLARS_SCHEMA)
        .unique(subset=["exchange_segment", "instrument_token", "timestamp_ist"], keep="last")
        .sort(["exchange_segment", "instrument_token", "timestamp_ist"])
    )


def backfill_today_candles(
    client: KotakDataOnlyClient,
    *,
    trade_date: date,
    spot_exchange_segment: str,
    spot_instrument_token: str,
    universe: SelectedOptionUniverse | None = None,
    interval: str = "1min",
    now_ist: datetime | None = None,
    request_delay_sec: float = 0.0,
) -> CandleBackfillResult:
    """Best-effort backfill of today's ``1min`` candles for NIFTY spot and selected options.

    Kotak's backend may reject or return empty intraday candles for ``nse_fo`` option contracts;
    those cases are recorded cleanly and logged without aborting live startup.
    """
    fetch_time = (
        datetime.now(IST_ZONE).replace(tzinfo=None)
        if now_ist is None
        else (now_ist.astimezone(IST_ZONE).replace(tzinfo=None) if now_ist.tzinfo else now_ist)
    )
    date_str = trade_date.isoformat()
    frames: list[pl.DataFrame] = []
    spot_bars = 0

    spot_neosymbol = f"{spot_exchange_segment}|{spot_instrument_token}"
    try:
        spot_payload = client.get_historical_data(
            neosymbol=spot_neosymbol,
            interval=interval,
            from_date=date_str,
            to_date=date_str,
        )
        spot_df = parse_historical_candles_payload(
            spot_payload,
            exchange_segment=spot_exchange_segment,
            instrument_token=spot_instrument_token,
            trading_symbol=spot_instrument_token,
            interval=interval,
            fetched_at_ist=fetch_time,
        ).filter(pl.col("trade_date") == trade_date)
        spot_bars = spot_df.height
        if not spot_df.is_empty():
            frames.append(spot_df)
    except (KotakDataClientError, ValueError) as exc:
        logger.warning("Spot 1min candle backfill unavailable for %s: %s", spot_neosymbol, exc)

    attempted = 0
    succeeded = 0
    unsupported: list[str] = []
    active_delay = max(0.0, request_delay_sec)
    if universe is not None:
        for contract in universe.contracts:
            attempted += 1
            if active_delay > 0.0:
                time.sleep(active_delay)
            neosymbol = f"{contract.exchange_segment}|{contract.instrument_token}"
            opt_payload: dict[str, Any] | None = None
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    opt_payload = client.get_historical_data(
                        neosymbol=neosymbol,
                        interval=interval,
                        from_date=date_str,
                        to_date=date_str,
                    )
                    last_exc = None
                    break
                except KotakDataClientError as exc:
                    last_exc = exc
                    err_txt = str(exc).lower()
                    if ("429" in err_txt or "rate limit" in err_txt) and attempt < 2:
                        active_delay = max(active_delay, 0.35)
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break

            if opt_payload is None:
                unsupported.append(contract.trading_symbol)
                logger.debug(
                    "Option 1min candle backfill failed for %s: %s",
                    contract.trading_symbol,
                    last_exc,
                )
                continue

            try:
                opt_df = parse_historical_candles_payload(
                    opt_payload,
                    exchange_segment=contract.exchange_segment,
                    instrument_token=contract.instrument_token,
                    trading_symbol=contract.trading_symbol,
                    interval=interval,
                    fetched_at_ist=fetch_time,
                ).filter(pl.col("trade_date") == trade_date)
                if opt_df.is_empty():
                    unsupported.append(contract.trading_symbol)
                else:
                    frames.append(opt_df)
                    succeeded += 1
            except ValueError as exc:
                unsupported.append(contract.trading_symbol)
                logger.debug(
                    "Option 1min candle parse failed for %s: %s",
                    contract.trading_symbol,
                    exc,
                )

    combined = (
        pl.concat(frames, how="vertical")
        if frames
        else empty_candle_frame()
    )
    if unsupported:
        logger.info(
            "1min candle backfill on %s: spot=%d bars, options=%d/%d succeeded "
            "(%d unsupported/empty).",
            trade_date,
            spot_bars,
            succeeded,
            attempted,
            len(unsupported),
        )
    else:
        logger.info(
            "1min candle backfill on %s: spot=%d bars, options=%d/%d succeeded.",
            trade_date,
            spot_bars,
            succeeded,
            attempted,
        )

    return CandleBackfillResult(
        trade_date=trade_date,
        interval=interval,
        candles_df=combined,
        spot_bars_count=spot_bars,
        option_symbols_attempted=attempted,
        option_symbols_succeeded=succeeded,
        option_symbols_unsupported_or_empty=tuple(unsupported),
    )
