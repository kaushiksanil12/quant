"""Intraday 1-minute candle backfill for NIFTY spot and nearest-expiry options."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import polars as pl

from backend.broker.kotak.client import KotakDataClientError, KotakDataOnlyClient
from backend.broker.kotak.scrip_master import SelectedOptionUniverse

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
    option_symbols_skipped_cached: int = 0
    rate_limited_symbols: tuple[str, ...] = ()
    stopped_early_on_rate_limit: bool = False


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


def _is_rate_limit_error(exc: Exception) -> bool:
    err_txt = str(exc).lower()
    return "429" in err_txt or "rate limit" in err_txt or "too many requests" in err_txt


def _cached_bar_counts_for_date(
    existing_candles_df: pl.DataFrame | None,
    trade_date: date,
) -> dict[tuple[str, str], int]:
    if existing_candles_df is None or existing_candles_df.is_empty():
        return {}
    needed = {"trade_date", "exchange_segment", "instrument_token"}
    if not needed.issubset(existing_candles_df.columns):
        return {}
    day_df = existing_candles_df.filter(pl.col("trade_date") == trade_date)
    if day_df.is_empty():
        return {}
    grouped = day_df.group_by(["exchange_segment", "instrument_token"]).len()
    return {
        (str(row["exchange_segment"]), str(row["instrument_token"])): int(row["len"])
        for row in grouped.iter_rows(named=True)
    }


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
    existing_candles_df: pl.DataFrame | None = None,
    skip_cached_symbols: bool = False,
    min_cached_bars_complete: int = 375,
    max_retries: int = 4,
    retry_backoff_sec: float = 2.0,
    max_delay_sec: float = 5.0,
    flush_every_n_symbols: int = 5,
    max_consecutive_rate_limits: int = 5,
    on_chunk_fn: Callable[[pl.DataFrame], object] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> CandleBackfillResult:
    """Best-effort, resumable backfill of today's ``1min`` candles for spot and options.

    Skips symbols already holding at least ``min_cached_bars_complete`` bars when
    ``skip_cached_symbols=True``, flushes new bars incrementally via ``on_chunk_fn``,
    and adapts pacing with exponential backoff and a consecutive-429 circuit breaker.
    """
    sleeper = time.sleep if sleep_fn is None else sleep_fn
    fetch_time = (
        datetime.now(IST_ZONE).replace(tzinfo=None)
        if now_ist is None
        else (now_ist.astimezone(IST_ZONE).replace(tzinfo=None) if now_ist.tzinfo else now_ist)
    )
    date_str = trade_date.isoformat()
    cached_counts = (
        _cached_bar_counts_for_date(existing_candles_df, trade_date)
        if skip_cached_symbols
        else {}
    )
    frames: list[pl.DataFrame] = []
    pending_frames: list[pl.DataFrame] = []
    flush_threshold = max(1, flush_every_n_symbols)

    def _flush_pending(force: bool = False) -> None:
        if on_chunk_fn is None or not pending_frames:
            return
        if not force and len(pending_frames) < flush_threshold:
            return
        chunk_df = pl.concat(pending_frames, how="vertical")
        pending_frames.clear()
        on_chunk_fn(chunk_df)

    spot_key = (spot_exchange_segment, spot_instrument_token)
    cached_spot_bars = cached_counts.get(spot_key, 0)
    spot_bars = 0

    if skip_cached_symbols and cached_spot_bars >= min_cached_bars_complete:
        spot_bars = cached_spot_bars
        logger.debug(
            "Skipping spot 1min candle backfill for %s|%s (%d cached bars).",
            spot_exchange_segment,
            spot_instrument_token,
            cached_spot_bars,
        )
    else:
        spot_neosymbol = f"{spot_exchange_segment}|{spot_instrument_token}"
        for attempt in range(max_retries + 1):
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
                    pending_frames.append(spot_df)
                    _flush_pending()
                break
            except (KotakDataClientError, ValueError) as exc:
                if _is_rate_limit_error(exc) and attempt < max_retries:
                    wait_sec = min(
                        max(retry_backoff_sec, max_delay_sec * 4.0),
                        retry_backoff_sec * float(2**attempt),
                    )
                    logger.warning(
                        "Rate limited on spot 1min candles (%s); retrying in %.1fs (%d/%d).",
                        spot_neosymbol,
                        wait_sec,
                        attempt + 1,
                        max_retries,
                    )
                    if wait_sec > 0.0:
                        sleeper(wait_sec)
                    continue
                logger.warning(
                    "Spot 1min candle backfill unavailable for %s: %s",
                    spot_neosymbol,
                    exc,
                )
                break

    attempted = 0
    succeeded = 0
    skipped_cached = 0
    unsupported: list[str] = []
    rate_limited: list[str] = []
    stopped_early = False
    consecutive_rate_limits = 0
    active_delay = max(0.0, request_delay_sec)
    contracts = universe.contracts if universe is not None else ()

    for idx, contract in enumerate(contracts):
        opt_key = (contract.exchange_segment, contract.instrument_token)
        if skip_cached_symbols and cached_counts.get(opt_key, 0) >= min_cached_bars_complete:
            skipped_cached += 1
            continue

        if stopped_early:
            rate_limited.append(contract.trading_symbol)
            continue

        attempted += 1
        if active_delay > 0.0:
            sleeper(active_delay)

        neosymbol = f"{contract.exchange_segment}|{contract.instrument_token}"
        opt_payload: dict[str, Any] | None = None
        last_exc: Exception | None = None
        hit_rate_limit = False

        for attempt in range(max_retries + 1):
            try:
                opt_payload = client.get_historical_data(
                    neosymbol=neosymbol,
                    interval=interval,
                    from_date=date_str,
                    to_date=date_str,
                )
                last_exc = None
                hit_rate_limit = False
                consecutive_rate_limits = 0
                break
            except KotakDataClientError as exc:
                last_exc = exc
                if _is_rate_limit_error(exc):
                    hit_rate_limit = True
                    if max_delay_sec > 0.0:
                        active_delay = min(
                            max_delay_sec,
                            max(active_delay * 1.5, request_delay_sec + 0.25),
                        )
                    if attempt < max_retries:
                        wait_sec = min(
                            max(retry_backoff_sec, max_delay_sec * 4.0),
                            retry_backoff_sec * float(2**attempt),
                        )
                        if wait_sec > 0.0:
                            sleeper(wait_sec)
                        continue
                break

        if opt_payload is None:
            if hit_rate_limit:
                rate_limited.append(contract.trading_symbol)
                consecutive_rate_limits += 1
                if consecutive_rate_limits >= max_consecutive_rate_limits:
                    stopped_early = True
                    logger.warning(
                        "Stopping option 1min candle backfill after %d consecutive 429 "
                        "rate limits (%d remaining symbols deferred; re-run to resume).",
                        consecutive_rate_limits,
                        len(contracts) - idx - 1,
                    )
            else:
                unsupported.append(contract.trading_symbol)
                consecutive_rate_limits = 0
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
                pending_frames.append(opt_df)
                succeeded += 1
                _flush_pending()
        except ValueError as exc:
            unsupported.append(contract.trading_symbol)
            logger.debug(
                "Option 1min candle parse failed for %s: %s",
                contract.trading_symbol,
                exc,
            )

    _flush_pending(force=True)
    combined = pl.concat(frames, how="vertical") if frames else empty_candle_frame()
    logger.info(
        "1min candle backfill on %s: spot=%d bars, options=%d/%d succeeded, "
        "skipped_cached=%d, rate_limited=%d, unsupported_or_empty=%d%s.",
        trade_date,
        spot_bars,
        succeeded,
        attempted,
        skipped_cached,
        len(rate_limited),
        len(unsupported),
        " (paused early on 429)" if stopped_early else "",
    )

    return CandleBackfillResult(
        trade_date=trade_date,
        interval=interval,
        candles_df=combined,
        spot_bars_count=spot_bars,
        option_symbols_attempted=attempted,
        option_symbols_succeeded=succeeded,
        option_symbols_unsupported_or_empty=tuple(unsupported),
        option_symbols_skipped_cached=skipped_cached,
        rate_limited_symbols=tuple(rate_limited),
        stopped_early_on_rate_limit=stopped_early,
    )
