"""Async Kotak Neo SFeed WebSocket market-data runner with reconnect & strike-band management."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import polars as pl
from neo_api_client.websocket.feed.models import SFeedIndex, SFeedScrip, WsToken

from backend.broker.kotak.client import KotakDataClientError, KotakDataOnlyClient
from backend.broker.kotak.config import KotakPaperConfig
from backend.broker.kotak.scrip_master import (
    ScripMasterRecord,
    SelectedOptionUniverse,
    select_nearest_expiry_band,
)
from backend.broker.kotak.storage import MarketTick, TickParquetStore, normalize_naive_ist

logger = logging.getLogger(__name__)
IST_ZONE = timezone(timedelta(hours=5, minutes=30), name="IST")

TickCallback = Callable[[MarketTick], Awaitable[None] | None]


def parse_sfeed_timestamp_ist(raw_ts: Any, *, fallback_ist: datetime) -> tuple[datetime, bool]:
    """Parse exchange timestamp from ``SFeed`` models into naive wall-clock IST."""
    fallback = normalize_naive_ist(fallback_ist)
    if raw_ts is None:
        return fallback, False
    if isinstance(raw_ts, datetime):
        return normalize_naive_ist(raw_ts), True
    if isinstance(raw_ts, (int, float)):
        epoch = float(raw_ts)
        if not math.isfinite(epoch) or epoch <= 0.0:
            return fallback, False
        if epoch > 1e12:
            epoch /= 1000.0
        dt = datetime.fromtimestamp(epoch, tz=UTC).astimezone(IST_ZONE)
        return dt.replace(tzinfo=None), True

    text = str(raw_ts).strip()
    if not text:
        return fallback, False
    if text.isdigit():
        return parse_sfeed_timestamp_ist(int(text), fallback_ist=fallback)

    for fmt in ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt), True
        except ValueError:
            continue

    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return normalize_naive_ist(dt), True
    except ValueError:
        pass

    for time_fmt in ("%H:%M:%S", "%H:%M"):
        try:
            parsed_t = datetime.strptime(text, time_fmt).time()
            return datetime.combine(fallback.date(), parsed_t), True
        except ValueError:
            continue

    return fallback, False


def _safe_nonneg_float(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    return num if math.isfinite(num) and num >= 0.0 else 0.0


def _safe_nonneg_int(val: Any) -> int:
    if val is None:
        return 0
    try:
        num = int(float(val))
    except (TypeError, ValueError):
        return 0
    return max(0, num)


def normalize_index_message(
    msg: SFeedIndex,
    *,
    received_at_ist: datetime,
    sequence_no: int,
    fallback_symbol: str = "Nifty 50",
) -> MarketTick:
    """Convert an ``SFeedIndex`` event into a normalized ``MarketTick``."""
    recv = normalize_naive_ist(received_at_ist)
    exch_time, has_exch = parse_sfeed_timestamp_ist(msg.last_trade_time, fallback_ist=recv)
    ltp = _safe_nonneg_float(msg.last_traded_price)
    if ltp <= 0.0:
        ltp = _safe_nonneg_float(msg.close_price)
    symbol = (msg.trading_symbol or msg.name or fallback_symbol).strip()
    token = (msg.instrument_token or fallback_symbol).strip()
    seg = (msg.exchange_segment or "nse_cm").strip().lower()
    return MarketTick(
        received_at_ist=recv,
        exchange_time_ist=exch_time,
        has_exchange_time=has_exch,
        trade_date=recv.date(),
        instrument_kind="SPOT",
        exchange_segment=seg,
        instrument_token=token,
        trading_symbol=symbol,
        expiry_date=None,
        strike_price=None,
        option_type=None,
        lot_size=None,
        ltp=ltp,
        bid=0.0,
        bid_qty=0,
        ask=0.0,
        ask_qty=0,
        volume=0,
        open_interest=0,
        spot_at_tick=ltp if ltp > 0.0 else None,
        sequence_no=sequence_no,
    )


def normalize_scrip_message(
    msg: SFeedScrip,
    contract: ScripMasterRecord | None,
    *,
    received_at_ist: datetime,
    latest_spot: float | None,
    sequence_no: int,
) -> MarketTick | None:
    """Convert an ``SFeedScrip`` L1 touch-line event into a normalized ``MarketTick``."""
    if contract is None or contract.option_type not in {"CE", "PE", "XX"}:
        return None
    recv = normalize_naive_ist(received_at_ist)
    raw_exch = msg.last_update_time if msg.last_update_time is not None else msg.last_trade_time
    exch_time, has_exch = parse_sfeed_timestamp_ist(raw_exch, fallback_ist=recv)

    best_bid = _safe_nonneg_float(msg.buy[0].price) if msg.buy else 0.0
    best_bid_qty = _safe_nonneg_int(msg.buy[0].quantity) if msg.buy else 0
    best_bid_orders = _safe_nonneg_int(msg.buy[0].orders) if msg.buy else 0
    best_ask = _safe_nonneg_float(msg.sell[0].price) if msg.sell else 0.0
    best_ask_qty = _safe_nonneg_int(msg.sell[0].quantity) if msg.sell else 0
    best_ask_orders = _safe_nonneg_int(msg.sell[0].orders) if msg.sell else 0
    depth_level = _safe_nonneg_int(getattr(msg, "level", 4)) or 4
    depth_bids_json = (
        json.dumps(
            [
                [
                    _safe_nonneg_float(lvl.price),
                    _safe_nonneg_int(lvl.quantity),
                    _safe_nonneg_int(lvl.orders),
                ]
                for lvl in msg.buy
            ],
            separators=(",", ":"),
        )
        if msg.buy
        else None
    )
    depth_asks_json = (
        json.dumps(
            [
                [
                    _safe_nonneg_float(lvl.price),
                    _safe_nonneg_int(lvl.quantity),
                    _safe_nonneg_int(lvl.orders),
                ]
                for lvl in msg.sell
            ],
            separators=(",", ":"),
        )
        if msg.sell
        else None
    )

    is_future = contract.option_type == "XX"
    return MarketTick(
        received_at_ist=recv,
        exchange_time_ist=exch_time,
        has_exchange_time=has_exch,
        trade_date=recv.date(),
        instrument_kind="FUTURE" if is_future else "OPTION",
        exchange_segment=contract.exchange_segment,
        instrument_token=contract.instrument_token,
        trading_symbol=contract.trading_symbol,
        expiry_date=contract.expiry_date,
        strike_price=None if is_future else contract.strike_price,
        option_type=None if contract.option_type == "XX" else contract.option_type,
        lot_size=contract.lot_size,
        ltp=_safe_nonneg_float(msg.last_traded_price),
        bid=best_bid,
        bid_qty=best_bid_qty,
        ask=best_ask,
        ask_qty=best_ask_qty,
        bid_orders=best_bid_orders,
        ask_orders=best_ask_orders,
        depth_level=depth_level,
        depth_bids_json=depth_bids_json,
        depth_asks_json=depth_asks_json,
        volume=_safe_nonneg_int(msg.volume_traded_today),
        open_interest=_safe_nonneg_int(msg.open_interest),
        spot_at_tick=latest_spot,
        sequence_no=sequence_no,
    )


def extract_spot_from_quotes_payload(payload: dict[str, Any]) -> float | None:
    """Best-effort extract spot LTP from ``NeoAPI.quotes(...)`` REST payload."""
    candidates: list[Any] = []
    if isinstance(payload.get("data"), list):
        candidates = payload["data"]
    elif isinstance(payload.get("data"), dict):
        candidates = [payload["data"]]
    elif isinstance(payload.get("message"), list):
        candidates = payload["message"]

    for item in candidates:
        if not isinstance(item, dict):
            continue
        for key in ("ltp", "last_traded_price", "lp", "c", "close"):
            raw = item.get(key)
            val = _safe_nonneg_float(raw)
            if val > 0.0:
                return val
    return None


class KotakMarketFeedRunner:
    """Supervises async SFeed WebSocket session, strike-band updates, and Parquet capture."""

    def __init__(
        self,
        *,
        client: KotakDataOnlyClient,
        config: KotakPaperConfig,
        scrip_df: pl.DataFrame,
        tick_store: TickParquetStore,
        trade_date: date | None = None,
        initial_spot: float | None = None,
        futures_contract: ScripMasterRecord | None = None,
        on_tick: TickCallback | None = None,
        clock_fn: Callable[[], datetime] | None = None,
        batch_flush_size: int | None = None,
        compact_on_close: bool = True,
        max_outer_reconnects: int | None = None,
        reconnect_delay_override: float | None = None,
    ) -> None:
        self._client = client
        self._config = config
        self._scrip_df = scrip_df
        self._tick_store = tick_store
        self._clock_fn = clock_fn or (lambda: datetime.now(IST_ZONE).replace(tzinfo=None))
        self._trade_date = trade_date or normalize_naive_ist(self._clock_fn()).date()
        valid_initial = initial_spot if (initial_spot and initial_spot > 0.0) else None
        self._latest_spot: float | None = valid_initial
        self._on_tick = on_tick
        resolved_flush = config.batch_flush_size if batch_flush_size is None else batch_flush_size
        self._batch_flush_size = max(1, resolved_flush)
        self._compact_on_close = compact_on_close
        self._written_dates: set[date] = set()
        self._max_outer_reconnects = (
            config.ws_max_reconnect_attempts
            if max_outer_reconnects is None
            else max_outer_reconnects
        )
        self._reconnect_delay_sec = (
            float(config.ws_reconnect_delay_sec)
            if reconnect_delay_override is None
            else max(0.0, float(reconnect_delay_override))
        )
        self._active_universe: SelectedOptionUniverse | None = None
        self._futures_contract = futures_contract
        self._subscribed_option_tokens: dict[str, ScripMasterRecord] = {}
        self._sequence_no = 0
        self._buffer: list[MarketTick] = []
        self.reconnect_events: int = 0
        self.total_ticks_captured: int = 0

    @property
    def current_universe(self) -> SelectedOptionUniverse | None:
        """Return currently subscribed option strike band, if initialized."""
        return self._active_universe

    @property
    def latest_spot(self) -> float | None:
        """Return latest valid NIFTY spot price seen on REST or WS."""
        return self._latest_spot

    def seed_spot_from_rest(self) -> float | None:
        """Attempt best-effort NIFTY spot lookup via REST ``quotes`` before opening WebSocket."""
        if self._latest_spot is not None and self._latest_spot > 0.0:
            return self._latest_spot
        try:
            payload = self._client.get_quotes(
                [
                    {
                        "exchange_segment": self._config.spot_exchange_segment,
                        "instrument_token": self._config.spot_instrument_token,
                    }
                ],
                quote_type="all",
            )
            spot = extract_spot_from_quotes_payload(payload)
            if spot is not None and spot > 0.0:
                self._latest_spot = spot
                logger.info("Seeded initial NIFTY spot %.2f from REST quotes.", spot)
            return spot
        except (KotakDataClientError, ValueError, RuntimeError) as exc:
            logger.warning("Could not seed NIFTY spot from REST quotes: %s", exc)
            return None

    async def _flush_buffer(self) -> None:
        if not self._buffer:
            return
        to_write = list(self._buffer)
        self._buffer.clear()
        self._written_dates.update(t.trade_date for t in to_write)
        await asyncio.to_thread(self._tick_store.append_ticks, to_write)

    async def _compact_written_dates(self) -> None:
        if not self._compact_on_close or not self._written_dates:
            return
        for dt in sorted(self._written_dates):
            await asyncio.to_thread(self._tick_store.compact_day, dt)

    async def _emit_tick(self, tick: MarketTick) -> None:
        self._buffer.append(tick)
        self.total_ticks_captured += 1
        if len(self._buffer) >= self._batch_flush_size:
            await self._flush_buffer()
        if self._on_tick is not None:
            maybe_coro = self._on_tick(tick)
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

    def _compute_universe(self, spot: float) -> SelectedOptionUniverse:
        reserved = 1 + (1 if self._futures_contract is not None else 0)
        return select_nearest_expiry_band(
            self._scrip_df,
            as_of_date=self._trade_date,
            spot_price=spot,
            strike_band_points=self._config.strike_band_points,
            max_subscriptions=max(2, self._config.max_subscriptions - (reserved - 1)),
            include_spot_subscription=True,
            expiry_count=self._config.expiry_count,
        )

    async def _subscribe_contracts(self, ws: Any, tokens: list[WsToken]) -> None:
        if self._config.quote_level == "depth":
            await ws.subscribe_depth(tokens)
        else:
            await ws.subscribe_scrips(tokens)

    async def _unsubscribe_contracts(self, ws: Any, tokens: list[WsToken]) -> None:
        if self._config.quote_level == "depth":
            await ws.unsubscribe_depth(tokens)
        else:
            await ws.unsubscribe_scrips(tokens)

    async def _sync_option_subscriptions(
        self,
        ws: Any,
        spot: float,
        *,
        force: bool = False,
    ) -> None:
        if (
            not force
            and self._active_universe is not None
            and abs(spot - self._active_universe.spot_reference)
            < self._config.rebalance_spot_move_points
        ):
            return

        target_universe = self._compute_universe(spot)
        new_tokens = target_universe.token_to_contract
        old_tokens = self._subscribed_option_tokens

        reserved = 1 + (1 if self._futures_contract is not None else 0)
        total_count = reserved + len(new_tokens)
        if total_count > self._config.max_subscriptions:
            raise ValueError(
                f"Subscription count {total_count} exceeds configured max_subscriptions "
                f"({self._config.max_subscriptions})."
            )

        to_remove = [old_tokens[tok] for tok in old_tokens if tok not in new_tokens]
        to_add = [new_tokens[tok] for tok in new_tokens if tok not in old_tokens]

        if to_remove:
            await self._unsubscribe_contracts(
                ws, [WsToken(c.exchange_segment, c.instrument_token) for c in to_remove]
            )
        if to_add:
            await self._subscribe_contracts(
                ws, [WsToken(c.exchange_segment, c.instrument_token) for c in to_add]
            )

        self._active_universe = target_universe
        self._subscribed_option_tokens = dict(new_tokens)
        exp_label = ",".join(d.isoformat() for d in target_universe.expiries) or str(
            target_universe.nearest_expiry
        )
        logger.info(
            "Subscribed %d NIFTY options (level=%s, expiries=%s) around spot %.2f "
            "(+%d / -%d, total WS=%d).",
            len(new_tokens),
            self._config.quote_level,
            exp_label,
            spot,
            len(to_add),
            len(to_remove),
            total_count,
        )

    async def run(self, stop_event: asyncio.Event | None = None) -> int:
        """Stream spot and nearest-expiry options with reconnect + resubscribe until stopped."""
        stop = stop_event or asyncio.Event()
        reconnect_attempt = 0

        while not stop.is_set():
            try:
                ws = self._client.create_feed_websocket(
                    reconnect_delay=self._config.ws_reconnect_delay_sec,
                    max_reconnect_attempts=self._config.ws_max_reconnect_attempts,
                    max_connect_retries=self._config.ws_max_connect_retries,
                    ping_interval=self._config.ws_ping_interval_sec,
                    max_subscriptions=self._config.max_subscriptions,
                )
                async with ws:
                    # On reconnect we must treat server subscription state as cleared.
                    self._subscribed_option_tokens.clear()
                    await ws.subscribe_index(
                        [
                            WsToken(
                                self._config.spot_exchange_segment,
                                self._config.spot_instrument_token,
                            )
                        ]
                    )
                    if self._futures_contract is not None:
                        await self._subscribe_contracts(
                            ws,
                            [
                                WsToken(
                                    self._futures_contract.exchange_segment,
                                    self._futures_contract.instrument_token,
                                )
                            ],
                        )
                    if self._latest_spot is not None and self._latest_spot > 0.0:
                        await self._sync_option_subscriptions(ws, self._latest_spot, force=True)

                    stop_watcher: asyncio.Task[None] | None = None
                    if hasattr(ws, "close"):
                        async def _watch_stop(socket: Any = ws) -> None:
                            await stop.wait()
                            with contextlib.suppress(Exception):
                                await socket.close()

                        stop_watcher = asyncio.create_task(_watch_stop())

                    ws_iter = ws.__aiter__()
                    try:
                        while not stop.is_set():
                            next_task = asyncio.create_task(ws_iter.__anext__())
                            stop_task = asyncio.create_task(stop.wait())
                            done, pending = await asyncio.wait(
                                {next_task, stop_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for task in pending:
                                task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await task
                            if stop.is_set():
                                if next_task in done:
                                    with contextlib.suppress(BaseException):
                                        next_task.exception()
                                break
                            try:
                                msg = next_task.result()
                            except StopAsyncIteration:
                                break

                            recv_ist = normalize_naive_ist(self._clock_fn())
                            if isinstance(msg, SFeedIndex):
                                self._sequence_no += 1
                                tick = normalize_index_message(
                                    msg,
                                    received_at_ist=recv_ist,
                                    sequence_no=self._sequence_no,
                                    fallback_symbol=self._config.spot_instrument_token,
                                )
                                if tick.ltp > 0.0:
                                    self._latest_spot = tick.ltp
                                    await self._sync_option_subscriptions(ws, tick.ltp, force=False)
                                await self._emit_tick(tick)
                            elif isinstance(msg, SFeedScrip):
                                tok_key = str(msg.instrument_token)
                                contract = self._subscribed_option_tokens.get(tok_key)
                                if (
                                    contract is None
                                    and self._futures_contract is not None
                                    and tok_key == self._futures_contract.instrument_token
                                ):
                                    contract = self._futures_contract
                                if contract is None and self._active_universe is not None:
                                    contract = self._active_universe.token_to_contract.get(tok_key)
                                self._sequence_no += 1
                                opt_tick = normalize_scrip_message(
                                    msg,
                                    contract,
                                    received_at_ist=recv_ist,
                                    latest_spot=self._latest_spot,
                                    sequence_no=self._sequence_no,
                                )
                                if opt_tick is not None:
                                    await self._emit_tick(opt_tick)
                    finally:
                        if stop_watcher is not None and not stop_watcher.done():
                            stop_watcher.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await stop_watcher

                # Clean exit if stop_event requested shutdown.
                await self._flush_buffer()
                if stop.is_set():
                    break
                # Otherwise stream closed unexpectedly -> outer reconnect & resubscribe.
                raise ConnectionError("SFeedWebSocket stream ended unexpectedly before shutdown.")

            except asyncio.CancelledError:
                await self._flush_buffer()
                raise
            except Exception as exc:
                await self._flush_buffer()
                if stop.is_set():
                    break
                reconnect_attempt += 1
                self.reconnect_events += 1
                if reconnect_attempt > self._max_outer_reconnects:
                    logger.error(
                        "Exceeded max outer reconnect attempts (%d); stopping market feed: %s",
                        self._max_outer_reconnects,
                        exc,
                    )
                    raise
                logger.warning(
                    "WebSocket feed interrupted (%s); reconnecting & resubscribing in %.2fs "
                    "(attempt %d/%d).",
                    exc,
                    self._reconnect_delay_sec,
                    reconnect_attempt,
                    self._max_outer_reconnects,
                )
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self._reconnect_delay_sec)
                except TimeoutError:
                    continue

        await self._flush_buffer()
        if stop.is_set():
            await self._compact_written_dates()
        return self.total_ticks_captured
