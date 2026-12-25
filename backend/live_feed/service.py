"""Non-blocking live feed service with bounded queues, sticky open positions, and replay log.

Paper/data-only: NEVER imports or calls any order placement, modify, or cancel API.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from neo_api_client.websocket.feed import WsToken

from backend.live_feed.health_gate import FeedHealthConfig, FeedHealthGate, FeedHealthSnapshot
from backend.live_feed.parser import LiveContract, LiveEvent, LiveFeedParser

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30), name="IST")

EventConsumer = Callable[[LiveEvent, FeedHealthSnapshot], None]


@dataclass(frozen=True, slots=True)
class LiveFeedConfig:
    """Runtime configuration for the non-blocking live feed service."""

    log_dir: Path
    max_queue_size: int = 4096
    max_writer_queue_size: int = 8192
    reconnect_base_delay_seconds: float = 1.0
    reconnect_max_delay_seconds: float = 30.0
    reconnect_max_attempts: int = 100
    stale_after_ms: int = 5000
    risk_free_rate: float = 0.065
    health: FeedHealthConfig = field(default_factory=FeedHealthConfig)


def expand_sticky_with_pinned(
    base_contracts: Iterable[LiveContract],
    *,
    open_position_tokens: Iterable[str],
    all_contracts_by_token: dict[str, LiveContract],
    existing_map: dict[str, LiveContract],
    max_subscriptions: int = 1000,
) -> list[LiveContract]:
    """Return contracts to add, guaranteeing open-position tokens stay pinned first."""
    seen = set(existing_map.keys())
    to_add: list[LiveContract] = []
    remaining = max(0, max_subscriptions - len(existing_map))

    # Open paper positions ALWAYS take priority over band expansion.
    for tok in open_position_tokens:
        if remaining <= 0:
            break
        if tok not in seen and tok in all_contracts_by_token:
            to_add.append(all_contracts_by_token[tok])
            seen.add(tok)
            remaining -= 1

    for c in base_contracts:
        if remaining <= 0:
            break
        if c.instrument_token not in seen:
            to_add.append(c)
            seen.add(c.instrument_token)
            remaining -= 1
    return to_add


def _json_default(obj: Any) -> str:
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class ReplayLogWriter:
    """Background daemon writer persisting every processed event append-only (never blocks WS)."""

    def __init__(self, log_path: Path, *, max_queue_size: int = 8192) -> None:
        self.log_path = log_path
        self._queue: queue.Queue[LiveEvent | None] = queue.Queue(maxsize=max_queue_size)
        self.dropped_events: int = 0
        self.written_events: int = 0
        self._thread = threading.Thread(target=self._run, name="live-replay-writer", daemon=True)
        self._started = False

    def start(self) -> None:
        if not self._started:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._started = True
            self._thread.start()

    def enqueue_nowait(self, event: LiveEvent) -> bool:
        """Enqueue without blocking; count drops loudly if disk falls behind."""
        if not self._started:
            self.start()
        try:
            self._queue.put_nowait(event)
            return True
        except queue.Full:
            self.dropped_events += 1
            if self.dropped_events == 1 or self.dropped_events % 100 == 0:
                logger.critical(
                    "Replay writer queue full; dropped_events=%d (never blocking WS).",
                    self.dropped_events,
                )
            return False

    def _run(self) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            while True:
                item = self._queue.get()
                if item is None:
                    fh.flush()
                    break
                record = {
                    "event_kind": item.event_kind,
                    "sequence_no": item.sequence_no,
                    "received_epoch_ms": item.received_epoch_ms,
                    "processed_epoch_ms": item.processed_epoch_ms,
                    "e2e_latency_ms": item.e2e_latency_ms,
                    "payload": item.payload,
                }
                fh.write(json.dumps(record, default=_json_default) + "\n")
                self.written_events += 1
                if self.written_events % 50 == 0:
                    fh.flush()

    def close(self, timeout: float = 5.0) -> None:
        if not self._started:
            return
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        self._started = False


class LiveFeedService:
    """Async WS -> bounded queue -> single consumer (parser + health gate + replay log)."""

    def __init__(
        self,
        *,
        config: LiveFeedConfig,
        parser: LiveFeedParser,
        on_event: EventConsumer | None = None,
        open_positions_provider: Callable[[], Iterable[str]] | None = None,
        trade_date: date | None = None,
    ) -> None:
        self.config = config
        self.parser = parser
        self.on_event = on_event
        self.open_positions_provider = open_positions_provider or (lambda: ())
        self.trade_date = trade_date or parser.today_ist
        self.health = FeedHealthGate(config.health)
        self.raw_queue: asyncio.Queue[tuple[Any, datetime, int, int] | None] = asyncio.Queue(
            maxsize=config.max_queue_size
        )
        self.dropped_ws_messages: int = 0
        self.processed_events: int = 0
        self.max_latency_ms: float = 0.0
        self._lifecycle_seq: int = 0
        self._log_path = (
            config.log_dir / f"date={self.trade_date.isoformat()}" / "live_events.jsonl"
        )
        self.writer = ReplayLogWriter(self._log_path, max_queue_size=config.max_writer_queue_size)

    @property
    def replay_log_path(self) -> Path:
        return self._log_path

    def submit_raw_nowait(
        self,
        msg: Any,
        *,
        received_at_ist: datetime | None = None,
        received_epoch_ms: int | None = None,
        received_mono_ns: int | None = None,
    ) -> bool:
        """Non-blocking push from WS reader task onto bounded queue."""
        now_ist = received_at_ist or datetime.now(IST).replace(tzinfo=None)
        ep_ms = received_epoch_ms if received_epoch_ms is not None else int(time.time() * 1000)
        mono_ns = received_mono_ns if received_mono_ns is not None else time.perf_counter_ns()
        try:
            self.raw_queue.put_nowait((msg, now_ist, ep_ms, mono_ns))
            return True
        except asyncio.QueueFull:
            self.dropped_ws_messages += 1
            if self.dropped_ws_messages == 1 or self.dropped_ws_messages % 100 == 0:
                logger.critical(
                    "Live WS queue full; dropped_ws_messages=%d.", self.dropped_ws_messages
                )
            return False

    def _emit_lifecycle_event(self, kind: str, payload: dict[str, Any]) -> None:
        self._lifecycle_seq += 1
        ep_ms = int(time.time() * 1000)
        ev = LiveEvent(
            event_kind=kind,  # type: ignore[arg-type]
            sequence_no=self._lifecycle_seq,
            received_epoch_ms=ep_ms,
            processed_epoch_ms=ep_ms,
            e2e_latency_ms=0.0,
            payload=payload,
        )
        self.writer.enqueue_nowait(ev)
        if self.on_event is not None:
            self.on_event(ev, self.health.snapshot())

    async def consume_loop(self) -> None:
        """Single consumer task: parses messages, updates health gate, logs replay events."""
        self.writer.start()
        try:
            while True:
                item = await self.raw_queue.get()
                if item is None:
                    break
                msg, recv_ist, recv_ep_ms, recv_mono_ns = item
                ev = self.parser.parse_message(
                    msg,
                    received_at_ist=recv_ist,
                    received_epoch_ms=recv_ep_ms,
                    received_mono_ns=recv_mono_ns,
                )
                if ev is None:
                    continue
                is_stale = bool(ev.payload.get("is_stale", False))
                snap = self.health.record_tick(
                    received_epoch_ms=ev.received_epoch_ms,
                    is_stale=is_stale,
                )
                self.processed_events += 1
                if ev.e2e_latency_ms > self.max_latency_ms:
                    self.max_latency_ms = ev.e2e_latency_ms
                self.writer.enqueue_nowait(ev)
                if self.on_event is not None:
                    self.on_event(ev, snap)
        finally:
            self.writer.close()

    async def run_with_client(
        self,
        client: Any,
        *,
        index_tokens: list[tuple[str, str]],
        all_contracts_by_token: dict[str, LiveContract],
        stop_event: asyncio.Event,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        """Connect, subscribe (always keeping open positions pinned), and reconnect on drops."""
        consumer_task = asyncio.create_task(self.consume_loop())
        delay = self.config.reconnect_base_delay_seconds
        attempts = 0
        try:
            while not stop_event.is_set():
                try:
                    ws = client.create_feed_websocket()
                    async with ws:
                        if index_tokens:
                            await ws.subscribe_index(
                                [WsToken(seg, tok) for seg, tok in index_tokens]
                            )
                        pinned = list(self.open_positions_provider())
                        for tok in pinned:
                            if (
                                tok in all_contracts_by_token
                                and tok not in self.parser.contracts_map
                            ):
                                self.parser.contracts_map[tok] = all_contracts_by_token[tok]
                        depth_tokens = [
                            WsToken(c.exchange_segment, c.instrument_token)
                            for c in self.parser.contracts_map.values()
                        ]
                        if depth_tokens:
                            await ws.subscribe_depth(depth_tokens)
                        delay = self.config.reconnect_base_delay_seconds
                        if attempts > 0:
                            self._emit_lifecycle_event(
                                "RECONNECT",
                                {
                                    "attempt": attempts,
                                    "resubscribed_count": len(depth_tokens),
                                    "pinned_open_positions": pinned,
                                },
                            )
                        async for msg in ws:
                            self.submit_raw_nowait(msg)
                            if stop_event.is_set():
                                break
                except Exception as exc:
                    attempts += 1
                    reason = f"ws_disconnect:{type(exc).__name__}"
                    self.health.mark_disconnected(reason)
                    self._emit_lifecycle_event(
                        "GAP",
                        {"reason": reason, "error": str(exc), "attempt": attempts},
                    )
                    if stop_event.is_set() or attempts >= self.config.reconnect_max_attempts:
                        break
                    await sleep_fn(delay)
                    delay = min(self.config.reconnect_max_delay_seconds, delay * 2.0)
        finally:
            await self.raw_queue.put(None)
            with contextlib.suppress(asyncio.CancelledError):
                await consumer_task
