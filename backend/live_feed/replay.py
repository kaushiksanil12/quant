"""Deterministic exact-order replay runner for logged ``live_events.jsonl`` files."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from backend.live_feed.health_gate import FeedHealthConfig, FeedHealthGate, FeedHealthSnapshot
from backend.live_feed.parser import EventKind, LiveEvent


def replay_live_events(
    log_path: Path,
    on_event: Callable[[LiveEvent, FeedHealthSnapshot], None],
    *,
    health_config: FeedHealthConfig | None = None,
) -> int:
    """Replay every recorded event in exact logged order through ``on_event``."""
    gate = FeedHealthGate(health_config or FeedHealthConfig())
    replayed = 0
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            raw = json.loads(text)
            kind: EventKind = raw["event_kind"]
            ev = LiveEvent(
                event_kind=kind,
                sequence_no=int(raw["sequence_no"]),
                received_epoch_ms=int(raw["received_epoch_ms"]),
                processed_epoch_ms=int(raw["processed_epoch_ms"]),
                e2e_latency_ms=float(raw["e2e_latency_ms"]),
                payload=dict(raw["payload"]),
            )
            if kind == "GAP":
                gate.mark_disconnected(str(ev.payload.get("reason") or "replay_gap"))
                snap = gate.snapshot()
            elif kind == "TICK":
                snap = gate.record_tick(
                    received_epoch_ms=ev.received_epoch_ms,
                    is_stale=bool(ev.payload.get("is_stale", False)),
                )
            else:
                snap = gate.snapshot()
            on_event(ev, snap)
            replayed += 1
    return replayed
