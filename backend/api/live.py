"""Read-only loader & SSE streamer for Stage 1 live health and market snapshots.

Reads compact JSON snapshots written by ``backend/paper/live_tailer.py`` in
``LIVE_STATE_DIR``. Never scans collector Parquet files directly in HTTP request
handlers, keeping the API memory footprint tiny on a 1 GB EC2 instance.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import Request

from backend.api.schemas import LiveHealthResponse, LiveMarketResponse

DEFAULT_SSE_INTERVAL_SECONDS = 5.0


def resolve_live_state_dir(override: Path | None = None) -> Path:
    if override is not None:
        return override
    raw = os.environ.get("LIVE_STATE_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path.cwd() / "var" / "live_state"


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def read_live_health(live_state_dir: Path) -> LiveHealthResponse:
    """Return latest collector/tailer health snapshot (never mutates state)."""
    raw = _read_json_dict(live_state_dir / "live_health.json")
    if raw is None:
        return LiveHealthResponse(
            status="no_data",
            model_status="no_model",
            last_error="live_health.json not found yet (start backend.paper.live_tailer).",
        )
    return LiveHealthResponse.model_validate(raw)


def read_live_market(live_state_dir: Path) -> LiveMarketResponse:
    """Return latest spot/future/VIX/option snapshot and closed 5m spot bars."""
    raw = _read_json_dict(live_state_dir / "live_market.json")
    if raw is None:
        return LiveMarketResponse(model_status="no_model")
    return LiveMarketResponse.model_validate(raw)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


async def sse_live_events(
    request: Request,
    live_state_dir: Path,
    *,
    interval_seconds: float = DEFAULT_SSE_INTERVAL_SECONDS,
    max_events: int | None = None,
) -> AsyncIterator[str]:
    """Stream ``health`` and ``market`` SSE updates; stop immediately on disconnect."""
    sent = 0
    while True:
        if await request.is_disconnected():
            break
        health = read_live_health(live_state_dir)
        market = read_live_market(live_state_dir)
        yield _format_sse("health", health.model_dump())
        yield _format_sse("market", market.model_dump())
        sent += 1
        if max_events is not None and sent >= max_events:
            break
        await asyncio.sleep(interval_seconds)
