"""Safe, read-only Kotak Neo concurrent-login & dual-WS probe (zero order APIs).

Verifies whether a SECOND login + WebSocket subscription terminates or degrades the
running archive collector on EC2. Uses a temporary session file and subscribes to
ONLY 1 index (``Nifty 50``) for a short window (default 30s).

Usage (run locally while watching EC2 collector logs in another terminal):
    .venv\\Scripts\\python.exe scripts\\probe_kotak_concurrent_ws.py --seconds 30
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from neo_api_client.websocket.feed import SFeedIndex, WsToken

from backend.broker.kotak.client import KotakDataOnlyClient
from backend.broker.kotak.config import DEFAULT_KOTAK_ENV_PATH, load_kotak_credentials

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


async def _run_probe(env_path: Path, seconds: float) -> int:
    creds = load_kotak_credentials(env_path=env_path)
    client = KotakDataOnlyClient(creds, environment="prod")
    # Save session strictly to a temp dir so neither EC2 nor local cached session is touched.
    with tempfile.TemporaryDirectory(prefix="kotak_probe_") as tmp_dir:
        tmp_session = Path(tmp_dir) / "probe_session.json"
        print("Step 1/3: Running fresh 2FA login (isolated temp session)...", flush=True)
        client.authenticate_2fa()
        client.save_session(tmp_session)
        print("Step 2/3: Opening second WS subscribed ONLY to Nifty 50...", flush=True)

        ticks = 0
        first_ist: str | None = None
        last_ist: str | None = None
        deadline = time.monotonic() + seconds
        ws = client.create_feed_websocket(max_subscriptions=5)
        async with ws:
            await ws.subscribe_index([WsToken("nse_cm", "Nifty 50")])
            async for msg in ws:
                if isinstance(msg, SFeedIndex):
                    now_str = datetime.now(IST).strftime("%H:%M:%S.%f")[:-3]
                    if first_ist is None:
                        first_ist = now_str
                    last_ist = now_str
                    ticks += 1
                    if ticks <= 3 or ticks % 10 == 0:
                        print(
                            f"  tick#{ticks:03d} @ {now_str} IST | ltp={msg.last_traded_price}",
                            flush=True,
                        )
                if time.monotonic() >= deadline:
                    break

    print(
        f"Step 3/3: Probe done. received={ticks} ticks | first={first_ist} last={last_ist}\n"
        "Verify EC2 logs show ZERO 401/403/disconnect/new gaps.jsonl lines during this window.",
        flush=True,
    )
    return 0 if ticks > 0 else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Kotak concurrent WS login probe.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_KOTAK_ENV_PATH)
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    return asyncio.run(_run_probe(args.env_file, max(5.0, float(args.seconds))))


if __name__ == "__main__":
    raise SystemExit(main())
