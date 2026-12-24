"""Stage 1 tests: read-only collector parts tailer, compaction fallback, causality, SSE auth."""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.auth import LiveAuthConfig
from backend.paper.live_tailer import LivePartsTailer, LiveTailerConfig


def _tick_row(
    ts: datetime,
    kind: str,
    sym: str,
    ltp: float,
    *,
    is_stale: bool = False,
    strike: float | None = None,
    opt_type: str | None = None,
    bid: float = 0.0,
    ask: float = 0.0,
    basis_pts: float | None = None,
    iv: float | None = None,
) -> dict[str, object]:
    return {
        "schema_version": "v2",
        "received_at_ist": ts,
        "received_epoch_ms": int(ts.timestamp() * 1000),
        "is_stale": is_stale,
        "instrument_kind": kind,
        "trading_symbol": sym,
        "expiry_date": None if kind in {"SPOT", "VIX"} else date(2026, 12, 29),
        "strike_price": strike,
        "option_type": opt_type,
        "ltp": ltp,
        "bid": bid,
        "ask": ask,
        "spread_pts": round(ask - bid, 4) if ask >= bid > 0 else 0.0,
        "full_spread_bps": None,
        "spot_at_tick": 25500.0,
        "forward_price": 25540.0,
        "basis_pts": basis_pts,
        "india_vix_at_tick": 13.2,
        "volume": 1000,
        "open_interest": 50000,
        "iv": iv,
        "delta": 0.5 if kind == "OPTION" else None,
        "gamma": 0.001 if kind == "OPTION" else None,
        "vega": 10.0 if kind == "OPTION" else None,
        "theta_per_day": -11.0 if kind == "OPTION" else None,
        "greeks_status": "OK" if kind == "OPTION" else "not_option",
    }


def _write_part(parts_dir: Path, name: str, rows: list[dict[str, object]]) -> Path:
    parts_dir.mkdir(parents=True, exist_ok=True)
    path = parts_dir / name
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_tailer_ignores_tmp_persists_cursor_and_handles_compaction(tmp_path: Path) -> None:
    collector_dir = tmp_path / "collector_data"
    state_dir = tmp_path / "live_state"
    cfg = LiveTailerConfig(collector_data_dir=collector_dir, live_state_dir=state_dir)
    day = date(2026, 12, 24)
    day_dir = cfg.day_dir(day)
    parts_dir = day_dir / "parts"

    t0 = datetime(2026, 12, 24, 9, 15, 0)
    t1 = datetime(2026, 12, 24, 9, 15, 30)
    t2 = datetime(2026, 12, 24, 9, 16, 0)

    p1 = _write_part(
        parts_dir,
        "part-0001.parquet",
        [
            _tick_row(t0, "SPOT", "Nifty 50", 25500.0),
            _tick_row(t0, "VIX", "India VIX", 13.1),
            _tick_row(
                t0,
                "FUTURE",
                "NIFTY26DECFUT",
                25540.0,
                bid=25539.0,
                ask=25541.0,
                basis_pts=40.0,
            ),
        ],
    )
    # In-flight .tmp file must be ignored completely.
    _write_part(
        parts_dir,
        "part-0002.parquet.tmp",
        [_tick_row(t1, "SPOT", "Nifty 50", 99999.0)],
    )
    (day_dir / "gaps.jsonl").write_text(
        json.dumps({"duration_ms": 15000, "reason": "tick_silence"}) + "\n",
        encoding="utf-8",
    )
    (day_dir / "quality_report.json").write_text(
        json.dumps({"status": "PASS", "total_rows": 3}),
        encoding="utf-8",
    )

    tailer = LivePartsTailer(cfg)
    now_epoch = time.time()
    os.utime(p1, (now_epoch - 2, now_epoch - 2))
    health, market = tailer.poll_once(
        now_ist=datetime(2026, 12, 24, 9, 15, 40),
        now_epoch=now_epoch,
    )
    assert health["status"] == "healthy"
    assert health["rows_ingested"] == 3
    assert health["gaps_today_count"] == 1
    assert health["gaps_today_seconds"] == 15.0
    assert health["quality_report_status"] == "PASS"
    assert health["model_status"] == "no_model"
    assert market["spot"]["ltp"] == 25500.0
    assert market["vix"]["ltp"] == 13.1
    assert market["basis_pts"] == 40.0

    # Restart simulation: second poll with a new LivePartsTailer does NOT re-read part-0001.
    tailer2 = LivePartsTailer(cfg)
    h2, _ = tailer2.poll_once(now_ist=datetime(2026, 12, 24, 9, 15, 45), now_epoch=now_epoch + 5)
    assert h2["rows_ingested"] == 3
    assert h2["new_rows_last_poll"] == 0

    # EOD compaction fallback: parts deleted, final row only present in ticks_v2.parquet.
    p1.unlink()
    compacted = day_dir / "ticks_v2.parquet"
    pl.DataFrame(
        [
            _tick_row(t0, "SPOT", "Nifty 50", 25500.0),
            _tick_row(
                t2,
                "OPTION",
                "NIFTY26DEC25500CE",
                120.0,
                strike=25500.0,
                opt_type="CE",
                bid=119.8,
                ask=120.2,
                iv=0.11,
            ),
        ]
    ).write_parquet(compacted)
    os.utime(compacted, (now_epoch + 10, now_epoch + 10))
    h3, m3 = tailer2.poll_once(now_ist=datetime(2026, 12, 24, 9, 16, 10), now_epoch=now_epoch + 10)
    assert h3["compacted_fallback_used"] is True
    assert h3["rows_ingested"] == 4  # strictly only the 1 unseen tail row added
    assert len(m3["options_snapshot"]) == 1
    assert m3["options_snapshot"][0]["trading_symbol"] == "NIFTY26DEC25500CE"


def test_tailer_5m_bar_close_causality_matches_batch(tmp_path: Path) -> None:
    cfg = LiveTailerConfig(
        collector_data_dir=tmp_path / "collector_data",
        live_state_dir=tmp_path / "live_state",
        bar_close_grace_seconds=5.0,
    )
    day = date(2026, 12, 24)
    parts_dir = cfg.day_dir(day) / "parts"

    _write_part(
        parts_dir,
        "part-0001.parquet",
        [
            _tick_row(datetime(2026, 12, 24, 9, 15, 10), "SPOT", "Nifty 50", 25500.0),
            _tick_row(datetime(2026, 12, 24, 9, 17, 0), "SPOT", "Nifty 50", 25530.0),
            _tick_row(datetime(2026, 12, 24, 9, 18, 0), "SPOT", "Nifty 50", 25490.0),
            _tick_row(datetime(2026, 12, 24, 9, 19, 55), "SPOT", "Nifty 50", 25520.0),
            _tick_row(datetime(2026, 12, 24, 9, 20, 1), "SPOT", "Nifty 50", 25600.0),
        ],
    )
    tailer = LivePartsTailer(cfg)
    # At 09:20:04 (< 09:20:00 + 5s grace), bar [09:15, 09:20) must NOT close yet.
    _, m_early = tailer.poll_once(now_ist=datetime(2026, 12, 24, 9, 20, 4))
    assert m_early["bars_closed_count"] == 0

    # At 09:20:06 (>= grace), bar [09:15, 09:20) closes WITHOUT the 09:20:01 tick (25600).
    _, m_closed = tailer.poll_once(now_ist=datetime(2026, 12, 24, 9, 20, 6))
    assert m_closed["bars_closed_count"] == 1
    bar = m_closed["closed_spot_5m"][0]
    assert (bar["open"], bar["high"], bar["low"], bar["close"], bar["tick_count"]) == (
        25500.0,
        25530.0,
        25490.0,
        25520.0,
        4,
    )


def test_live_endpoints_httponly_cookie_auth_and_sse(tmp_path: Path) -> None:
    # 1. Fail-closed (503) when QUAT_API_AUTH_TOKEN is unset.
    app_disabled = create_app(
        live_state_dir=tmp_path,
        auth_config=LiveAuthConfig(token=None),
    )
    c_dis = TestClient(app_disabled)
    assert c_dis.get("/auth/status").json() == {"auth_enabled": False, "authenticated": False}
    assert c_dis.get("/live/health").status_code == 503
    assert c_dis.get("/live/market").status_code == 503
    assert c_dis.get("/live/stream").status_code == 503

    # 2. Enforced HttpOnly cookie auth (401 without cookie, 200 with cookie + SSE).
    (tmp_path / "live_health.json").write_text(
        json.dumps({"status": "healthy", "rows_ingested": 42, "model_status": "no_model"}),
        encoding="utf-8",
    )
    (tmp_path / "live_market.json").write_text(
        json.dumps({"spot": {"ltp": 25510.5}, "bars_closed_count": 1, "model_status": "no_model"}),
        encoding="utf-8",
    )
    app = create_app(
        live_state_dir=tmp_path,
        auth_config=LiveAuthConfig(token="super-secret-test-token", cookie_secure=False),
    )
    client = TestClient(app)

    assert client.get("/live/health").status_code == 401
    assert client.get("/live/market").status_code == 401
    assert client.get("/live/stream?max_events=1").status_code == 401
    assert client.post("/auth/login", json={"token": "wrong"}).status_code == 401

    login_resp = client.post("/auth/login", json={"token": "super-secret-test-token"})
    assert login_resp.status_code == 200
    assert login_resp.json() == {"auth_enabled": True, "authenticated": True}
    set_cookie = login_resp.headers.get("set-cookie", "").lower()
    assert "quat_session=" in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=strict" in set_cookie

    assert client.get("/live/health").json()["rows_ingested"] == 42
    assert client.get("/live/market").json()["spot"]["ltp"] == 25510.5

    sse_resp = client.get("/live/stream?interval_seconds=1&max_events=1")
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers.get("content-type", "")
    assert "event: health" in sse_resp.text
    assert "event: market" in sse_resp.text

    logout_resp = client.post("/auth/logout")
    assert logout_resp.status_code == 200
    assert client.get("/live/health").status_code == 401
