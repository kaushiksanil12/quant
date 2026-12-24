"""Tests for dated NSE market calendar, last-50 in-market gaps, and 78-bar session labelling."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.auth import LiveAuthConfig
from backend.paper.live_tailer import LivePartsTailer, LiveTailerConfig
from ml.data_processing.market_calendar import resolve_market_session_status


def test_market_calendar_holiday_weekend_preopen_expiry_and_after_close() -> None:
    # Holiday from configs/reference/nse_trading_holidays.csv (Republic Day 2026-01-26)
    hol = resolve_market_session_status(datetime(2026, 1, 26, 11, 0, 0))
    assert hol.is_open is False
    assert hol.is_holiday is True
    assert hol.label == "HOLIDAY"

    # Weekend (Saturday 2026-12-26)
    wk = resolve_market_session_status(datetime(2026, 12, 26, 11, 0, 0))
    assert wk.is_open is False
    assert wk.is_weekend is True
    assert wk.label == "WEEKEND"

    # Pre-open (Thursday 2026-12-24 09:10 IST)
    pre = resolve_market_session_status(datetime(2026, 12, 24, 9, 10, 0))
    assert pre.is_open is False
    assert pre.label == "PRE_OPEN"
    assert pre.open_ist == "09:15"
    assert pre.close_ist == "15:45"

    # Non-expiry day CAS 2.0 open at 15:35 IST (closes 15:45 IST)
    non_exp_late = resolve_market_session_status(datetime(2026, 12, 24, 15, 35, 0))
    assert non_exp_late.is_open is True
    assert non_exp_late.is_expiry_day is False
    assert non_exp_late.label == "OPEN"

    # Non-expiry day after close at 15:46 IST
    after = resolve_market_session_status(datetime(2026, 12, 24, 15, 46, 0))
    assert after.is_open is False
    assert after.label == "AFTER_CLOSE"

    # Expiry day (Tuesday 2026-12-29): open at 15:25, CLOSED at 15:30 IST (CAS 2.0)
    exp_open = resolve_market_session_status(datetime(2026, 12, 29, 15, 25, 0))
    assert exp_open.is_open is True
    assert exp_open.is_expiry_day is True
    assert exp_open.label == "OPEN_EXPIRY"
    assert exp_open.close_ist == "15:30"

    exp_closed = resolve_market_session_status(datetime(2026, 12, 29, 15, 32, 0))
    assert exp_closed.is_open is False
    assert exp_closed.is_expiry_day is True
    assert exp_closed.label == "CLOSED_EXPIRY_1530"


def test_gaps_today_filters_in_market_and_returns_last_50_plus_total_count(tmp_path: Path) -> None:
    cfg = LiveTailerConfig(
        collector_data_dir=tmp_path / "collector_data",
        live_state_dir=tmp_path / "live_state",
    )
    day = date(2026, 12, 24)
    day_dir = cfg.day_dir(day)
    day_dir.mkdir(parents=True, exist_ok=True)

    gap_lines: list[str] = [
        # Out-of-market (pre-open) — must be excluded
        json.dumps(
            {
                "gap_start_ist": "2026-12-24T09:05:00",
                "gap_end_ist": "2026-12-24T09:10:00",
                "duration_ms": 300000,
                "reason": "pre_open_noise",
            }
        )
    ]
    # 60 in-market gaps
    base = datetime(2026, 12, 24, 9, 20, 0)
    for i in range(60):
        s = base + timedelta(minutes=2 * i)
        e = s + timedelta(seconds=10)
        gap_lines.append(
            json.dumps(
                {
                    "gap_start_ist": s.isoformat(),
                    "gap_end_ist": e.isoformat(),
                    "duration_ms": 10000,
                    "reason": f"gap_{i:02d}",
                }
            )
        )
    # Out-of-market (after-close) — must be excluded
    gap_lines.append(
        json.dumps(
            {
                "gap_start_ist": "2026-12-24T15:50:00",
                "gap_end_ist": "2026-12-24T15:55:00",
                "duration_ms": 300000,
                "reason": "after_close_noise",
            }
        )
    )
    (day_dir / "gaps.jsonl").write_text("\n".join(gap_lines) + "\n", encoding="utf-8")

    tailer = LivePartsTailer(cfg)
    health, _ = tailer.poll_once(now_ist=datetime(2026, 12, 24, 14, 0, 0))
    assert health["market_is_open"] is True
    assert health["market_session_label"] == "OPEN"
    assert health["gaps_today_count"] == 60
    assert health["gaps_today_seconds"] == 600.0
    assert len(health["gaps_today"]) == 50
    assert health["gaps_today"][0]["reason"] == "gap_10"
    assert health["gaps_today"][-1]["reason"] == "gap_59"

    # Verify API validates and serves the enriched read-only payload.
    app = create_app(
        live_state_dir=cfg.live_state_dir,
        auth_config=LiveAuthConfig(token="tok-gap", cookie_secure=False),
    )
    client = TestClient(app)
    assert client.post("/auth/login", json={"token": "tok-gap"}).status_code == 200
    resp = client.get("/live/health").json()
    assert resp["gaps_today_count"] == 60
    assert len(resp["gaps_today"]) == 50
    assert resp["market_is_open"] is True


def test_closed_bars_cap_78_and_previous_session_labelled(tmp_path: Path) -> None:
    cfg = LiveTailerConfig(
        collector_data_dir=tmp_path / "collector_data",
        live_state_dir=tmp_path / "live_state",
        bar_close_grace_seconds=5.0,
    )
    tailer = LivePartsTailer(cfg)

    # Seed 80 completed bars from previous session (2026-12-23)
    prev_bars = [
        {
            "trade_date": "2026-12-23",
            "bar_start_ist": (datetime(2026, 12, 23, 9, 15) + timedelta(minutes=5 * i)).isoformat(),
            "bar_close_ist": (datetime(2026, 12, 23, 9, 20) + timedelta(minutes=5 * i)).isoformat(),
            "open": 25000.0 + i,
            "high": 25010.0 + i,
            "low": 24995.0 + i,
            "close": 25005.0 + i,
            "tick_count": 5,
            "emitted_at_ist": "2026-12-23T15:46:00",
        }
        for i in range(80)
    ]
    cfg.live_state_dir.mkdir(parents=True, exist_ok=True)
    cfg.state_path.write_text(
        json.dumps({"trade_date": "2026-12-23", "recent_closed_bars": prev_bars}),
        encoding="utf-8",
    )

    # On 2026-12-24 before today's first bar closes, previous session is clearly labelled & <= 78
    _, m_prev = tailer.poll_once(now_ist=datetime(2026, 12, 24, 9, 16, 0))
    assert m_prev["closed_bars_session_label"] == "PREVIOUS_SESSION"
    assert m_prev["closed_bars_trade_date"] == "2026-12-23"
    assert len(m_prev["closed_spot_5m"]) == 78
    assert all(b["trade_date"] == "2026-12-23" for b in m_prev["closed_spot_5m"])

    # Once today's first 5m bar closes, label flips cleanly to CURRENT_SESSION
    parts_dir = cfg.day_dir(date(2026, 12, 24)) / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime(2026, 12, 24, 9, 15, 30)
    pl.DataFrame(
        [
            {
                "schema_version": "v2",
                "received_at_ist": ts,
                "received_epoch_ms": int(ts.timestamp() * 1000),
                "is_stale": False,
                "instrument_kind": "SPOT",
                "trading_symbol": "Nifty 50",
                "expiry_date": None,
                "strike_price": None,
                "option_type": None,
                "ltp": 25500.0,
                "bid": 0.0,
                "ask": 0.0,
                "spread_pts": 0.0,
                "full_spread_bps": None,
                "spot_at_tick": 25500.0,
                "forward_price": 25540.0,
                "basis_pts": None,
                "india_vix_at_tick": 13.0,
                "volume": 0,
                "open_interest": 0,
                "iv": None,
                "delta": None,
                "gamma": None,
                "vega": None,
                "theta_per_day": None,
                "greeks_status": "not_option",
            }
        ]
    ).write_parquet(parts_dir / "part-0001.parquet")

    _, m_cur = tailer.poll_once(now_ist=datetime(2026, 12, 24, 9, 20, 10))
    assert m_cur["closed_bars_session_label"] == "CURRENT_SESSION"
    assert m_cur["closed_bars_trade_date"] == "2026-12-24"
    assert len(m_cur["closed_spot_5m"]) == 1
    assert m_cur["closed_spot_5m"][0]["trade_date"] == "2026-12-24"
