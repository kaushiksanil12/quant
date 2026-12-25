"""Unit tests for backend.live_feed.two_sessions (offline, mocked SDK, redaction & IPC)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from backend.live_feed import two_sessions as ts


class _FakeWs:
    def __init__(self, *, fail_connect: bool = False) -> None:
        self.fail_connect = fail_connect
        self.is_connected = False
        self.on_connect: Any = None
        self.on_disconnect: Any = None
        self.on_error: Any = None
        self.on_message: Any = None
        self.subscribed: list[Any] = []

    async def connect(self) -> None:
        if self.fail_connect:
            raise ConnectionError("ws refused")
        self.is_connected = True
        if self.on_connect:
            self.on_connect()

    async def subscribe_index(self, tokens: list[Any]) -> None:
        self.subscribed.extend(tokens)

    async def close(self) -> None:
        self.is_connected = False
        if self.on_disconnect:
            self.on_disconnect()


class _FakeClient:
    def __init__(self, *, fail_reconnect_once: bool = False) -> None:
        self.ws_created = 0
        self.fail_reconnect_once = fail_reconnect_once

    def totp_login(self, **kw: Any) -> dict[str, Any]:
        return {"data": {"status": "ok"}}

    def totp_validate(self, **kw: Any) -> dict[str, Any]:
        return {
            "data": {
                "token": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature",
                "sid": "super-secret-sid-9999",
                "dataCenter": "e22",
            }
        }

    def quotes(self, **kw: Any) -> list[dict[str, Any]]:
        return [{"ltp": "25526.00"}]

    def create_websocket(self, **kw: Any) -> _FakeWs:
        self.ws_created += 1
        fail = self.fail_reconnect_once and self.ws_created == 2
        return _FakeWs(fail_connect=fail)


def _write_env(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "NEO_CONSUMER_KEY=secret-consumer-key-1234",
                "NEO_MOBILE_NUMBER=+919999999999",
                "NEO_UCC=ABCDE",
                "NEO_MPIN=123456",
                "NEO_TOTP_SECRET=JBSWY3DPEHPK3PXP",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_secret_redactor_scrubs_values_jwts_and_kv_pairs() -> None:
    redactor = ts.SecretRedactor(["secret-consumer-key-1234", "998877", "super-secret-sid-9999"])
    raw = (
        "key=secret-consumer-key-1234 otp=998877 sid=super-secret-sid-9999 "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdef "
        "Bearer abcdef123456"
    )
    cleaned = redactor.redact(raw)
    assert "secret-consumer-key-1234" not in cleaned
    assert "998877" not in cleaned
    assert "super-secret-sid-9999" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert "abcdef123456" not in cleaned
    assert "***JWT***" in cleaned


def test_coordinator_with_real_subprocess_session_b_and_no_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _write_env(tmp_path / "kotak_neo.env")
    log_dir = tmp_path / "logs"

    # Minimal child script simulating Session B IPC over stdout/stdin.
    fake_b = tmp_path / "fake_b.py"
    fake_b.write_text(
        "\n".join(
            [
                "import json, sys, time",
                "def emit(ev, **kw):",
                "    d = {'timestamp_ist': '2026-12-25 15:00:00.000 IST', "
                "'session': 'B', 'event': ev}",
                "    d.update(kw)",
                "    print(json.dumps(d), flush=True)",
                "emit('b_login_ok', data_center='e22')",
                "emit('b_connected', is_connected=True, pid=123)",
                "line = sys.stdin.readline()",
                "emit('b_closed', ticks=3, unexpected_disconnects=0, errors=0)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ts, "_create_sdk_client", lambda env: _FakeClient())
    monkeypatch.setattr(ts, "_generate_totp", lambda *a, **kw: ("654321", 100))

    rc = ts.main(
        [
            "--env-file",
            str(env_path),
            "--log-dir",
            str(log_dir),
            "--watch-seconds",
            "1.5",
            "--check-interval-sec",
            "0.5",
            "--reconnect-after-sec",
            "0.5",
            "--post-close-watch-sec",
            "0.2",
        ],
        script_path=fake_b,
    )
    assert rc == 0

    reports = list(log_dir.glob("*_report.json"))
    logs = list(log_dir.glob("*.jsonl"))
    assert len(reports) == 1
    assert len(logs) == 1

    report = json.loads(reports[0].read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["session_b_login_succeeded"] is True
    assert summary["a_stayed_open_when_b_connected"] is True
    assert summary["a_reconnected_while_b_open"] is True
    assert summary["a_rest_ok_after_b_connected"] is True
    assert summary["b_stayed_open_during_watch"] is True
    assert summary["a_stayed_open_after_b_closed"] is True
    assert summary["a_rest_ok_after_b_closed"] is True
    assert summary["a_reconnected_after_b_close"] is True
    assert summary["b_ticks_received"] == 3
    assert report["proven"]
    assert report["market_hours_only"]

    combined = reports[0].read_text(encoding="utf-8") + logs[0].read_text(encoding="utf-8")
    for secret in (
        "secret-consumer-key-1234",
        "+919999999999",
        "ABCDE",
        "123456",
        "JBSWY3DPEHPK3PXP",
        "654321",
        "super-secret-sid-9999",
        "eyJhbGciOiJIUzI1NiJ9",
    ):
        assert secret not in combined

    # Sanity: module imports cleanly without order API references.
    src = Path(ts.__file__).read_text(encoding="utf-8")
    for forbidden in ("place_order", "modify_order", "cancel_order"):
        assert forbidden not in src

    wrapper_src = (
        Path(__file__).resolve().parents[2] / "scripts" / "test_two_sessions.py"
    ).read_text(encoding="utf-8")
    assert len(wrapper_src.splitlines()) <= 45
    assert sys.executable  # keeps import used
