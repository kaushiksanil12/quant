"""Two-session concurrent Kotak Neo WebSocket & REST verification harness.

Strictly read-only market-data test (zero trading APIs, never modifies the collector).
- Session A logs in, opens a WebSocket, subscribes to NIFTY spot, and stays open.
- Session B runs in a separate OS process, logs in with the same credentials, and
  subscribes to the same NIFTY spot token.
- Verifies whether A's WebSocket stays open, A can reconnect while B is open, and A's
  REST calls succeed — both while B is open (10-minute watch) and after B closes.
- Logs every connect, disconnect, reconnect, check, and error with IST timestamps.
- Strictly redacts credentials, OTPs, session tokens, SIDs, and JWTs from all outputs.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
DEFAULT_WATCH_SECONDS = 600.0
DEFAULT_CHECK_INTERVAL_SEC = 30.0
DEFAULT_RECONNECT_AFTER_SEC = 60.0
DEFAULT_POST_CLOSE_WATCH_SEC = 30.0
SPOT_SEGMENT = "nse_cm"
SPOT_TOKEN = "Nifty 50"

_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*")
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(token|sid|auth|mpin|totp|secret|password|consumer_key|mobile_number|ucc)"
    r"(\s*[:=]\s*['\"]?)([^'\",\s}]+)"
)


def _now_ist_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " IST"


def _default_data_root() -> Path:
    return Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))


def _default_env_path() -> Path:
    return _default_data_root() / "secrets" / "kotak_neo.env"


def _default_log_dir() -> Path:
    return _default_data_root() / "state" / "two_sessions_test"


class SecretRedactor:
    """Redacts known secrets, OTPs, session tokens, SIDs, and JWT-like substrings."""

    def __init__(self, initial: list[str] | None = None) -> None:
        self._secrets: set[str] = set()
        for value in initial or []:
            self.add(value)

    def add(self, value: str | None) -> None:
        if not value:
            return
        cleaned = value.strip()
        if len(cleaned) >= 4:
            self._secrets.add(cleaned)

    def redact(self, text: str) -> str:
        out = str(text)
        for sec in sorted(self._secrets, key=len, reverse=True):
            out = out.replace(sec, "***")
        out = _JWT_RE.sub("***JWT***", out)
        out = _BEARER_RE.sub(r"\1***", out)
        out = _KV_SECRET_RE.sub(r"\1\2***", out)
        return out

    def redact_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            return {str(k): self.redact_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.redact_obj(v) for v in obj]
        return obj


def _load_env_mapping(env_path: Path) -> dict[str, str]:
    if not env_path.exists():
        raise FileNotFoundError(f"Credentials file not found: {env_path}")
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", maxsplit=1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def _require_credentials(env_path: Path) -> tuple[dict[str, str], SecretRedactor]:
    env = _load_env_mapping(env_path)
    required = ("NEO_CONSUMER_KEY", "NEO_MOBILE_NUMBER", "NEO_UCC", "NEO_MPIN")
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise ValueError(f"Missing required keys in {env_path}: {', '.join(missing)}")
    redactor = SecretRedactor([env.get(k, "") for k in (*required, "NEO_TOTP_SECRET")])
    return env, redactor


def _generate_totp(
    env: dict[str, str],
    redactor: SecretRedactor,
    *,
    label: str,
    avoid_window: int | None = None,
) -> tuple[str, int]:
    """Return ``(6_digit_totp, window_index)`` without logging or echoing the code."""
    secret = env.get("NEO_TOTP_SECRET", "").strip()
    if secret:
        import pyotp

        while True:
            now = time.time()
            window = int(now // 30)
            if avoid_window is not None and window == avoid_window:
                sleep_s = 30.0 - (now % 30.0) + 0.5
                time.sleep(max(0.2, sleep_s))
                continue
            code = str(pyotp.TOTP(secret).now()).strip()
            redactor.add(code)
            return code, window

    if avoid_window is not None:
        now = time.time()
        if int(now // 30) == avoid_window:
            sleep_s = 30.0 - (now % 30.0) + 0.5
            print(
                f"[{_now_ist_str()}] Waiting {sleep_s:.1f}s for next 30s TOTP window for {label}.",
                flush=True,
            )
            time.sleep(max(0.2, sleep_s))
    code = getpass.getpass(f"Enter fresh 6-digit TOTP for {label}: ").strip()
    if len(code) != 6 or not code.isdigit():
        raise ValueError(f"Invalid TOTP entered for {label}: expected 6 numeric digits.")
    redactor.add(code)
    return code, int(time.time() // 30)


def _create_sdk_client(env: dict[str, str]) -> Any:
    os.environ["NEO_LOG_FILE_ENABLED"] = "false"
    from neo_api_client.logger import setup_logging
    from neo_api_client.neo_api import NeoAPI

    setup_logging(level="CRITICAL", file_enabled=False)
    return NeoAPI(consumer_key=env["NEO_CONSUMER_KEY"], environment="prod", http2=True)


def _authenticate_session(
    client: Any,
    env: dict[str, str],
    redactor: SecretRedactor,
    *,
    label: str,
    avoid_window: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Perform 2FA login and return ``(non_secret_meta, totp_window)``."""
    totp, window = _generate_totp(env, redactor, label=label, avoid_window=avoid_window)
    login_resp = client.totp_login(
        mobile_number=env["NEO_MOBILE_NUMBER"],
        ucc=env["NEO_UCC"],
        totp=totp,
    )
    if not isinstance(login_resp, dict) or login_resp.get("error") is True or "Error" in login_resp:
        detail = redactor.redact(str(login_resp))
        raise RuntimeError(f"{label} totp_login failed: {detail}")

    validate_resp = client.totp_validate(mpin=env["NEO_MPIN"])
    if (
        not isinstance(validate_resp, dict)
        or validate_resp.get("error") is True
        or "Error" in validate_resp
    ):
        detail = redactor.redact(str(validate_resp))
        raise RuntimeError(f"{label} totp_validate failed: {detail}")

    v_data = validate_resp.get("data") if isinstance(validate_resp, dict) else None
    if isinstance(v_data, dict):
        tok = str(v_data.get("token") or "").strip()
        sid = str(v_data.get("sid") or "").strip()
        redactor.add(tok)
        redactor.add(sid)
        meta = {
            "data_center": str(v_data.get("dataCenter") or "n/a"),
            "has_token": bool(tok),
            "has_sid": bool(sid),
        }
    else:
        meta = {"data_center": "n/a", "has_token": False, "has_sid": False}
    return meta, window


def _check_rest_quote(client: Any, redactor: SecretRedactor) -> dict[str, Any]:
    """Check read-only REST quote call (note: token-only tier in SDK 3.0.13)."""
    t0 = time.monotonic()
    try:
        raw = client.quotes(
            instrument_tokens=[{"exchange_segment": SPOT_SEGMENT, "instrument_token": SPOT_TOKEN}],
            quote_type="all",
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if isinstance(raw, dict) and (raw.get("error") is True or "Error" in raw):
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "error": redactor.redact(str(raw.get("message") or raw.get("Error") or "error")),
            }
        if isinstance(raw, list):
            rows: Any = raw
        elif isinstance(raw, dict):
            rows = raw.get("data", [])
        else:
            rows = []
        ltp: Any = None
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            ltp = rows[0].get("ltp") or rows[0].get("last_traded_price")
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "row_count": len(rows) if isinstance(rows, list) else 0,
            "ltp": str(ltp) if ltp is not None else None,
            "auth_tier_note": "consumer_key (token-only in kotakneoapi 3.0.13)",
        }
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "error": redactor.redact(f"{type(exc).__name__}: {exc}"),
        }


class _EventLogger:
    def __init__(self, log_path: Path, redactor: SecretRedactor, *, echo: bool = True) -> None:
        self._log_path = log_path
        self._redactor = redactor
        self._echo = echo
        self._lock = threading.Lock()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict[str, Any]] = []

    def emit(self, session: str, event: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp_ist": _now_ist_str(),
            "session": session,
            "event": event,
            **self._redactor.redact_obj(fields),
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.events.append(record)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if self._echo:
                skip_keys = {"timestamp_ist", "session", "event"}
                summary = " ".join(f"{k}={v}" for k, v in record.items() if k not in skip_keys)
                print(
                    f"[{record['timestamp_ist']}] [{session}] {event}"
                    + (f" | {summary}" if summary else ""),
                    flush=True,
                )
        return record


@dataclass
class _WsState:
    ticks: int = 0
    connects: int = 0
    disconnects: int = 0
    unexpected_disconnects: int = 0
    errors: int = 0
    last_error: str | None = None
    last_tick_ist: str | None = None
    expect_close: bool = False
    error_messages: list[str] = field(default_factory=list)


async def _open_and_subscribe_ws(
    client: Any,
    state: _WsState,
    redactor: SecretRedactor,
    emit: Callable[..., Any],
    *,
    session: str,
) -> Any:
    from neo_api_client.websocket.feed import SFeedIndex, WsToken

    ws = client.create_websocket(
        reconnect_delay=3,
        max_reconnect_attempts=5,
        max_connect_retries=2,
        ping_interval=20,
        max_subscriptions=5,
    )

    def _on_connect() -> None:
        state.connects += 1
        emit(session, "ws_connect", connect_count=state.connects)

    def _on_disconnect() -> None:
        state.disconnects += 1
        is_expected = state.expect_close
        if not is_expected:
            state.unexpected_disconnects += 1
        emit(
            session,
            "ws_disconnect",
            expected=is_expected,
            disconnect_count=state.disconnects,
            unexpected_disconnects=state.unexpected_disconnects,
        )

    def _on_error(exc: Exception) -> None:
        state.errors += 1
        msg = redactor.redact(f"{type(exc).__name__}: {exc}")
        state.last_error = msg
        state.error_messages.append(msg)
        emit(session, "ws_error", error=msg, error_count=state.errors)

    def _on_message(msg: Any) -> None:
        if isinstance(msg, SFeedIndex):
            state.ticks += 1
            state.last_tick_ist = _now_ist_str()

    ws.on_connect = _on_connect
    ws.on_disconnect = _on_disconnect
    ws.on_error = _on_error
    ws.on_message = _on_message

    state.expect_close = False
    await ws.connect()
    await ws.subscribe_index([WsToken(SPOT_SEGMENT, SPOT_TOKEN)])
    emit(session, "ws_subscribed", segment=SPOT_SEGMENT, token=SPOT_TOKEN)
    return ws


async def _close_ws_expected(ws: Any, state: _WsState) -> None:
    if ws is None:
        return
    state.expect_close = True
    with contextlib.suppress(Exception):
        await ws.close()


def _emit_stdout_ipc(event: str, redactor: SecretRedactor, **fields: Any) -> None:
    payload = {
        "timestamp_ist": _now_ist_str(),
        "session": "B",
        "event": event,
        **redactor.redact_obj(fields),
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


async def _run_session_b(
    *,
    env_path: Path,
    avoid_window: int | None,
    heartbeat_sec: float,
) -> int:
    env, redactor = _require_credentials(env_path)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _watch_stdin() -> None:
        for line in sys.stdin:
            if line.strip().upper() == "STOP":
                loop.call_soon_threadsafe(stop_event.set)
                return
        loop.call_soon_threadsafe(stop_event.set)

    threading.Thread(target=_watch_stdin, daemon=True).start()

    ws: Any = None
    state = _WsState()
    try:
        _emit_stdout_ipc("b_login_start", redactor, pid=os.getpid())
        client = _create_sdk_client(env)
        meta, _window = _authenticate_session(
            client, env, redactor, label="Session B", avoid_window=avoid_window
        )
        _emit_stdout_ipc("b_login_ok", redactor, pid=os.getpid(), data_center=meta["data_center"])

        def _ipc_emit(_sess: str, ev: str, **kw: Any) -> None:
            _emit_stdout_ipc(f"b_{ev}", redactor, **kw)

        ws = await _open_and_subscribe_ws(client, state, redactor, _ipc_emit, session="B")
        _emit_stdout_ipc(
            "b_connected",
            redactor,
            is_connected=bool(ws.is_connected),
            pid=os.getpid(),
        )

        hb_interval = max(1.0, float(heartbeat_sec))
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=hb_interval)
            except TimeoutError:
                _emit_stdout_ipc(
                    "b_heartbeat",
                    redactor,
                    is_connected=bool(ws.is_connected),
                    ticks=state.ticks,
                    connects=state.connects,
                    disconnects=state.disconnects,
                    unexpected_disconnects=state.unexpected_disconnects,
                    errors=state.errors,
                    last_error=state.last_error,
                )

        _emit_stdout_ipc("b_closing", redactor, ticks=state.ticks)
        await _close_ws_expected(ws, state)
        _emit_stdout_ipc(
            "b_closed",
            redactor,
            ticks=state.ticks,
            unexpected_disconnects=state.unexpected_disconnects,
            errors=state.errors,
        )
        return 0
    except Exception as exc:
        _emit_stdout_ipc("b_fatal", redactor, error=f"{type(exc).__name__}: {exc}")
        await _close_ws_expected(ws, state)
        return 1


def _build_report(
    *,
    log_path: Path,
    report_path: Path,
    watch_seconds: float,
    a_state: _WsState,
    summary: dict[str, Any],
) -> dict[str, Any]:
    proven: list[str] = []
    if summary.get("session_b_login_succeeded"):
        proven.append(
            "Session B logged in via 2FA from a separate OS process using the same credentials."
        )
    else:
        proven.append("Session B 2FA login FAILED while Session A was active.")

    if summary.get("a_stayed_open_when_b_connected") is True:
        proven.append(
            "Session A's WebSocket stayed open immediately after Session B connected "
            "and subscribed."
        )
    elif summary.get("a_stayed_open_when_b_connected") is False:
        proven.append(
            "Session A's WebSocket DISCONNECTED or closed when Session B connected."
        )

    if summary.get("a_reconnected_while_b_open") is True:
        proven.append("Session A reconnected and resubscribed to Nifty 50 while B remained open.")
    elif summary.get("a_reconnected_while_b_open") is False:
        proven.append("Session A FAILED to reconnect while Session B remained open.")

    if summary.get("a_rest_ok_after_b_connected") is True:
        proven.append(
            "Session A's REST quotes call succeeded after B connected "
            "(note: quotes uses consumer_key / token-only tier in kotakneoapi 3.0.13)."
        )
    elif summary.get("a_rest_ok_after_b_connected") is False:
        proven.append("Session A's REST quotes call FAILED after Session B connected.")

    if summary.get("b_stayed_open_during_watch") is True:
        proven.append(
            f"Session B remained connected across the {watch_seconds:.0f}s watch window."
        )
    elif summary.get("b_stayed_open_during_watch") is False:
        proven.append(
            f"Session B experienced disconnect(s) during the {watch_seconds:.0f}s watch window."
        )

    if summary.get("a_stayed_open_after_b_closed") is True:
        proven.append("Session A's WebSocket remained open after Session B closed cleanly.")
    elif summary.get("a_stayed_open_after_b_closed") is False:
        proven.append("Session A's WebSocket was NOT open after Session B closed.")

    if summary.get("a_rest_ok_after_b_closed") is True:
        proven.append("Session A's REST quotes call succeeded after Session B closed.")
    elif summary.get("a_rest_ok_after_b_closed") is False:
        proven.append("Session A's REST quotes call FAILED after Session B closed.")

    if summary.get("a_reconnected_after_b_close") is True:
        proven.append("Session A reconnected cleanly after Session B closed.")
    elif summary.get("a_reconnected_after_b_close") is False:
        proven.append("Session A FAILED to reconnect after Session B closed.")

    market_hours_only = [
        "Continuous live tick delivery and zero silent drops on both sockets simultaneously "
        "(off-hours sockets stay open with 0 ticks, masking silent throttling or stale cutoffs).",
        "Tick-for-tick price/timestamp parity and latency jitter between Session A and B.",
        "Concurrent F&O option depth subscriptions alongside the running EC2 archive collector "
        "(this test only subscribes to 1 index token: Nifty 50).",
        "Mid-session server-side disconnects, rate limits, and auto-reconnect recovery under live "
        "market flow.",
    ]

    return {
        "generated_at_ist": _now_ist_str(),
        "log_path": str(log_path),
        "report_path": str(report_path),
        "watch_seconds": watch_seconds,
        "summary": summary,
        "session_a_counters": {
            "ticks": a_state.ticks,
            "connects": a_state.connects,
            "disconnects": a_state.disconnects,
            "unexpected_disconnects": a_state.unexpected_disconnects,
            "errors": a_state.errors,
            "last_error": a_state.last_error,
        },
        "proven": proven,
        "market_hours_only": market_hours_only,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("\n=== TWO-SESSION TEST REPORT ===", flush=True)
    print(f"Log file   : {report['log_path']}", flush=True)
    print(f"Report JSON: {report['report_path']}", flush=True)
    print("\nSummary flags:", flush=True)
    for k, v in report["summary"].items():
        print(f"  - {k}: {v}", flush=True)
    print("\nProven in this run:", flush=True)
    for item in report["proven"]:
        print(f"  [PROVEN] {item}", flush=True)
    print("\nCan only be verified in market hours:", flush=True)
    for item in report["market_hours_only"]:
        print(f"  [MARKET HOURS] {item}", flush=True)


async def _run_coordinator(
    *,
    env_path: Path,
    log_dir: Path,
    watch_seconds: float,
    check_interval_sec: float,
    reconnect_after_sec: float,
    post_close_watch_sec: float,
    b_connect_timeout_sec: float,
    script_path: Path,
) -> int:
    run_id = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"two_sessions_{run_id}.jsonl"
    report_path = log_dir / f"two_sessions_{run_id}_report.json"

    env, redactor = _require_credentials(env_path)
    logger = _EventLogger(log_path, redactor, echo=True)
    logger.emit(
        "A",
        "test_start",
        watch_seconds=watch_seconds,
        check_interval_sec=check_interval_sec,
        reconnect_after_sec=reconnect_after_sec,
        post_close_watch_sec=post_close_watch_sec,
        spot_token=SPOT_TOKEN,
    )

    a_state = _WsState()
    a_ws: Any = None
    proc: subprocess.Popen[str] | None = None

    b_connected_ev = threading.Event()
    b_exited_ev = threading.Event()
    b_latest: dict[str, Any] = {
        "login_ok": False,
        "connected": False,
        "is_connected": False,
        "ticks": 0,
        "unexpected_disconnects": 0,
        "errors": 0,
        "fatal": None,
        "last_error": None,
    }
    b_lock = threading.Lock()

    summary: dict[str, Any] = {
        "session_b_login_succeeded": False,
        "a_stayed_open_when_b_connected": None,
        "a_unexpected_disconnects_while_b_open": 0,
        "a_reconnected_while_b_open": None,
        "a_rest_ok_after_b_connected": None,
        "b_stayed_open_during_watch": None,
        "a_stayed_open_after_b_closed": None,
        "a_rest_ok_after_b_closed": None,
        "a_reconnected_after_b_close": None,
        "a_ticks_received": 0,
        "b_ticks_received": 0,
    }

    try:
        # Step 1: Session A login + WS subscribe
        client_a = _create_sdk_client(env)
        meta_a, window_a = _authenticate_session(client_a, env, redactor, label="Session A")
        logger.emit("A", "login_ok", data_center=meta_a["data_center"])
        a_ws = await _open_and_subscribe_ws(client_a, a_state, redactor, logger.emit, session="A")
        rest_init = _check_rest_quote(client_a, redactor)
        logger.emit("A", "rest_check_initial", **rest_init)

        # Step 2: Spawn Session B in a separate OS process
        cmd = [
            sys.executable,
            str(script_path),
            "--role",
            "session-b",
            "--env-file",
            str(env_path),
            "--avoid-totp-window",
            str(window_a),
            "--check-interval-sec",
            str(min(check_interval_sec, 15.0)),
        ]
        logger.emit("COORD", "spawning_session_b")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        def _read_b_stdout() -> None:
            assert proc is not None and proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    logger.emit("B", "raw_stdout", text=line[:200])
                    continue
                ev_name = str(ev.get("event", "unknown"))
                extra = {
                    k: v
                    for k, v in ev.items()
                    if k not in {"timestamp_ist", "session", "event"}
                }
                logger.emit("B", ev_name, **extra)
                with b_lock:
                    if ev_name == "b_login_ok":
                        b_latest["login_ok"] = True
                    elif ev_name == "b_connected":
                        b_latest["connected"] = True
                        b_latest["is_connected"] = bool(ev.get("is_connected"))
                        b_connected_ev.set()
                    elif ev_name == "b_heartbeat":
                        b_latest["is_connected"] = bool(ev.get("is_connected"))
                        b_latest["ticks"] = int(ev.get("ticks", 0))
                        b_latest["unexpected_disconnects"] = int(
                            ev.get("unexpected_disconnects", 0)
                        )
                        b_latest["errors"] = int(ev.get("errors", 0))
                        b_latest["last_error"] = ev.get("last_error")
                    elif ev_name == "b_ws_disconnect" and not ev.get("expected"):
                        b_latest["unexpected_disconnects"] += 1
                    elif ev_name == "b_closed":
                        b_latest["ticks"] = int(ev.get("ticks", b_latest["ticks"]))
                        b_latest["is_connected"] = False
                    elif ev_name == "b_fatal":
                        b_latest["fatal"] = ev.get("error")
                        b_connected_ev.set()
            b_exited_ev.set()

        def _read_b_stderr() -> None:
            assert proc is not None and proc.stderr is not None
            for raw_line in proc.stderr:
                line = raw_line.strip()
                if line:
                    logger.emit("B", "stderr", text=line[:300])

        t_out = threading.Thread(target=_read_b_stdout, daemon=True)
        t_err = threading.Thread(target=_read_b_stderr, daemon=True)
        t_out.start()
        t_err.start()

        # Wait for Session B to finish connecting
        deadline_b = time.monotonic() + max(5.0, float(b_connect_timeout_sec))
        while not b_connected_ev.is_set() and time.monotonic() < deadline_b:
            await asyncio.sleep(0.25)

        with b_lock:
            summary["session_b_login_succeeded"] = bool(b_latest["login_ok"])
            b_is_up = bool(b_latest["connected"] and b_latest["fatal"] is None)

        if not b_is_up:
            logger.emit("COORD", "session_b_failed_to_connect", fatal=b_latest["fatal"])

        # Step 3: Immediately check Session A after B connects
        await asyncio.sleep(2.0)
        unexp_before_watch = a_state.unexpected_disconnects
        a_up_post_b = bool(a_ws.is_connected) and (unexp_before_watch == 0)
        summary["a_stayed_open_when_b_connected"] = a_up_post_b
        logger.emit(
            "A",
            "post_b_connect_ws_check",
            is_connected=bool(a_ws.is_connected),
            unexpected_disconnects=unexp_before_watch,
            ticks=a_state.ticks,
        )
        rest_post_b = _check_rest_quote(client_a, redactor)
        summary["a_rest_ok_after_b_connected"] = bool(rest_post_b["ok"])
        logger.emit("A", "rest_check_after_b_connect", **rest_post_b)

        # Step 4: Watch both sessions for watch_seconds (default 600s = 10 min)
        watch_start = time.monotonic()
        watch_end = watch_start + max(0.0, float(watch_seconds))
        reconnect_target = watch_start + min(
            max(0.0, float(reconnect_after_sec)),
            max(0.0, float(watch_seconds) * 0.5),
        )
        reconnect_done = False

        while time.monotonic() < watch_end:
            now = time.monotonic()
            if not reconnect_done and now >= reconnect_target:
                reconnect_done = True
                logger.emit("A", "reconnect_test_while_b_open_start")
                try:
                    await _close_ws_expected(a_ws, a_state)
                    a_ws = await _open_and_subscribe_ws(
                        client_a, a_state, redactor, logger.emit, session="A"
                    )
                    summary["a_reconnected_while_b_open"] = bool(a_ws.is_connected)
                    logger.emit(
                        "A",
                        "reconnect_test_while_b_open_done",
                        ok=bool(a_ws.is_connected),
                    )
                except Exception as exc:
                    summary["a_reconnected_while_b_open"] = False
                    logger.emit(
                        "A",
                        "reconnect_test_while_b_open_failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    a_ws = None

            remaining = max(0.0, watch_end - time.monotonic())
            sleep_dur = min(max(0.5, float(check_interval_sec)), remaining)
            if sleep_dur > 0:
                await asyncio.sleep(sleep_dur)

            rest_hb = _check_rest_quote(client_a, redactor)
            with b_lock:
                b_snap = dict(b_latest)
            logger.emit(
                "COORD",
                "watch_heartbeat",
                elapsed_sec=round(time.monotonic() - watch_start, 1),
                a_is_connected=bool(a_ws.is_connected) if a_ws is not None else False,
                a_ticks=a_state.ticks,
                a_unexp_disconnects=a_state.unexpected_disconnects,
                a_rest_ok=rest_hb["ok"],
                b_is_connected=b_snap["is_connected"],
                b_ticks=b_snap["ticks"],
                b_unexp_disconnects=b_snap["unexpected_disconnects"],
            )

        summary["a_unexpected_disconnects_while_b_open"] = a_state.unexpected_disconnects
        with b_lock:
            if b_is_up:
                summary["b_stayed_open_during_watch"] = (
                    b_latest["unexpected_disconnects"] == 0 and b_latest["fatal"] is None
                )

        # Step 5: Close Session B cleanly and check Session A again
        logger.emit("COORD", "stopping_session_b")
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.write("STOP\n")
                proc.stdin.flush()
        try:
            proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5.0)
        b_exited_ev.wait(timeout=5.0)
        logger.emit("COORD", "session_b_stopped", returncode=proc.returncode)

        if post_close_watch_sec > 0:
            await asyncio.sleep(float(post_close_watch_sec))

        a_open_after_b = bool(a_ws is not None and a_ws.is_connected)
        summary["a_stayed_open_after_b_closed"] = a_open_after_b
        logger.emit(
            "A",
            "post_b_close_ws_check",
            is_connected=a_open_after_b,
            unexpected_disconnects=a_state.unexpected_disconnects,
            ticks=a_state.ticks,
        )
        rest_post_close = _check_rest_quote(client_a, redactor)
        summary["a_rest_ok_after_b_closed"] = bool(rest_post_close["ok"])
        logger.emit("A", "rest_check_after_b_close", **rest_post_close)

        logger.emit("A", "final_reconnect_test_start")
        try:
            await _close_ws_expected(a_ws, a_state)
            a_ws = await _open_and_subscribe_ws(
                client_a, a_state, redactor, logger.emit, session="A"
            )
            summary["a_reconnected_after_b_close"] = bool(a_ws.is_connected)
            logger.emit("A", "final_reconnect_test_done", ok=bool(a_ws.is_connected))
        except Exception as exc:
            summary["a_reconnected_after_b_close"] = False
            logger.emit(
                "A",
                "final_reconnect_test_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            a_ws = None

        summary["a_ticks_received"] = a_state.ticks
        with b_lock:
            summary["b_ticks_received"] = int(b_latest["ticks"])

        report = _build_report(
            log_path=log_path,
            report_path=report_path,
            watch_seconds=watch_seconds,
            a_state=a_state,
            summary=summary,
        )
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(report_path)
        _print_report(report)
        return 0
    finally:
        if proc is not None:
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    if proc.stdin is not None:
                        proc.stdin.write("STOP\n")
                        proc.stdin.flush()
                    proc.wait(timeout=5.0)
                if proc.poll() is None:
                    proc.terminate()
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(Exception):
                        pipe.close()
        await _close_ws_expected(a_ws, a_state)


def main(argv: list[str] | None = None, *, script_path: Path | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Kotak Neo two-session WebSocket & REST test (zero trading APIs)."
    )
    parser.add_argument("--role", choices=("coordinator", "session-b"), default="coordinator")
    parser.add_argument("--env-file", type=Path, default=_default_env_path())
    parser.add_argument("--log-dir", type=Path, default=_default_log_dir())
    parser.add_argument("--watch-seconds", type=float, default=DEFAULT_WATCH_SECONDS)
    parser.add_argument("--check-interval-sec", type=float, default=DEFAULT_CHECK_INTERVAL_SEC)
    parser.add_argument("--reconnect-after-sec", type=float, default=DEFAULT_RECONNECT_AFTER_SEC)
    parser.add_argument("--post-close-watch-sec", type=float, default=DEFAULT_POST_CLOSE_WATCH_SEC)
    parser.add_argument("--b-connect-timeout-sec", type=float, default=90.0)
    parser.add_argument("--avoid-totp-window", type=int, default=None)
    args = parser.parse_args(argv)

    if args.role == "session-b":
        return asyncio.run(
            _run_session_b(
                env_path=args.env_file,
                avoid_window=args.avoid_totp_window,
                heartbeat_sec=args.check_interval_sec,
            )
        )

    resolved_script = (
        script_path
        if script_path is not None
        else Path(__file__).resolve().parents[2] / "scripts" / "test_two_sessions.py"
    )
    return asyncio.run(
        _run_coordinator(
            env_path=args.env_file,
            log_dir=args.log_dir,
            watch_seconds=args.watch_seconds,
            check_interval_sec=args.check_interval_sec,
            reconnect_after_sec=args.reconnect_after_sec,
            post_close_watch_sec=args.post_close_watch_sec,
            b_connect_timeout_sec=args.b_connect_timeout_sec,
            script_path=resolved_script,
        )
    )
