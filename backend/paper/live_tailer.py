"""Low-memory, read-only Kotak v2 collector Parquet-parts tailer (Stage 1: Health & Market Data).

Runs as a separate, lower-priority worker on EC2 alongside the standalone collector:
- Reads ONLY finalized ``parts/part-*.parquet`` files (never ``.tmp``).
- Never opens a second Kotak connection and never writes to the collector directory.
- Persists cursor state (``seen_parts``, ``last_epoch_ms``) in ``LIVE_STATE_DIR`` so restarts
  never re-process rows.
- Handles EOD compaction cleanly: if ``ticks_v2.parquet`` exists and contains unseen rows with
  ``received_epoch_ms > last_epoch_ms``, ingests only those tail rows so the last parts are
  never lost.
- Emits closed 5-minute spot bars strictly AFTER ``bar_close_ist + grace_seconds``, using only
  rows whose ``received_at_ist < bar_close_ist`` (strictly causal).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from pathlib import Path
from typing import Any

import polars as pl

from ml.data_processing.kotak_v2 import CausalSpotSpikeGuard
from ml.data_processing.live_volatility import (
    build_live_volatility_snapshot,
    discover_latest_stage1_har_rv_model,
    load_har_rv_h1_artifact,
)
from ml.data_processing.market_calendar import (
    MarketSessionStatus,
    gap_overlaps_market_session,
    resolve_market_session_status,
)

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_BAR_CLOSE_GRACE_SECONDS = 5.0
DEFAULT_STALE_PART_SECONDS = 30.0
DEFAULT_DEGRADED_PART_SECONDS = 15.0
DEFAULT_MAX_SEEN_PARTS = 10_000
MAX_CLOSED_BARS_HISTORY = 78
MAX_GAPS_TODAY_ITEMS = 50

_NEEDED_COLUMNS: tuple[str, ...] = (
    "schema_version",
    "received_at_ist",
    "received_epoch_ms",
    "is_stale",
    "instrument_kind",
    "trading_symbol",
    "expiry_date",
    "strike_price",
    "option_type",
    "ltp",
    "bid",
    "ask",
    "spread_pts",
    "full_spread_bps",
    "spot_at_tick",
    "forward_price",
    "basis_pts",
    "india_vix_at_tick",
    "volume",
    "open_interest",
    "iv",
    "delta",
    "gamma",
    "vega",
    "theta_per_day",
    "greeks_status",
)


@dataclass(frozen=True)
class LiveTailerConfig:
    """Path and resource-safety configuration for the read-only collector tailer."""

    collector_data_dir: Path
    live_state_dir: Path
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    bar_close_grace_seconds: float = DEFAULT_BAR_CLOSE_GRACE_SECONDS
    stale_part_seconds: float = DEFAULT_STALE_PART_SECONDS
    degraded_part_seconds: float = DEFAULT_DEGRADED_PART_SECONDS
    max_options_snapshot: int = 24
    schema_version: str = "v2"
    har_rv_h1_model_path: Path | None = None

    @classmethod
    def from_env(cls) -> LiveTailerConfig:
        raw_collector = os.environ.get("COLLECTOR_DATA_DIR", "").strip()
        raw_state = os.environ.get("LIVE_STATE_DIR", "").strip()
        raw_har_model = os.environ.get("HAR_RV_H1_MODEL_PATH", "").strip()
        if not raw_collector:
            raw_collector = str(Path.cwd() / "ml" / "collector" / "data")
        if not raw_state:
            raw_state = str(Path.cwd() / "var" / "live_state")
        har_path = Path(raw_har_model) if raw_har_model else discover_latest_stage1_har_rv_model()
        return cls(
            collector_data_dir=Path(raw_collector),
            live_state_dir=Path(raw_state),
            poll_interval_seconds=float(
                os.environ.get("LIVE_POLL_INTERVAL_SECONDS", DEFAULT_POLL_INTERVAL_SECONDS)
            ),
            bar_close_grace_seconds=float(
                os.environ.get("LIVE_BAR_CLOSE_GRACE_SECONDS", DEFAULT_BAR_CLOSE_GRACE_SECONDS)
            ),
            har_rv_h1_model_path=har_path,
        )

    def day_dir(self, trade_date: date) -> Path:
        return (
            self.collector_data_dir
            / "kotak_ticks"
            / f"schema={self.schema_version}"
            / f"date={trade_date.isoformat()}"
        )

    @property
    def state_path(self) -> Path:
        return self.live_state_dir / "tailer_state.json"

    @property
    def health_path(self) -> Path:
        return self.live_state_dir / "live_health.json"

    @property
    def market_path(self) -> Path:
        return self.live_state_dir / "live_market.json"

    @property
    def volatility_path(self) -> Path:
        return self.live_state_dir / "live_volatility.json"

    @property
    def closed_bars_path(self) -> Path:
        return self.live_state_dir / "closed_spot_5m.jsonl"


@dataclass
class _OpenBarBucket:
    bar_start_ist: str
    bar_close_ist: str
    open: float
    high: float
    low: float
    close: float
    tick_count: int = 1
    first_epoch_ms: int = 0
    last_epoch_ms: int = 0


@dataclass
class TailerState:
    """Persisted cursor & rolling snapshot state (stored strictly outside collector dir)."""

    trade_date: str
    seen_parts: list[str] = field(default_factory=list)
    last_epoch_ms: int = 0
    last_part_name: str | None = None
    last_part_mtime_epoch: float | None = None
    total_rows_ingested: int = 0
    stale_rows_ingested: int = 0
    last_bar_close_ist: str | None = None
    emitted_bar_starts: list[str] = field(default_factory=list)
    compacted_fallback_count: int = 0
    last_error: str | None = None
    open_bars: dict[str, dict[str, Any]] = field(default_factory=dict)
    latest_spot: dict[str, Any] | None = None
    latest_future: dict[str, Any] | None = None
    latest_vix: dict[str, Any] | None = None
    latest_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    recent_closed_bars: list[dict[str, Any]] = field(default_factory=list)
    previous_session_trade_date: str | None = None
    previous_session_closed_bars: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "seen_parts": self.seen_parts[-DEFAULT_MAX_SEEN_PARTS:],
            "last_epoch_ms": self.last_epoch_ms,
            "last_part_name": self.last_part_name,
            "last_part_mtime_epoch": self.last_part_mtime_epoch,
            "total_rows_ingested": self.total_rows_ingested,
            "stale_rows_ingested": self.stale_rows_ingested,
            "last_bar_close_ist": self.last_bar_close_ist,
            "emitted_bar_starts": self.emitted_bar_starts[-256:],
            "compacted_fallback_count": self.compacted_fallback_count,
            "last_error": self.last_error,
            "open_bars": self.open_bars,
            "latest_spot": self.latest_spot,
            "latest_future": self.latest_future,
            "latest_vix": self.latest_vix,
            "latest_options": self.latest_options,
            "recent_closed_bars": self.recent_closed_bars[-MAX_CLOSED_BARS_HISTORY:],
            "previous_session_trade_date": self.previous_session_trade_date,
            "previous_session_closed_bars": self.previous_session_closed_bars[
                -MAX_CLOSED_BARS_HISTORY:
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, trade_date: str) -> TailerState:
        if data.get("trade_date") != trade_date:
            prev_bars = list(data.get("recent_closed_bars") or [])
            if prev_bars:
                prev_date = str(data.get("trade_date") or "") or None
            else:
                prev_bars = list(data.get("previous_session_closed_bars") or [])
                prev_date = data.get("previous_session_trade_date")
            return cls(
                trade_date=trade_date,
                previous_session_trade_date=prev_date,
                previous_session_closed_bars=prev_bars[-MAX_CLOSED_BARS_HISTORY:],
            )
        return cls(
            trade_date=trade_date,
            seen_parts=list(data.get("seen_parts") or []),
            last_epoch_ms=int(data.get("last_epoch_ms") or 0),
            last_part_name=data.get("last_part_name"),
            last_part_mtime_epoch=(
                float(data["last_part_mtime_epoch"])
                if data.get("last_part_mtime_epoch") is not None
                else None
            ),
            total_rows_ingested=int(data.get("total_rows_ingested") or 0),
            stale_rows_ingested=int(data.get("stale_rows_ingested") or 0),
            last_bar_close_ist=data.get("last_bar_close_ist"),
            emitted_bar_starts=list(data.get("emitted_bar_starts") or []),
            compacted_fallback_count=int(data.get("compacted_fallback_count") or 0),
            last_error=data.get("last_error"),
            open_bars=dict(data.get("open_bars") or {}),
            latest_spot=data.get("latest_spot"),
            latest_future=data.get("latest_future"),
            latest_vix=data.get("latest_vix"),
            latest_options=dict(data.get("latest_options") or {}),
            recent_closed_bars=list(data.get("recent_closed_bars") or []),
            previous_session_trade_date=data.get("previous_session_trade_date"),
            previous_session_closed_bars=list(data.get("previous_session_closed_bars") or []),
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()


def _floor_5m_ist(dt: datetime) -> datetime:
    naive = dt.replace(tzinfo=None)
    minute = (naive.minute // 5) * 5
    return naive.replace(minute=minute, second=0, microsecond=0)


def _parse_iso_naive(raw: object) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=None)
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            return None
    return None


def _to_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if f == f else None
    return None


def _load_gaps_summary(
    gaps_path: Path,
    *,
    session: MarketSessionStatus,
) -> tuple[int, float, list[dict[str, Any]]]:
    """Return ``(total_in_market_count, total_seconds, last_50_in_market_gaps)``."""
    if not gaps_path.exists():
        return 0, 0.0, []
    in_market: list[dict[str, Any]] = []
    total_ms = 0.0
    for line in gaps_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict):
                continue
            g_start = _parse_iso_naive(obj.get("gap_start_ist"))
            g_end = _parse_iso_naive(obj.get("gap_end_ist"))
            if g_start is not None and g_end is not None:
                if not gap_overlaps_market_session(g_start, g_end, session):
                    continue
            elif not session.open_ist:
                continue
            dur_ms = int(float(obj.get("duration_ms") or 0.0))
            total_ms += dur_ms
            in_market.append(
                {
                    "gap_start_ist": str(obj.get("gap_start_ist") or ""),
                    "gap_end_ist": str(obj.get("gap_end_ist") or ""),
                    "duration_ms": dur_ms,
                    "reason": str(obj.get("reason") or "unknown"),
                }
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return len(in_market), round(total_ms / 1000.0, 3), in_market[-MAX_GAPS_TODAY_ITEMS:]


def _load_quality_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_system_resources(probe_path: Path) -> tuple[float | None, float | None]:
    """Return ``(disk_free_gb, mem_available_mb)`` using stdlib only (no extra deps)."""
    disk_free_gb: float | None = None
    try:
        target = probe_path if probe_path.exists() else Path.cwd()
        usage = shutil.disk_usage(target)
        disk_free_gb = round(usage.free / (1024**3), 2)
    except OSError:
        disk_free_gb = None

    mem_avail_mb: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_avail_mb = round(float(parts[1]) / 1024.0, 1)
                    break
        except (OSError, ValueError):
            mem_avail_mb = None
    return disk_free_gb, mem_avail_mb


def _scan_parquet_pruned(
    path: Path,
    *,
    min_epoch_ms_exclusive: int | None = None,
) -> pl.DataFrame:
    """Read a Parquet file lazily with column pruning and streaming engine."""
    lf = pl.scan_parquet(str(path))
    available = set(lf.collect_schema().names())
    selected = [c for c in _NEEDED_COLUMNS if c in available]
    if not selected:
        return pl.DataFrame()
    lf = lf.select(selected)
    if min_epoch_ms_exclusive is not None and "received_epoch_ms" in available:
        lf = lf.filter(pl.col("received_epoch_ms") > min_epoch_ms_exclusive)
    return lf.collect(engine="streaming")


class LivePartsTailer:
    """Incremental, restart-safe tailer for Kotak v2 flushed Parquet parts."""

    def __init__(self, config: LiveTailerConfig) -> None:
        self.config = config
        self._spot_guards: dict[str, CausalSpotSpikeGuard] = {}

    def load_state(self, trade_date: date) -> TailerState:
        td_str = trade_date.isoformat()
        state: TailerState | None = None
        if self.config.state_path.exists():
            try:
                raw = json.loads(self.config.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    state = TailerState.from_dict(raw, trade_date=td_str)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not parse tailer state (%s); starting fresh cursor.", exc)
        if state is None:
            state = TailerState(trade_date=td_str)

        # Cross-day / fresh-cursor hygiene: prune prior IST dates so overnight gaps never
        # inherit yesterday's 15:29:59 median and guard memory stays bounded O(1).
        for stale_key in [k for k in self._spot_guards if k != td_str]:
            del self._spot_guards[stale_key]
        if state.total_rows_ingested == 0 and not state.open_bars:
            self._spot_guards.pop(td_str, None)
        return state

    def _ingest_frame(
        self,
        df: pl.DataFrame,
        state: TailerState,
        *,
        source_name: str,
    ) -> int:
        if df.is_empty():
            return 0
        if "schema_version" in df.columns:
            df = df.filter(pl.col("schema_version") == self.config.schema_version)
        if df.is_empty():
            return 0

        if "received_epoch_ms" in df.columns:
            df = df.sort("received_epoch_ms")

        rows = df.to_dicts()
        accepted = 0
        for row in rows:
            raw_ep = row.get("received_epoch_ms")
            ep_ms = int(raw_ep) if isinstance(raw_ep, (int, float)) else 0
            # Strict idempotency on compacted fallback and out-of-order duplicates.
            if ep_ms > 0 and ep_ms < state.last_epoch_ms and source_name == "ticks_v2.parquet":
                continue

            accepted += 1
            is_stale = bool(row.get("is_stale") or False)
            if is_stale:
                state.stale_rows_ingested += 1
            if ep_ms > state.last_epoch_ms:
                state.last_epoch_ms = ep_ms

            kind = str(row.get("instrument_kind") or "").upper()
            ts = _parse_iso_naive(row.get("received_at_ist"))
            ts_str = ts.isoformat() if ts is not None else None
            ltp = _to_float(row.get("ltp"))

            if kind == "SPOT" and not is_stale and ltp is not None and ltp > 0.0 and ts is not None:
                # Hard-clip SPOT to CM continuous market hours (<15:30:00) so post-close index
                # settlement sweeps (15:31-15:40) never poison live spot or 5m RV bars.
                t_of_day = ts.time()
                if dt_time(9, 15, 0) <= t_of_day < dt_time(15, 30, 0):
                    guard = self._spot_guards.setdefault(state.trade_date, CausalSpotSpikeGuard())
                    confirmed = guard.step(
                        ts.timestamp(),
                        ltp,
                        (ts, ts_str, ep_ms, ltp),
                    )
                    for c_ts, c_ts_str, c_ep_ms, c_ltp in confirmed:
                        state.latest_spot = {
                            "ltp": c_ltp,
                            "received_at_ist": c_ts_str,
                            "received_epoch_ms": c_ep_ms,
                        }
                        b_start = _floor_5m_ist(c_ts)
                        b_close = b_start + timedelta(minutes=5)
                        b_key = b_start.isoformat()
                        if b_key not in state.emitted_bar_starts:
                            existing = state.open_bars.get(b_key)
                            if existing is None:
                                bucket = _OpenBarBucket(
                                    bar_start_ist=b_key,
                                    bar_close_ist=b_close.isoformat(),
                                    open=c_ltp,
                                    high=c_ltp,
                                    low=c_ltp,
                                    close=c_ltp,
                                    tick_count=1,
                                    first_epoch_ms=c_ep_ms,
                                    last_epoch_ms=c_ep_ms,
                                )
                                state.open_bars[b_key] = bucket.__dict__
                            else:
                                existing["high"] = max(float(existing["high"]), c_ltp)
                                existing["low"] = min(float(existing["low"]), c_ltp)
                                existing["close"] = c_ltp
                                existing["tick_count"] = int(existing["tick_count"]) + 1
                                existing["last_epoch_ms"] = max(
                                    int(existing["last_epoch_ms"]), c_ep_ms
                                )
            elif kind == "VIX" and not is_stale and ltp is not None and ltp > 0.0:
                state.latest_vix = {
                    "ltp": ltp,
                    "received_at_ist": ts_str,
                    "received_epoch_ms": ep_ms,
                }
            elif kind == "FUTURE" and not is_stale:
                state.latest_future = {
                    "trading_symbol": row.get("trading_symbol"),
                    "ltp": ltp,
                    "bid": _to_float(row.get("bid")),
                    "ask": _to_float(row.get("ask")),
                    "spread_pts": _to_float(row.get("spread_pts")),
                    "basis_pts": _to_float(row.get("basis_pts")),
                    "volume": row.get("volume"),
                    "open_interest": row.get("open_interest"),
                    "received_at_ist": ts_str,
                    "received_epoch_ms": ep_ms,
                }
            elif kind == "OPTION" and not is_stale:
                sym = str(row.get("trading_symbol") or "")
                if sym:
                    exp_val = row.get("expiry_date")
                    state.latest_options[sym] = {
                        "trading_symbol": sym,
                        "expiry_date": exp_val.isoformat()
                        if exp_val is not None and hasattr(exp_val, "isoformat")
                        else (str(exp_val) if exp_val is not None else None),
                        "strike_price": _to_float(row.get("strike_price")),
                        "option_type": row.get("option_type"),
                        "ltp": ltp,
                        "bid": _to_float(row.get("bid")),
                        "ask": _to_float(row.get("ask")),
                        "spread_pts": _to_float(row.get("spread_pts")),
                        "full_spread_bps": _to_float(row.get("full_spread_bps")),
                        "volume": row.get("volume"),
                        "open_interest": row.get("open_interest"),
                        "iv": _to_float(row.get("iv")),
                        "delta": _to_float(row.get("delta")),
                        "gamma": _to_float(row.get("gamma")),
                        "vega": _to_float(row.get("vega")),
                        "theta_per_day": _to_float(row.get("theta_per_day")),
                        "greeks_status": row.get("greeks_status"),
                        "received_at_ist": ts_str,
                        "received_epoch_ms": ep_ms,
                    }

        state.total_rows_ingested += accepted
        return accepted

    def _flush_closed_bars(self, state: TailerState, now_ist: datetime) -> list[dict[str, Any]]:
        """Close and emit 5m spot bars strictly AFTER ``bar_close_ist + grace_seconds``."""
        watermark = now_ist.replace(tzinfo=None)
        if state.latest_spot and state.latest_spot.get("received_at_ist"):
            latest_ts = _parse_iso_naive(state.latest_spot["received_at_ist"])
            if latest_ts is not None and latest_ts > watermark:
                watermark = latest_ts

        grace = timedelta(seconds=self.config.bar_close_grace_seconds)
        emitted: list[dict[str, Any]] = []
        for b_key in sorted(list(state.open_bars.keys())):
            bucket = state.open_bars[b_key]
            bar_close = _parse_iso_naive(bucket.get("bar_close_ist"))
            if bar_close is None:
                continue
            if watermark >= bar_close + grace:
                record = {
                    "trade_date": state.trade_date,
                    "bar_start_ist": bucket["bar_start_ist"],
                    "bar_close_ist": bucket["bar_close_ist"],
                    "open": float(bucket["open"]),
                    "high": float(bucket["high"]),
                    "low": float(bucket["low"]),
                    "close": float(bucket["close"]),
                    "tick_count": int(bucket["tick_count"]),
                    "emitted_at_ist": now_ist.replace(tzinfo=None).isoformat(),
                }
                emitted.append(record)
                state.emitted_bar_starts.append(b_key)
                state.last_bar_close_ist = bucket["bar_close_ist"]
                del state.open_bars[b_key]

        if emitted:
            _append_jsonl(self.config.closed_bars_path, emitted)
            state.recent_closed_bars.extend(emitted)
        return emitted

    def _select_nearest_options(self, state: TailerState) -> list[dict[str, Any]]:
        spot = _to_float((state.latest_spot or {}).get("ltp"))
        items = list(state.latest_options.values())
        if spot is not None and spot > 0.0:
            items.sort(
                key=lambda r: (
                    str(r.get("expiry_date") or "9999-12-31"),
                    abs((_to_float(r.get("strike_price")) or spot) - spot),
                    str(r.get("option_type") or ""),
                )
            )
        else:
            items.sort(key=lambda r: str(r.get("trading_symbol") or ""))
        return items[: self.config.max_options_snapshot]

    def poll_once(
        self,
        *,
        now_ist: datetime | None = None,
        now_epoch: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one lightweight read-only poll cycle and persist state/health/market JSONs."""
        cur_ist = now_ist or datetime.now(IST).replace(tzinfo=None)
        cur_epoch = now_epoch if now_epoch is not None else time.time()
        trade_date = cur_ist.date()
        state = self.load_state(trade_date)

        day_dir = self.config.day_dir(trade_date)
        parts_dir = day_dir / "parts"
        compacted_path = day_dir / "ticks_v2.parquet"
        seen_set = set(state.seen_parts)
        new_rows = 0
        compacted_fallback_used = False
        state.last_error = None

        # 1. Ingest any new finalized part-*.parquet files (strictly skip .tmp).
        finalized_parts: list[Path] = []
        if parts_dir.exists():
            finalized_parts = sorted(
                p
                for p in parts_dir.glob("part-*.parquet")
                if p.is_file() and not p.name.endswith(".tmp")
            )
        unseen_parts = [p for p in finalized_parts if p.name not in seen_set]
        for part in unseen_parts:
            try:
                df = _scan_parquet_pruned(part)
                new_rows += self._ingest_frame(df, state, source_name=part.name)
                state.seen_parts.append(part.name)
                seen_set.add(part.name)
                state.last_part_name = part.name
                state.last_part_mtime_epoch = part.stat().st_mtime
            except Exception as exc:
                state.last_error = f"part_read_failed:{part.name}:{exc}"
                logger.warning("Skipping unreadable part %s: %s", part.name, exc)
                break

        # 2. EOD compaction fallback: if ticks_v2.parquet exists and has rows beyond cursor
        #    (e.g. parts/ rotated or final chunk compacted), ingest strictly unseen tail rows.
        if compacted_path.exists():
            try:
                comp_mtime = compacted_path.stat().st_mtime
                needs_fallback = (
                    state.last_part_mtime_epoch is None or comp_mtime > state.last_part_mtime_epoch
                )
                if needs_fallback:
                    min_epoch = state.last_epoch_ms if state.last_epoch_ms > 0 else None
                    df_tail = _scan_parquet_pruned(
                        compacted_path,
                        min_epoch_ms_exclusive=min_epoch,
                    )
                    if not df_tail.is_empty():
                        added = self._ingest_frame(
                            df_tail, state, source_name="ticks_v2.parquet"
                        )
                        if added > 0:
                            new_rows += added
                            compacted_fallback_used = True
                            state.compacted_fallback_count += 1
                            state.last_part_name = compacted_path.name
                            state.last_part_mtime_epoch = comp_mtime
            except Exception as exc:
                state.last_error = f"compacted_read_failed:{exc}"
                logger.warning("Skipping unreadable compacted file %s: %s", compacted_path, exc)

        # 3. Emit strictly closed 5-minute spot bars.
        emitted_bars = self._flush_closed_bars(state, cur_ist)

        # 4. Build health & market snapshots.
        td_iso = state.trade_date
        has_exp_today = any(
            str(o.get("expiry_date") or "") == td_iso for o in state.latest_options.values()
        )
        session = resolve_market_session_status(
            cur_ist,
            is_expiry_day_override=True if has_exp_today else None,
        )
        gaps_count, gaps_seconds, gaps_recent = _load_gaps_summary(
            day_dir / "gaps.jsonl",
            session=session,
        )
        q_report = _load_quality_report(day_dir / "quality_report.json")
        disk_free_gb, mem_avail_mb = _read_system_resources(self.config.collector_data_dir)

        last_part_age_s: float | None = None
        if state.last_part_mtime_epoch is not None:
            last_part_age_s = round(max(0.0, cur_epoch - state.last_part_mtime_epoch), 2)

        flush_lag_ms: int | None = None
        if state.last_epoch_ms > 0:
            flush_lag_ms = max(0, int(cur_epoch * 1000) - state.last_epoch_ms)

        stale_rate = (
            round(state.stale_rows_ingested / state.total_rows_ingested, 6)
            if state.total_rows_ingested > 0
            else 0.0
        )

        if state.total_rows_ingested == 0:
            health_status = "no_data"
        elif last_part_age_s is not None and last_part_age_s > self.config.stale_part_seconds:
            health_status = "stale"
        elif (
            state.last_error is not None
            or (last_part_age_s is not None and last_part_age_s > self.config.degraded_part_seconds)
            or stale_rate > 0.05
        ):
            health_status = "degraded"
        else:
            health_status = "healthy"

        updated_iso = cur_ist.replace(tzinfo=None).isoformat()
        options_snap = self._select_nearest_options(state)
        har_artifact, har_reason = load_har_rv_h1_artifact(self.config.har_rv_h1_model_path)
        vol_payload = build_live_volatility_snapshot(
            updated_at_ist=updated_iso,
            trade_date=state.trade_date,
            closed_spot_bars=state.recent_closed_bars,
            options_snapshot=options_snap,
            spot_ltp=_to_float((state.latest_spot or {}).get("ltp")),
            india_vix_level=_to_float((state.latest_vix or {}).get("ltp")),
            basis_pts=_to_float((state.latest_future or {}).get("basis_pts")),
            artifact=har_artifact,
            artifact_reason=har_reason,
        )
        effective_model_status = str(vol_payload["model_status"])

        health_payload: dict[str, Any] = {
            "status": health_status,
            "updated_at_ist": updated_iso,
            "trade_date": state.trade_date,
            "collector_data_dir": str(self.config.collector_data_dir),
            "day_dir_exists": day_dir.exists(),
            "parts_seen_count": len(state.seen_parts),
            "last_part_name": state.last_part_name,
            "last_part_age_seconds": last_part_age_s,
            "flush_lag_ms": flush_lag_ms,
            "rows_ingested": state.total_rows_ingested,
            "new_rows_last_poll": new_rows,
            "stale_rows": state.stale_rows_ingested,
            "stale_rate": stale_rate,
            "market_is_open": session.is_open,
            "market_session_label": session.label,
            "market_is_expiry_day": session.is_expiry_day,
            "market_open_ist": session.open_ist,
            "market_close_ist": session.close_ist,
            "gaps_today_count": gaps_count,
            "gaps_today_seconds": gaps_seconds,
            "gaps_today": gaps_recent,
            "quality_report_status": q_report.get("status") if q_report else None,
            "quality_report": q_report,
            "compacted_fallback_used": compacted_fallback_used,
            "compacted_fallback_count": state.compacted_fallback_count,
            "last_bar_close_ist": state.last_bar_close_ist,
            "bars_emitted_last_poll": len(emitted_bars),
            "disk_free_gb": disk_free_gb,
            "mem_available_mb": mem_avail_mb,
            "model_status": effective_model_status,
            "last_error": state.last_error,
        }

        shown_bars: list[dict[str, Any]] = []
        bars_session_label = "NONE"
        bars_trade_date: str | None = None
        if state.recent_closed_bars:
            shown_bars = state.recent_closed_bars[-MAX_CLOSED_BARS_HISTORY:]
            bars_session_label = "CURRENT_SESSION"
            bars_trade_date = state.trade_date
        elif state.previous_session_closed_bars:
            shown_bars = state.previous_session_closed_bars[-MAX_CLOSED_BARS_HISTORY:]
            bars_session_label = "PREVIOUS_SESSION"
            bars_trade_date = state.previous_session_trade_date

        market_payload: dict[str, Any] = {
            "updated_at_ist": updated_iso,
            "trade_date": state.trade_date,
            "last_epoch_ms": state.last_epoch_ms,
            "spot": state.latest_spot,
            "future": state.latest_future,
            "vix": state.latest_vix,
            "basis_pts": (state.latest_future or {}).get("basis_pts"),
            "bars_closed_count": len(state.emitted_bar_starts),
            "last_bar_close_ist": state.last_bar_close_ist,
            "closed_bars_session_label": bars_session_label,
            "closed_bars_trade_date": bars_trade_date,
            "closed_spot_5m": shown_bars,
            "options_snapshot": options_snap,
            "model_status": effective_model_status,
        }

        _atomic_write_json(self.config.state_path, state.to_dict())
        _atomic_write_json(self.config.health_path, health_payload)
        _atomic_write_json(self.config.market_path, market_payload)
        _atomic_write_json(self.config.volatility_path, vol_payload)
        return health_payload, market_payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for EC2 read-only tailer worker (run with ``nice -n 10``)."""
    parser = argparse.ArgumentParser(description="Read-only Kotak v2 collector Parquet tailer.")
    parser.add_argument("--collector-data-dir", type=Path, default=None)
    parser.add_argument("--live-state-dir", type=Path, default=None)
    parser.add_argument("--poll-interval", type=float, default=None)
    parser.add_argument("--har-rv-h1-model-path", type=Path, default=None)
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    base = LiveTailerConfig.from_env()
    cfg = LiveTailerConfig(
        collector_data_dir=args.collector_data_dir or base.collector_data_dir,
        live_state_dir=args.live_state_dir or base.live_state_dir,
        poll_interval_seconds=args.poll_interval or base.poll_interval_seconds,
        bar_close_grace_seconds=base.bar_close_grace_seconds,
        har_rv_h1_model_path=args.har_rv_h1_model_path or base.har_rv_h1_model_path,
    )
    tailer = LivePartsTailer(cfg)
    if args.once:
        health, _ = tailer.poll_once()
        logger.info("Poll complete: status=%s rows=%d", health["status"], health["rows_ingested"])
        return 0

    logger.info(
        "Starting read-only tailer: collector_data_dir=%s live_state_dir=%s interval=%.1fs",
        cfg.collector_data_dir,
        cfg.live_state_dir,
        cfg.poll_interval_seconds,
    )
    try:
        while True:
            tailer.poll_once()
            time.sleep(cfg.poll_interval_seconds)
    except KeyboardInterrupt:
        logger.info("Tailer stopped cleanly.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
