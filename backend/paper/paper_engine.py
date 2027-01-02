"""Single-position paper execution engine with fixed exits, noise gates, and restart safety.

Strictly paper-mode simulation only: contains zero real-broker order execution paths.
Reuses verified intraday option cost schedules from ``ml.data_processing.intraday_v2_dataset``
and computes BOTH ``Rs 0`` base and ``Rs 20/order`` stress brokerage on every closed trade.

Key design guarantees (Build Prompt v3, Part A Step 2):
  - Max 1 open position at a time across CE and PE combined.
  - Tick-by-tick fixed exit evaluation (+30% target, -12% stop, 30m max hold, 15:10 IST).
  - Causal anti-noise / anti-sweep entry gates: configurable scan interval (60s or 300s),
    ``N``-bar confirmation persistence, max spread cap (bps), EV margin above zero,
    post-exit and post-stop cooldowns, and feed-health gate.
  - Feed loss while holding marks the position ``degraded_feed``; on recovery, exits at
    the first valid bid and logs exact recovery exit delay in milliseconds.
  - Atomic JSON state persistence across restarts so open positions, daily trade counts,
    daily P&L, and loss limits can never be silently reset on a same-day restart.
"""

from __future__ import annotations

import hashlib
import json
import signal
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, Literal

from ml.data_processing.intraday_v2_dataset import (
    DEFAULT_INTRADAY_COSTS_YAML,
    IntradayOptionCostSchedule,
    compute_round_trip_option_costs,
    load_intraday_cost_schedules,
    resolve_intraday_cost_schedule,
)
from ml.data_processing.intraday_v3_features import score_zero_ml_confluence

OptionType = Literal["CE", "PE"]
ExitMode = Literal["fixed", "dynamic_trailing"]
ApiFlowExitMode = Literal["none", "ce_pe_turn_flip", "ofi_neg_2m", "ce_pe_or_ofi_flip"]
ExitReason = Literal[
    "TARGET",
    "STOP",
    "TRAILING_STOP",
    "API_CE_PE_TURN_FLIP",
    "API_OFI_NEG_2M",
    "TIMEOUT",
    "SESSION_CUTOFF",
    "DEGRADED_FEED_RECOVERY",
    "DEGRADED_TIMEOUT_EXIT",
    "SAFETY_SHUTDOWN",
    "BACKEND_ERROR_EXIT",
]


@dataclass(frozen=True, slots=True)
class PaperEngineConfig:
    """Configuration for single-position paper trading & noise-filtered 1m/5m entry."""

    state_dir: Path
    # Fixed & dynamic lot-value exit rules
    exit_mode: ExitMode = "fixed"
    target_pct: float = 0.30
    stop_pct: float = 0.12
    api_flow_exit_mode: ApiFlowExitMode = "none"
    api_ofi_exit_threshold: float = -0.02
    api_ofi_confirm_scans: int = 2
    trailing_activate_pct: float = 0.25
    trailing_drawdown_pct: float = 0.06
    trailing_min_lock_pct: float = 0.16
    trailing_cap_target_pct: float | None = None
    max_hold_minutes: int = 30
    session_exit_cutoff_ist: str = "15:10"
    first_entry_time_ist: str = "09:45"
    last_entry_cutoff_ist: str = "14:40"
    # Entry cadence & anti-noise / anti-sweep gates
    scan_interval_sec: int = 60
    confirmation_bars: int = 2
    min_ev_inr: float = 0.0
    max_spread_bps: float | None = 50.0
    post_exit_cooldown_sec: int = 120
    post_stop_cooldown_sec: int = 300
    # Persisted hard daily limits
    daily_max_trades: int = 5
    daily_max_loss_base_inr: float = 1500.0
    # Feed watchdog & backend safety shutdown
    feed_silence_timeout_sec: float = 15.0
    max_degraded_hold_sec: float = 120.0
    # Cost schedule path (verified 0.03553% NSE txn + IPFT, dual Rs 0 / Rs 20)
    costs_yaml_path: Path = DEFAULT_INTRADAY_COSTS_YAML


@dataclass(frozen=True, slots=True)
class EntryCandidate:
    """Causal entry evaluation snapshot produced at a closed 1m or 5m scan."""

    timestamp_ist: datetime
    trade_date: date
    trading_symbol: str
    option_type: OptionType
    expiry_date: date
    strike_price: float
    lot_size: int
    bid: float
    ask: float
    expected_ev_base_inr: float
    expected_ev_stress_inr: float | None = None
    model_id: str | None = None
    prediction_id: str | None = None
    is_stale: bool = False
    book_pressure: float | None = None
    ofi_purity: float | None = None
    ce_minus_pe_turnover_imb: float | None = None


@dataclass(frozen=True, slots=True)
class OptionQuoteTick:
    """Executable option quote tick used for tick-by-tick exit evaluation."""

    timestamp_ist: datetime
    trading_symbol: str
    bid: float
    ask: float
    is_stale: bool = False


@dataclass
class OpenPaperPosition:
    """Persisted active paper position (strictly at most 1 open at a time)."""

    position_id: str
    trade_date: str
    trading_symbol: str
    option_type: OptionType
    expiry_date: str
    strike_price: float
    lot_size: int
    entry_time_ist: str
    entry_ask: float
    target_bid: float
    stop_bid: float
    max_exit_time_ist: str
    expected_ev_base_inr: float
    model_id: str | None = None
    prediction_id: str | None = None
    degraded_feed: bool = False
    degraded_since_ist: str | None = None
    peak_bid: float | None = None
    current_bid: float | None = None
    current_lot_value_inr: float | None = None
    peak_lot_value_inr: float | None = None
    dynamic_stop_bid: float | None = None
    pending_api_exit_reason: ExitReason | None = None
    api_ofi_reversal_streak: int = 0
    api_last_flow_scan_ist: str | None = None


@dataclass(frozen=True, slots=True)
class PaperStrategyPreset:
    """Named confluence + exit strategy profile for controlled benchmark evaluation."""

    name: str
    entry_rule: Literal["rule_a", "rule_b", "rule_c"]
    exit_mode: ExitMode = "fixed"
    stop_pct: float = 0.12
    target_pct: float = 0.30
    api_flow_exit_mode: ApiFlowExitMode = "none"
    min_oi_vol_conviction: float = 0.0
    description: str = ""


PAPER_STRATEGY_PRESETS: dict[str, PaperStrategyPreset] = {
    "rule_a": PaperStrategyPreset(
        name="rule_a",
        entry_rule="rule_a",
        api_flow_exit_mode="none",
        description="Zero-ML momentum + OFI purity + book pressure + low decay; -12%/+30%.",
    ),
    "rule_b": PaperStrategyPreset(
        name="rule_b",
        entry_rule="rule_b",
        api_flow_exit_mode="none",
        description="Rule A + OI conviction + turnover candidate pool; -12%/+30%.",
    ),
    "rule_b_1": PaperStrategyPreset(
        name="rule_b_1",
        entry_rule="rule_b",
        api_flow_exit_mode="ce_pe_or_ofi_flip",
        description="Rule B + -12% floor + ce_pe_turn_flip or ofi_neg_2m API flow exit.",
    ),
    "rule_b_2": PaperStrategyPreset(
        name="rule_b_2",
        entry_rule="rule_b",
        api_flow_exit_mode="ce_pe_turn_flip",
        description="Rule B + -12% floor + ce_pe_turn_flip API flow exit.",
    ),
    "rule_b_3": PaperStrategyPreset(
        name="rule_b_3",
        entry_rule="rule_b",
        api_flow_exit_mode="ofi_neg_2m",
        description="Rule B + -12% floor + ofi_neg_2m (2-scan reversed OFI) API flow exit.",
    ),
    "rule_c": PaperStrategyPreset(
        name="rule_c",
        entry_rule="rule_c",
        api_flow_exit_mode="none",
        description="Frozen Zero-ML shadow benchmark (Rule B + CE/PE turnover imb); -12%/+30%.",
    ),
    "rule_c_1": PaperStrategyPreset(
        name="rule_c_1",
        entry_rule="rule_c",
        api_flow_exit_mode="ce_pe_or_ofi_flip",
        description="Rule C + -12% floor + ce_pe_turn_flip or ofi_neg_2m API flow exit.",
    ),
    "rule_c_2": PaperStrategyPreset(
        name="rule_c_2",
        entry_rule="rule_c",
        api_flow_exit_mode="ce_pe_turn_flip",
        description="Rule C + -12% floor + ce_pe_turn_flip API flow exit.",
    ),
    "rule_c_3": PaperStrategyPreset(
        name="rule_c_3",
        entry_rule="rule_c",
        api_flow_exit_mode="ofi_neg_2m",
        description="Rule C + -12% floor + ofi_neg_2m (2-scan reversed OFI) API flow exit.",
    ),
    "rule_c_4": PaperStrategyPreset(
        name="rule_c_4",
        entry_rule="rule_c",
        api_flow_exit_mode="none",
        min_oi_vol_conviction=0.01,
        description="Rule C with >=1% OI/volume conviction filter (drops churn); -12%/+30%.",
    ),
    "rule_c_5": PaperStrategyPreset(
        name="rule_c_5",
        entry_rule="rule_c",
        api_flow_exit_mode="ce_pe_turn_flip",
        min_oi_vol_conviction=0.01,
        description="Rule C + >=1% OI conviction + -12% floor + ce_pe_turn_flip API flow exit.",
    ),
    "rule_c_6": PaperStrategyPreset(
        name="rule_c_6",
        entry_rule="rule_c",
        api_flow_exit_mode="ce_pe_or_ofi_flip",
        min_oi_vol_conviction=0.01,
        description="Rule C + >=1% OI conviction + -12% floor + ce_pe_or_ofi_flip API exit.",
    ),
}

_STRATEGY_PRESET_ALIASES: dict[str, str] = {
    "rule_c_conv": "rule_c_4",
}


def resolve_strategy_preset(preset_name: str) -> PaperStrategyPreset:
    """Resolve a canonical preset or documented alias (e.g. ``rule_c_conv`` -> ``rule_c_4``)."""
    raw_key = preset_name.strip().lower()
    key = _STRATEGY_PRESET_ALIASES.get(raw_key, raw_key)
    if key not in PAPER_STRATEGY_PRESETS:
        raise ValueError(
            f"Unknown strategy preset {preset_name!r}; expected one of "
            f"{sorted(list(PAPER_STRATEGY_PRESETS) + list(_STRATEGY_PRESET_ALIASES))}."
        )
    return PAPER_STRATEGY_PRESETS[key]


def score_strategy_preset(preset_name: str, row: dict[str, Any]) -> float:
    """Score one causal feature row under a named ``PAPER_STRATEGY_PRESETS`` profile."""
    preset = resolve_strategy_preset(preset_name)
    return score_zero_ml_confluence(
        row,
        rule=preset.entry_rule,
        min_oi_vol_conviction=preset.min_oi_vol_conviction,
    )


def build_preset_engine_config(
    preset_name: str,
    *,
    state_dir: Path,
    daily_max_trades: int = 5,
    daily_max_loss_base_inr: float = 1500.0,
) -> PaperEngineConfig:
    """Construct a ``PaperEngineConfig`` from ``PAPER_STRATEGY_PRESETS``."""
    preset = resolve_strategy_preset(preset_name)
    return PaperEngineConfig(
        state_dir=state_dir,
        exit_mode=preset.exit_mode,
        target_pct=preset.target_pct,
        stop_pct=preset.stop_pct,
        api_flow_exit_mode=preset.api_flow_exit_mode,
        daily_max_trades=daily_max_trades,
        daily_max_loss_base_inr=daily_max_loss_base_inr,
    )


def compute_dynamic_exit_levels(
    *,
    entry_ask: float,
    initial_stop_bid: float,
    current_bid: float,
    prev_peak_bid: float | None,
    lot_size: int,
    trailing_activate_pct: float,
    trailing_drawdown_pct: float,
    trailing_min_lock_pct: float,
) -> dict[str, float]:
    """Recalculate active stop floor and lot values from current/peak executable bid."""
    peak_bid = max(current_bid, prev_peak_bid if prev_peak_bid is not None else current_bid)
    peak_ret = (peak_bid - entry_ask) / entry_ask if entry_ask > 0.0 else 0.0
    if peak_ret >= trailing_activate_pct:
        locked_floor = entry_ask * (1.0 + trailing_min_lock_pct)
        trail_floor = peak_bid * (1.0 - max(0.0, trailing_drawdown_pct))
        dynamic_stop = max(initial_stop_bid, locked_floor, trail_floor)
    else:
        dynamic_stop = initial_stop_bid
    return {
        "current_bid": round(current_bid, 4),
        "peak_bid": round(peak_bid, 4),
        "current_lot_value_inr": round(current_bid * float(lot_size), 2),
        "peak_lot_value_inr": round(peak_bid * float(lot_size), 2),
        "dynamic_stop_bid": round(dynamic_stop, 4),
    }


@dataclass
class PaperEngineState:
    """Durable state persisted atomically to disk across restarts."""

    trade_date: str | None = None
    open_position: dict[str, Any] | None = None
    daily_trade_count: int = 0
    daily_realized_pnl_base_inr: float = 0.0
    daily_realized_pnl_stress_inr: float = 0.0
    cooldown_until_ist: str | None = None
    consecutive_signal_count: int = 0
    last_signal_symbol: str | None = None
    last_scan_time_ist: str | None = None
    closed_trades_count: int = 0
    feed_healthy: bool = True
    last_tick_time_ist: str | None = None
    last_valid_bid: float | None = None
    last_valid_bid_symbol: str | None = None
    safe_shutdown: bool = False
    shutdown_reason: str | None = None


def _parse_hhmm(hhmm: str) -> time:
    hh, mm = hhmm.strip().split(":")
    return time(hour=int(hh), minute=int(mm))


def _spread_bps(bid: float, ask: float) -> float | None:
    if not (isfinite(bid) and isfinite(ask) and bid > 0.0 and ask >= bid):
        return None
    mid = 0.5 * (bid + ask)
    return ((ask - bid) / mid) * 10_000.0 if mid > 0.0 else None


def _make_position_id(trade_date: date, trading_symbol: str, entry_ts: datetime) -> str:
    raw = f"{trade_date.isoformat()}|{trading_symbol}|{entry_ts.isoformat()}"
    return f"paper_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


class PaperOrderEngine:
    """Strictly single-position, restart-safe paper execution engine."""

    def __init__(
        self,
        config: PaperEngineConfig,
        *,
        schedules: list[IntradayOptionCostSchedule] | None = None,
        persist_on_tick: bool = True,
    ) -> None:
        self.config = config
        self.persist_on_tick = persist_on_tick
        self._schedules = (
            schedules
            if schedules is not None
            else load_intraday_cost_schedules(config.costs_yaml_path)
        )
        self._state_path = config.state_dir / "paper_engine_state.json"
        self._trades_path = config.state_dir / "paper_trades.jsonl"
        self._events_path = config.state_dir / "paper_events.jsonl"
        self.state = self._load_state()

    def _load_state(self) -> PaperEngineState:
        if not self._state_path.exists():
            return PaperEngineState()
        raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        return PaperEngineState(
            trade_date=raw.get("trade_date"),
            open_position=raw.get("open_position"),
            daily_trade_count=int(raw.get("daily_trade_count", 0)),
            daily_realized_pnl_base_inr=float(raw.get("daily_realized_pnl_base_inr", 0.0)),
            daily_realized_pnl_stress_inr=float(raw.get("daily_realized_pnl_stress_inr", 0.0)),
            cooldown_until_ist=raw.get("cooldown_until_ist"),
            consecutive_signal_count=int(raw.get("consecutive_signal_count", 0)),
            last_signal_symbol=raw.get("last_signal_symbol"),
            last_scan_time_ist=raw.get("last_scan_time_ist"),
            closed_trades_count=int(raw.get("closed_trades_count", 0)),
            feed_healthy=bool(raw.get("feed_healthy", True)),
            last_tick_time_ist=raw.get("last_tick_time_ist"),
            last_valid_bid=(
                float(raw["last_valid_bid"]) if raw.get("last_valid_bid") is not None else None
            ),
            last_valid_bid_symbol=raw.get("last_valid_bid_symbol"),
            safe_shutdown=bool(raw.get("safe_shutdown", False)),
            shutdown_reason=raw.get("shutdown_reason"),
        )

    def _save_state(self) -> None:
        _atomic_write_json(self._state_path, asdict(self.state))

    def _roll_day_if_needed(self, trade_date: date) -> None:
        iso = trade_date.isoformat()
        if self.state.trade_date == iso:
            return
        # Never wipe an unresolved open position automatically; reset daily counters only.
        self.state.trade_date = iso
        self.state.daily_trade_count = 0
        self.state.daily_realized_pnl_base_inr = 0.0
        self.state.daily_realized_pnl_stress_inr = 0.0
        self.state.cooldown_until_ist = None
        self.state.consecutive_signal_count = 0
        self.state.last_signal_symbol = None
        self.state.last_scan_time_ist = None
        self._save_state()

    def _reset_confirmation(self) -> None:
        self.state.consecutive_signal_count = 0
        self.state.last_signal_symbol = None

    def mark_feed_lost(self, now_ist: datetime, reason: str = "feed_lost") -> None:
        """Mark feed unhealthy; if a position is open, flag it degraded for recovery exit."""
        self.state.feed_healthy = False
        self._reset_confirmation()
        if self.state.open_position is not None and not self.state.open_position["degraded_feed"]:
            self.state.open_position["degraded_feed"] = True
            self.state.open_position["degraded_since_ist"] = now_ist.isoformat()
            _append_jsonl(
                self._events_path,
                {
                    "event": "POSITION_MARKED_DEGRADED",
                    "timestamp_ist": now_ist.isoformat(),
                    "position_id": self.state.open_position["position_id"],
                    "reason": reason,
                },
            )
        self._save_state()

    def mark_feed_recovered(self, now_ist: datetime, reason: str = "feed_recovered") -> None:
        """Mark feed healthy again; degraded open position exits on the next valid bid tick."""
        self.state.feed_healthy = True
        self._reset_confirmation()
        _append_jsonl(
            self._events_path,
            {
                "event": "FEED_RECOVERED",
                "timestamp_ist": now_ist.isoformat(),
                "has_degraded_position": bool(
                    self.state.open_position and self.state.open_position.get("degraded_feed")
                ),
                "reason": reason,
            },
        )
        self._save_state()

    @property
    def has_open_position(self) -> bool:
        return self.state.open_position is not None

    def check_feed_heartbeat(self, now_ist: datetime) -> dict[str, Any] | None:
        """Auto-detect silent broker disconnects and force safety exit if silence persists."""
        if self.state.safe_shutdown:
            return None
        if self.state.last_tick_time_ist is None:
            return None
        last_dt = datetime.fromisoformat(self.state.last_tick_time_ist)
        silence_sec = max(0.0, (now_ist - last_dt).total_seconds())
        if silence_sec >= self.config.feed_silence_timeout_sec and self.state.feed_healthy:
            self.mark_feed_lost(now_ist, reason=f"tick_silence:{silence_sec:.1f}s")

        pos = self.state.open_position
        if pos is not None and pos.get("degraded_feed") and pos.get("degraded_since_ist"):
            deg_dt = datetime.fromisoformat(str(pos["degraded_since_ist"]))
            deg_sec = max(0.0, (now_ist - deg_dt).total_seconds())
            if deg_sec >= self.config.max_degraded_hold_sec:
                return self.shutdown_and_flatten(
                    now_ist,
                    reason=f"degraded_timeout:{deg_sec:.1f}s",
                    exit_reason="DEGRADED_TIMEOUT_EXIT",
                )
        return None

    def shutdown_and_flatten(
        self,
        now_ist: datetime,
        *,
        reason: str = "safety_shutdown",
        exit_reason: ExitReason = "SAFETY_SHUTDOWN",
    ) -> dict[str, Any] | None:
        """Exit any open paper position using last valid bid (or 0.0) and halt entries."""
        self.state.safe_shutdown = True
        self.state.shutdown_reason = reason
        self.state.feed_healthy = False
        self._reset_confirmation()
        _append_jsonl(
            self._events_path,
            {
                "event": "SAFETY_SHUTDOWN",
                "timestamp_ist": now_ist.isoformat(),
                "reason": reason,
                "had_open_position": self.state.open_position is not None,
            },
        )
        pos = self.state.open_position
        if pos is None:
            self._save_state()
            return None
        if (
            self.state.last_valid_bid is not None
            and self.state.last_valid_bid > 0.0
            and self.state.last_valid_bid_symbol == pos["trading_symbol"]
        ):
            exit_bid = float(self.state.last_valid_bid)
            quote_src = "LAST_VALID_BID_ON_SHUTDOWN"
        else:
            exit_bid = 0.0
            quote_src = "WORST_CASE_ZERO_ON_SHUTDOWN"
        return self._close_position(
            exit_time_ist=now_ist,
            exit_bid=exit_bid,
            exit_reason=exit_reason,
            exit_quote_source=quote_src,
        )

    def recover_on_startup(self, now_ist: datetime) -> dict[str, Any] | None:
        """Crash-recovery guard: never leave an orphaned open position unattended."""
        pos = self.state.open_position
        if pos is None:
            return None
        td = date.fromisoformat(pos["trade_date"])
        sess_cutoff_dt = datetime.combine(td, _parse_hhmm(self.config.session_exit_cutoff_ist))
        if now_ist.date() > td or now_ist >= sess_cutoff_dt:
            return self.shutdown_and_flatten(
                now_ist,
                reason="startup_recovery_past_cutoff",
                exit_reason="SAFETY_SHUTDOWN",
            )
        # Same-day restart before cutoff: mark degraded so first valid recovered bid exits.
        self.mark_feed_lost(now_ist, reason="startup_recovery_after_restart")
        return None

    def reset_safe_shutdown(self, now_ist: datetime, reason: str = "operator_reset") -> None:
        """Explicitly clear ``safe_shutdown`` after verifying feed and backend health."""
        self.state.safe_shutdown = False
        self.state.shutdown_reason = None
        _append_jsonl(
            self._events_path,
            {
                "event": "SAFE_SHUTDOWN_RESET",
                "timestamp_ist": now_ist.isoformat(),
                "reason": reason,
            },
        )
        self._save_state()

    def _close_position(
        self,
        *,
        exit_time_ist: datetime,
        exit_bid: float,
        exit_reason: ExitReason,
        exit_quote_source: str = "LIVE_BID",
    ) -> dict[str, Any]:
        assert self.state.open_position is not None
        pos = self.state.open_position
        td = date.fromisoformat(pos["trade_date"])
        entry_dt = datetime.fromisoformat(pos["entry_time_ist"])
        entry_ask = float(pos["entry_ask"])
        lot_size = int(pos["lot_size"])
        schedule = resolve_intraday_cost_schedule(self._schedules, td)
        costs = compute_round_trip_option_costs(
            entry_ask=entry_ask,
            exit_bid=exit_bid,
            lot_size=lot_size,
            schedule=schedule,
        )
        gross_pnl = (exit_bid - entry_ask) * float(lot_size)
        net_base = gross_pnl - costs["costs_base_inr"]
        net_stress = gross_pnl - costs["costs_stress_inr"]

        recovery_delay_ms: float | None = None
        if pos.get("degraded_since_ist"):
            deg_dt = datetime.fromisoformat(str(pos["degraded_since_ist"]))
            recovery_delay_ms = round((exit_time_ist - deg_dt).total_seconds() * 1000.0, 2)

        trade_record: dict[str, Any] = {
            "position_id": pos["position_id"],
            "trade_date": pos["trade_date"],
            "trading_symbol": pos["trading_symbol"],
            "option_type": pos["option_type"],
            "expiry_date": pos["expiry_date"],
            "strike_price": pos["strike_price"],
            "lot_size": lot_size,
            "entry_time_ist": pos["entry_time_ist"],
            "exit_time_ist": exit_time_ist.isoformat(),
            "hold_sec": round((exit_time_ist - entry_dt).total_seconds(), 3),
            "entry_ask": entry_ask,
            "exit_bid": exit_bid,
            "peak_bid": pos.get("peak_bid"),
            "peak_lot_value_inr": pos.get("peak_lot_value_inr"),
            "dynamic_stop_bid": pos.get("dynamic_stop_bid"),
            "exit_reason": exit_reason,
            "exit_quote_source": exit_quote_source,
            "degraded_feed": bool(pos.get("degraded_feed", False)),
            "degraded_since_ist": pos.get("degraded_since_ist"),
            "recovery_exit_delay_ms": recovery_delay_ms,
            "gross_pnl_inr": round(gross_pnl, 2),
            "cost_schedule_version": schedule.version,
            "costs_base_inr": round(costs["costs_base_inr"], 2),
            "costs_stress_inr": round(costs["costs_stress_inr"], 2),
            "net_pnl_base_inr": round(net_base, 2),
            "net_pnl_stress_inr": round(net_stress, 2),
            "model_id": pos.get("model_id"),
            "prediction_id": pos.get("prediction_id"),
        }
        _append_jsonl(self._trades_path, trade_record)

        self.state.open_position = None
        self.state.daily_realized_pnl_base_inr = round(
            self.state.daily_realized_pnl_base_inr + net_base, 2
        )
        self.state.daily_realized_pnl_stress_inr = round(
            self.state.daily_realized_pnl_stress_inr + net_stress, 2
        )
        self.state.closed_trades_count += 1
        self._reset_confirmation()

        cooldown_sec = (
            self.config.post_stop_cooldown_sec
            if (
                exit_reason == "STOP"
                or (exit_reason == "TRAILING_STOP" and net_base < 0.0)
                or (
                    exit_reason in ("API_CE_PE_TURN_FLIP", "API_OFI_NEG_2M")
                    and net_base < 0.0
                )
            )
            else self.config.post_exit_cooldown_sec
        )
        if cooldown_sec > 0:
            self.state.cooldown_until_ist = (
                exit_time_ist + timedelta(seconds=cooldown_sec)
            ).isoformat()
        self._save_state()
        return trade_record

    def on_quote_tick(self, tick: OptionQuoteTick) -> dict[str, Any] | None:
        """Evaluate fixed or dynamic current-lot-value exits tick-by-tick for open position."""
        pos = self.state.open_position
        is_valid_tick = not tick.is_stale and isfinite(tick.bid) and tick.bid > 0.0
        is_held_symbol = pos is not None and tick.trading_symbol == pos["trading_symbol"]

        if is_valid_tick:
            self.state.last_tick_time_ist = tick.timestamp_ist.isoformat()
            self.state.last_valid_bid = float(tick.bid)
            self.state.last_valid_bid_symbol = tick.trading_symbol
            if is_held_symbol and pos is not None:
                dyn = compute_dynamic_exit_levels(
                    entry_ask=float(pos["entry_ask"]),
                    initial_stop_bid=float(pos["stop_bid"]),
                    current_bid=float(tick.bid),
                    prev_peak_bid=(
                        float(pos["peak_bid"]) if pos.get("peak_bid") is not None else None
                    ),
                    lot_size=int(pos["lot_size"]),
                    trailing_activate_pct=self.config.trailing_activate_pct,
                    trailing_drawdown_pct=self.config.trailing_drawdown_pct,
                    trailing_min_lock_pct=self.config.trailing_min_lock_pct,
                )
                pos.update(dyn)
            # Persist latest valid bid & peak lot value while holding for crash recovery.
            if self.persist_on_tick and is_held_symbol:
                self._save_state()

        if pos is None or not is_held_symbol or not is_valid_tick:
            return None

        # Priority 1: If feed was lost while holding, exit on the first valid bid after recovery.
        if pos.get("degraded_feed") and self.state.feed_healthy:
            return self._close_position(
                exit_time_ist=tick.timestamp_ist,
                exit_bid=tick.bid,
                exit_reason="DEGRADED_FEED_RECOVERY",
                exit_quote_source="RECOVERY_BID",
            )

        # Priority 2: Armed live API order-flow reversal exit (keeps -12% hard floor).
        pending_api_reason = pos.get("pending_api_exit_reason")
        if pending_api_reason in ("API_CE_PE_TURN_FLIP", "API_OFI_NEG_2M"):
            return self._close_position(
                exit_time_ist=tick.timestamp_ist,
                exit_bid=tick.bid,
                exit_reason=pending_api_reason,
            )

        td = date.fromisoformat(pos["trade_date"])
        sess_cutoff_dt = datetime.combine(td, _parse_hhmm(self.config.session_exit_cutoff_ist))
        max_exit_dt = datetime.fromisoformat(pos["max_exit_time_ist"])

        exit_reason: ExitReason | None = None
        if self.config.exit_mode == "dynamic_trailing":
            init_stop = float(pos["stop_bid"])
            dyn_stop = float(pos.get("dynamic_stop_bid") or init_stop)
            cap_pct = self.config.trailing_cap_target_pct
            if cap_pct is not None and tick.bid >= float(pos["entry_ask"]) * (1.0 + cap_pct):
                exit_reason = "TARGET"
            elif tick.bid <= dyn_stop:
                exit_reason = "TRAILING_STOP" if dyn_stop > init_stop else "STOP"
            elif tick.timestamp_ist >= sess_cutoff_dt:
                exit_reason = "SESSION_CUTOFF"
            elif tick.timestamp_ist >= max_exit_dt:
                exit_reason = "TIMEOUT"
        else:
            if tick.bid >= float(pos["target_bid"]):
                exit_reason = "TARGET"
            elif tick.bid <= float(pos["stop_bid"]):
                exit_reason = "STOP"
            elif tick.timestamp_ist >= sess_cutoff_dt:
                exit_reason = "SESSION_CUTOFF"
            elif tick.timestamp_ist >= max_exit_dt:
                exit_reason = "TIMEOUT"

        if exit_reason is None:
            return None
        return self._close_position(
            exit_time_ist=tick.timestamp_ist,
            exit_bid=tick.bid,
            exit_reason=exit_reason,
        )

    def _log_skip(self, candidate: EntryCandidate, reason: str) -> dict[str, Any]:
        ev = {
            "event": "ENTRY_SKIPPED",
            "timestamp_ist": candidate.timestamp_ist.isoformat(),
            "trading_symbol": candidate.trading_symbol,
            "option_type": candidate.option_type,
            "reason": reason,
            "expected_ev_base_inr": candidate.expected_ev_base_inr,
            "consecutive_signal_count": self.state.consecutive_signal_count,
        }
        _append_jsonl(self._events_path, ev)
        return {"action": "SKIP", "reason": reason, "position": None}

    def evaluate_entry(self, candidate: EntryCandidate | None, now_ist: datetime) -> dict[str, Any]:
        """Evaluate a closed 1m/5m entry scan with single-position lock & noise gates."""
        self._roll_day_if_needed(now_ist.date())

        if self.state.safe_shutdown:
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "safe_shutdown_active", "position": None}

        if self.state.open_position is not None:
            self._reset_confirmation()
            self._save_state()
            return {"action": "HOLD", "reason": "position_already_open", "position": None}

        if not self.state.feed_healthy:
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "feed_unhealthy", "position": None}

        if self.state.daily_trade_count >= self.config.daily_max_trades:
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "daily_max_trades_reached", "position": None}

        if self.state.daily_realized_pnl_base_inr <= -abs(self.config.daily_max_loss_base_inr):
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "daily_max_loss_reached", "position": None}

        if self.state.cooldown_until_ist is not None:
            cd_dt = datetime.fromisoformat(self.state.cooldown_until_ist)
            if now_ist < cd_dt:
                self._reset_confirmation()
                self._save_state()
                return {"action": "SKIP", "reason": "cooldown_active", "position": None}
            self.state.cooldown_until_ist = None

        first_entry_dt = datetime.combine(
            now_ist.date(), _parse_hhmm(self.config.first_entry_time_ist)
        )
        if now_ist < first_entry_dt:
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "before_first_entry_time", "position": None}

        last_entry_dt = datetime.combine(
            now_ist.date(), _parse_hhmm(self.config.last_entry_cutoff_ist)
        )
        if now_ist >= last_entry_dt:
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "past_last_entry_cutoff", "position": None}

        if candidate is None:
            self._reset_confirmation()
            self._save_state()
            return {"action": "SKIP", "reason": "no_candidate", "position": None}

        if candidate.is_stale or not isfinite(candidate.ask) or candidate.ask <= 0.0:
            self._reset_confirmation()
            self._save_state()
            return self._log_skip(candidate, "stale_or_invalid_quote")

        sp_bps = _spread_bps(candidate.bid, candidate.ask)
        if sp_bps is None:
            self._reset_confirmation()
            self._save_state()
            return self._log_skip(candidate, "invalid_bid_ask")
        if self.config.max_spread_bps is not None and sp_bps > self.config.max_spread_bps:
            self._reset_confirmation()
            self._save_state()
            return self._log_skip(candidate, f"spread_too_wide:{sp_bps:.1f}bps")

        if candidate.expected_ev_base_inr <= self.config.min_ev_inr:
            self._reset_confirmation()
            self._save_state()
            return self._log_skip(candidate, "ev_below_margin")

        # N-bar confirmation persistence on the same contract (anti-spike noise filter).
        if self.state.last_signal_symbol == candidate.trading_symbol:
            self.state.consecutive_signal_count += 1
        else:
            self.state.last_signal_symbol = candidate.trading_symbol
            self.state.consecutive_signal_count = 1
        self.state.last_scan_time_ist = candidate.timestamp_ist.isoformat()

        need = max(1, self.config.confirmation_bars)
        if self.state.consecutive_signal_count < need:
            self._save_state()
            return self._log_skip(
                candidate,
                f"awaiting_confirmation:{self.state.consecutive_signal_count}/{need}",
            )

        # Open single paper position at executable ask.
        sess_cutoff_dt = datetime.combine(
            candidate.trade_date, _parse_hhmm(self.config.session_exit_cutoff_ist)
        )
        max_exit_dt = min(
            sess_cutoff_dt,
            candidate.timestamp_ist + timedelta(minutes=self.config.max_hold_minutes),
        )
        init_stop = float(candidate.ask) * (1.0 - self.config.stop_pct)
        init_bid = float(candidate.bid)
        pos = OpenPaperPosition(
            position_id=_make_position_id(
                candidate.trade_date, candidate.trading_symbol, candidate.timestamp_ist
            ),
            trade_date=candidate.trade_date.isoformat(),
            trading_symbol=candidate.trading_symbol,
            option_type=candidate.option_type,
            expiry_date=candidate.expiry_date.isoformat(),
            strike_price=float(candidate.strike_price),
            lot_size=int(candidate.lot_size),
            entry_time_ist=candidate.timestamp_ist.isoformat(),
            entry_ask=float(candidate.ask),
            target_bid=float(candidate.ask) * (1.0 + self.config.target_pct),
            stop_bid=init_stop,
            max_exit_time_ist=max_exit_dt.isoformat(),
            expected_ev_base_inr=float(candidate.expected_ev_base_inr),
            model_id=candidate.model_id,
            prediction_id=candidate.prediction_id,
            peak_bid=init_bid,
            current_bid=init_bid,
            current_lot_value_inr=round(init_bid * float(candidate.lot_size), 2),
            peak_lot_value_inr=round(init_bid * float(candidate.lot_size), 2),
            dynamic_stop_bid=round(init_stop, 4),
        )
        self.state.open_position = asdict(pos)
        self.state.daily_trade_count += 1
        self.state.last_valid_bid = None
        self.state.last_valid_bid_symbol = None
        self.state.last_tick_time_ist = candidate.timestamp_ist.isoformat()
        self._reset_confirmation()
        self._save_state()
        _append_jsonl(
            self._events_path,
            {
                "event": "ENTRY_OPENED",
                "timestamp_ist": candidate.timestamp_ist.isoformat(),
                "position_id": pos.position_id,
                "trading_symbol": pos.trading_symbol,
                "option_type": pos.option_type,
                "entry_ask": pos.entry_ask,
                "target_bid": round(pos.target_bid, 4),
                "stop_bid": round(pos.stop_bid, 4),
                "expected_ev_base_inr": pos.expected_ev_base_inr,
                "spread_bps": round(sp_bps, 2),
            },
        )
        return {"action": "ENTER", "reason": "confirmed", "position": asdict(pos)}


    def update_open_position_flow(
        self,
        *,
        scan_time_ist: datetime,
        trading_symbol: str,
        book_pressure: float | None = None,
        ofi_purity: float | None = None,
        ce_minus_pe_turnover_imb: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate causal live API flow reversal for the currently held option position."""
        mode = self.config.api_flow_exit_mode
        pos = self.state.open_position
        if mode == "none" or pos is None or str(pos["trading_symbol"]) != trading_symbol:
            return {"armed": False, "reason": "not_applicable"}

        entry_dt = datetime.fromisoformat(str(pos["entry_time_ist"]))
        scan_iso = scan_time_ist.isoformat()
        if scan_time_ist <= entry_dt or pos.get("api_last_flow_scan_ist") == scan_iso:
            return {"armed": bool(pos.get("pending_api_exit_reason")), "reason": "stale_scan"}

        pos["api_last_flow_scan_ist"] = scan_iso
        if pos.get("pending_api_exit_reason") is not None:
            return {
                "armed": True,
                "reason": str(pos["pending_api_exit_reason"]),
            }

        sgn = 1.0 if str(pos["option_type"]).upper() == "CE" else -1.0
        armed_reason: ExitReason | None = None

        if mode in ("ce_pe_turn_flip", "ce_pe_or_ofi_flip"):
            bp_neg = (
                book_pressure is not None
                and isfinite(book_pressure)
                and float(book_pressure) < 0.0
            )
            turn_flip = (
                ce_minus_pe_turnover_imb is not None
                and isfinite(ce_minus_pe_turnover_imb)
                and (sgn * float(ce_minus_pe_turnover_imb)) < 0.0
            )
            if bp_neg and turn_flip:
                armed_reason = "API_CE_PE_TURN_FLIP"

        if armed_reason is None and mode in ("ofi_neg_2m", "ce_pe_or_ofi_flip"):
            if (
                ofi_purity is not None
                and isfinite(ofi_purity)
                and float(ofi_purity) < self.config.api_ofi_exit_threshold
            ):
                streak = int(pos.get("api_ofi_reversal_streak") or 0) + 1
            else:
                streak = 0
            pos["api_ofi_reversal_streak"] = streak
            if streak >= max(1, self.config.api_ofi_confirm_scans):
                armed_reason = "API_OFI_NEG_2M"

        if armed_reason is not None:
            pos["pending_api_exit_reason"] = armed_reason
            _append_jsonl(
                self._events_path,
                {
                    "event": "API_FLOW_EXIT_ARMED",
                    "timestamp_ist": scan_iso,
                    "position_id": pos["position_id"],
                    "trading_symbol": trading_symbol,
                    "exit_reason": armed_reason,
                    "book_pressure": book_pressure,
                    "ofi_purity": ofi_purity,
                    "ce_minus_pe_turnover_imb": ce_minus_pe_turnover_imb,
                },
            )
        self._save_state()
        return {"armed": armed_reason is not None, "reason": armed_reason or "hold"}

    def evaluate_scan(
        self,
        candidates: Sequence[EntryCandidate],
        now_ist: datetime,
    ) -> dict[str, Any]:
        """Evaluate one closed scan bar: update held API flow state, then evaluate best entry."""
        pos = self.state.open_position
        if pos is not None and self.config.api_flow_exit_mode != "none":
            held_sym = str(pos["trading_symbol"])
            for cand in candidates:
                if cand.trading_symbol == held_sym:
                    self.update_open_position_flow(
                        scan_time_ist=cand.timestamp_ist,
                        trading_symbol=cand.trading_symbol,
                        book_pressure=cand.book_pressure,
                        ofi_purity=cand.ofi_purity,
                        ce_minus_pe_turnover_imb=cand.ce_minus_pe_turnover_imb,
                    )
                    break
        best = _pick_best_candidate(candidates)
        return self.evaluate_entry(best, now_ist)


def _pick_best_candidate(candidates: Sequence[EntryCandidate]) -> EntryCandidate | None:
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda c: (
            c.expected_ev_base_inr,
            -(_spread_bps(c.bid, c.ask) or 1e9),
            c.trading_symbol,
        ),
    )


def select_best_candidate_per_scan(
    candidates: Sequence[EntryCandidate],
) -> list[EntryCandidate]:
    """Return at most one highest-EV candidate per scan timestamp (sorted chronologically)."""
    grouped: dict[datetime, list[EntryCandidate]] = {}
    for cand in candidates:
        grouped.setdefault(cand.timestamp_ist, []).append(cand)
    out: list[EntryCandidate] = []
    for ts in sorted(grouped):
        best = _pick_best_candidate(grouped[ts])
        if best is not None:
            out.append(best)
    return out


def simulate_sequential_paper_trades(
    *,
    candidates: Sequence[EntryCandidate],
    ticks: Sequence[OptionQuoteTick],
    config: PaperEngineConfig,
) -> list[dict[str, Any]]:
    """Replay candidates + quote ticks through the exact live 1-position engine."""
    engine = PaperOrderEngine(config, persist_on_tick=False)
    closed: list[dict[str, Any]] = []
    tick_idx = 0
    ticks_sorted = sorted(ticks, key=lambda t: t.timestamp_ist)
    grouped: dict[datetime, list[EntryCandidate]] = {}
    for cand in candidates:
        grouped.setdefault(cand.timestamp_ist, []).append(cand)

    for ts in sorted(grouped):
        while (
            tick_idx < len(ticks_sorted)
            and ticks_sorted[tick_idx].timestamp_ist <= ts
        ):
            res = engine.on_quote_tick(ticks_sorted[tick_idx])
            if res is not None:
                closed.append(res)
            tick_idx += 1
        engine.evaluate_scan(grouped[ts], ts)

    while tick_idx < len(ticks_sorted):
        res = engine.on_quote_tick(ticks_sorted[tick_idx])
        if res is not None:
            closed.append(res)
        tick_idx += 1
    return closed


def install_safety_shutdown_handlers(
    engine: PaperOrderEngine,
    *,
    now_fn: Any = None,
) -> None:
    """Register SIGTERM/SIGINT handlers to flatten any open paper position & halt cleanly."""

    def _handler(signum: int, _frame: Any) -> None:
        ts = now_fn() if callable(now_fn) else datetime.now()
        engine.shutdown_and_flatten(
            ts,
            reason=f"signal_{signum}",
            exit_reason="SAFETY_SHUTDOWN",
        )
        raise SystemExit(0)

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handler)
