"""Feed health gate blocking new entries during disconnects, gaps, stale bursts, or warmup."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FeedHealthConfig:
    """Thresholds controlling when new paper entries are permitted after recovery."""

    silence_gap_seconds: float = 10.0
    max_stale_rate_window: float = 0.25
    stale_window_size: int = 20
    warmup_fresh_ticks_required: int = 10
    warmup_rolling_features_required: int = 1


@dataclass(frozen=True, slots=True)
class FeedHealthSnapshot:
    """Current point-in-time feed health state exposed to the paper engine."""

    entries_allowed: bool
    degraded: bool
    reason: str
    fresh_ticks_since_recovery: int
    rolling_features_ready: bool
    stale_rate_window: float
    disconnect_count: int
    gap_count: int
    last_tick_epoch_ms: int


class FeedHealthGate:
    """Blocks new entries whenever data or rolling features are unhealthy/warming up."""

    def __init__(self, config: FeedHealthConfig | None = None) -> None:
        self.config = config or FeedHealthConfig()
        self._stale_window: deque[bool] = deque(maxlen=self.config.stale_window_size)
        self._degraded: bool = True
        self._degraded_reason: str = "startup_warmup"
        self._fresh_since_recovery: int = 0
        self._rolling_features_ready: bool = False
        self._disconnect_count: int = 0
        self._gap_count: int = 0
        self._last_tick_epoch_ms: int = 0

    def set_rolling_features_ready(self, ready: bool) -> None:
        self._rolling_features_ready = ready

    def mark_disconnected(self, reason: str = "ws_disconnect") -> None:
        self._disconnect_count += 1
        self._degraded = True
        self._degraded_reason = f"disconnected:{reason}"
        self._fresh_since_recovery = 0
        self._rolling_features_ready = False

    def mark_gap(self, reason: str = "tick_silence") -> None:
        self._gap_count += 1
        self._degraded = True
        self._degraded_reason = f"gap:{reason}"
        self._fresh_since_recovery = 0
        self._rolling_features_ready = False

    def record_tick(self, *, received_epoch_ms: int, is_stale: bool) -> FeedHealthSnapshot:
        """Update health state from one arriving tick (including silence-gap check)."""
        if self._last_tick_epoch_ms > 0:
            gap_s = (received_epoch_ms - self._last_tick_epoch_ms) / 1000.0
            if gap_s > self.config.silence_gap_seconds:
                self.mark_gap(f"silence_{gap_s:.1f}s")
        self._last_tick_epoch_ms = max(self._last_tick_epoch_ms, received_epoch_ms)

        self._stale_window.append(is_stale)
        stale_rate = (
            sum(1 for flag in self._stale_window if flag) / len(self._stale_window)
            if self._stale_window
            else 0.0
        )

        if is_stale:
            self._fresh_since_recovery = 0
            if (
                len(self._stale_window) >= min(5, self.config.stale_window_size)
                and stale_rate > self.config.max_stale_rate_window
            ):
                self._degraded = True
                self._degraded_reason = f"stale_burst:{stale_rate:.2f}"
        else:
            self._fresh_since_recovery += 1
            if (
                self._degraded
                and self._fresh_since_recovery >= self.config.warmup_fresh_ticks_required
                and stale_rate <= self.config.max_stale_rate_window
            ):
                self._degraded = False
                self._degraded_reason = "ok"

        return self.snapshot()

    def snapshot(self) -> FeedHealthSnapshot:
        stale_rate = (
            sum(1 for flag in self._stale_window if flag) / len(self._stale_window)
            if self._stale_window
            else 0.0
        )
        if self._degraded:
            allowed = False
            reason = self._degraded_reason
        elif not self._rolling_features_ready:
            allowed = False
            reason = "rolling_features_warming_up"
        else:
            allowed = True
            reason = "ok"
        return FeedHealthSnapshot(
            entries_allowed=allowed,
            degraded=self._degraded,
            reason=reason,
            fresh_ticks_since_recovery=self._fresh_since_recovery,
            rolling_features_ready=self._rolling_features_ready,
            stale_rate_window=round(stale_rate, 4),
            disconnect_count=self._disconnect_count,
            gap_count=self._gap_count,
            last_tick_epoch_ms=self._last_tick_epoch_ms,
        )
