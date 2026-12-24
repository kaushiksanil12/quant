"""Step 4: Cost-aware EV decision gate (with 2x spread stress test) and
strictly paper-mode intraday sequential order state machine.

Enforces:
  - Capital: ₹10,000, strictly 1 lot (65 qty), long-only.
  - Max premium: <= ₹140 per unit.
  - Max trades / day: 2 sequential trades.
  - Daily max loss kill-switch: -₹500 (-5% of capital).
  - Session window: 09:30-14:45 IST entries, 15:10 IST hard exit.
  - Spread filter: skip if (ask - bid) > 0.50 pts or > 1% of mid.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from backend.paper.intraday.costs import (
    NIFTY_LOT_SIZE,
    compute_option_round_trip_cost,
)


class PaperState(StrEnum):
    IDLE = "IDLE"
    OPEN_LONG = "OPEN_LONG"
    CLOSED_DAY = "CLOSED_DAY"


@dataclass(frozen=True, slots=True)
class EvGateConfig:
    """Parameters for the Layer-3 EV gate and risk guardrails."""

    capital_inr: float = 10_000.0
    lot_size: int = NIFTY_LOT_SIZE
    max_premium_inr: float = 140.0
    max_trades_per_day: int = 2
    daily_max_loss_inr: float = -500.0
    take_profit_pct: float = 0.30
    stop_loss_pct: float = 0.15
    max_spread_pts: float = 0.50
    max_spread_pct_of_mid: float = 0.01
    entry_start_minute_ist: int = 9 * 60 + 30  # 09:30 IST
    entry_end_minute_ist: int = 14 * 60 + 45  # 14:45 IST
    hard_exit_minute_ist: int = 15 * 60 + 10  # 15:10 IST
    max_hold_seconds: int = 1800  # 30 minutes


@dataclass(frozen=True, slots=True)
class EvGateDecision:
    """Result of evaluating a candidate entry through Layer 3."""

    fire_trade: bool
    expected_net_pnl_1x_inr: float
    expected_net_pnl_2x_spread_inr: float
    api_costs_inr: float
    spread_cost_1x_inr: float
    reason: str


@dataclass(slots=True)
class PaperPosition:
    """Active simulated long-option position."""

    symbol: str
    entry_price: float
    qty: int
    entry_ts_epoch: float
    stop_loss_price: float
    take_profit_price: float


@dataclass(slots=True)
class IntradayPaperStateMachine:
    """Strictly paper-mode state machine for sequential intraday option buying."""

    config: EvGateConfig = EvGateConfig()
    state: PaperState = PaperState.IDLE
    trades_today: int = 0
    realized_pnl_today_inr: float = 0.0
    position: PaperPosition | None = None

    def can_enter(self, minute_of_day_ist: int, bid: float, ask: float) -> tuple[bool, str]:
        """Check session window, daily caps, premium cap, and spread filter."""
        if self.state != PaperState.IDLE:
            return False, f"state_{self.state.value.lower()}"
        if self.trades_today >= self.config.max_trades_per_day:
            return False, "max_trades_reached"
        if self.realized_pnl_today_inr <= self.config.daily_max_loss_inr:
            self.state = PaperState.CLOSED_DAY
            return False, "daily_loss_kill_switch"
        if not (
            self.config.entry_start_minute_ist
            <= minute_of_day_ist
            <= self.config.entry_end_minute_ist
        ):
            return False, "outside_entry_window"
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            return False, "invalid_quote"
        if ask > self.config.max_premium_inr:
            return False, "premium_above_cap"
        spread = ask - bid
        mid = 0.5 * (ask + bid)
        if spread > self.config.max_spread_pts:
            return False, "spread_pts_too_wide"
        if mid > 0.0 and (spread / mid) > self.config.max_spread_pct_of_mid:
            return False, "spread_pct_too_wide"
        return True, "ok"

    def enter_long(self, symbol: str, ask_fill: float, ts_epoch: float) -> PaperPosition:
        """Open a simulated 1-lot long position with resting exchange SL level."""
        if self.state != PaperState.IDLE:
            raise RuntimeError(f"Cannot enter while in state {self.state}.")
        sl_px = round(ask_fill * (1.0 - self.config.stop_loss_pct), 2)
        tp_px = round(ask_fill * (1.0 + self.config.take_profit_pct), 2)
        pos = PaperPosition(
            symbol=symbol,
            entry_price=ask_fill,
            qty=self.config.lot_size,
            entry_ts_epoch=ts_epoch,
            stop_loss_price=sl_px,
            take_profit_price=tp_px,
        )
        self.position = pos
        self.state = PaperState.OPEN_LONG
        return pos

    def check_exit(
        self,
        bid_price: float,
        ts_epoch: float,
        minute_of_day_ist: int,
    ) -> str | None:
        """Return exit reason if SL, TP, time-stop, or hard session close triggers."""
        pos = self.position
        if pos is None or self.state != PaperState.OPEN_LONG:
            return None
        if minute_of_day_ist >= self.config.hard_exit_minute_ist:
            return "hard_exit_1510"
        if bid_price <= pos.stop_loss_price:
            return "stop_loss"
        if bid_price >= pos.take_profit_price:
            return "take_profit"
        if (ts_epoch - pos.entry_ts_epoch) >= self.config.max_hold_seconds:
            return "time_stop"
        return None

    def close_position(self, bid_fill: float, spread_pts: float = 0.25) -> float:
        """Close the active paper position and update daily P&L and trade count."""
        pos = self.position
        if pos is None or self.state != PaperState.OPEN_LONG:
            raise RuntimeError("No open position to close.")
        cost = compute_option_round_trip_cost(
            buy_price=pos.entry_price,
            sell_price=bid_fill,
            qty=pos.qty,
            brokerage_per_order_inr=0.0,
            spread_pts=spread_pts,
        )
        gross = (bid_fill - pos.entry_price) * pos.qty
        net_pnl = gross - cost.statutory_and_brokerage_inr
        self.realized_pnl_today_inr = round(self.realized_pnl_today_inr + net_pnl, 4)
        self.trades_today += 1
        self.position = None
        if (
            self.trades_today >= self.config.max_trades_per_day
            or self.realized_pnl_today_inr <= self.config.daily_max_loss_inr
        ):
            self.state = PaperState.CLOSED_DAY
        else:
            self.state = PaperState.IDLE
        return round(net_pnl, 4)


def evaluate_ev_gate(
    p_tp: float,
    p_sl: float,
    p_to: float,
    entry_price: float,
    theta_30m_inr: float,
    observed_spread_pts: float,
    config: EvGateConfig = EvGateConfig(),
) -> EvGateDecision:
    """Layer-3 Cost-Aware EV Gate.

    Requires E[Net P&L] > 0 even when the observed L8 spread is DOUBLED (2x stress).
    """
    gain_tp = entry_price * config.take_profit_pct * config.lot_size
    loss_sl = entry_price * config.stop_loss_pct * config.lot_size
    avg_exit_px = entry_price * (1.0 + 0.5 * (config.take_profit_pct - config.stop_loss_pct))
    cost_1x = compute_option_round_trip_cost(
        buy_price=entry_price,
        sell_price=max(avg_exit_px, 0.05),
        qty=config.lot_size,
        brokerage_per_order_inr=0.0,
        spread_pts=observed_spread_pts,
    )
    spread_1x_inr = observed_spread_pts * config.lot_size
    ev_before_spread = (
        (p_tp * gain_tp)
        - (p_sl * loss_sl)
        - (p_to * abs(theta_30m_inr))
        - cost_1x.statutory_and_brokerage_inr
    )
    ev_1x = ev_before_spread - spread_1x_inr
    ev_2x = ev_before_spread - (2.0 * spread_1x_inr)
    fire = ev_2x > 0.0
    return EvGateDecision(
        fire_trade=fire,
        expected_net_pnl_1x_inr=round(ev_1x, 4),
        expected_net_pnl_2x_spread_inr=round(ev_2x, 4),
        api_costs_inr=cost_1x.statutory_and_brokerage_inr,
        spread_cost_1x_inr=round(spread_1x_inr, 4),
        reason="ev_positive_2x_stress" if fire else "ev_negative_under_2x_spread",
    )
