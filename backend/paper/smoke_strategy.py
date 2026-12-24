"""Long-only ATM option smoke-test hook for validating live/replayed paper fills.

WARNING: ``SMOKE_TEST_NOT_STRATEGY_EDGE``. This hook does NOT implement the
pre-registered ``W2`` short-straddle research strategy. It exists strictly to verify
end-to-end live L1 quote ingestion, bid/ask fill execution, statutory cost computation,
Black-76 IV/Greeks valuation, state persistence, and dashboard Paper Trading rendering
inside ``PaperOptionsBroker``'s long-only Rs 1,00,000 guardrails.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Literal

from backend.broker.kotak.storage import MarketTick, normalize_naive_ist
from backend.paper.paper_broker import PaperOptionsBroker, PaperTradeRequest

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SmokeLongAtmConfig:
    """Parameters controlling the long-only ATM option smoke-test hook."""

    option_type: Literal["CE", "PE"] = "CE"
    lots: int = 1
    max_round_trips: int = 1
    hold_seconds: float = 25.0
    stop_loss_pct: float = 15.0
    take_profit_pct: float = 15.0
    max_spread_bps: float = 250.0
    max_strike_distance_pts: float = 100.0
    min_ask_price: float = 2.0
    target_expiry: date | None = None
    entry_cutoff_ist: datetime | None = None
    force_exit_after_ist: datetime | None = None


class SmokeLongAtmStrategy:
    """Deterministic single-contract long-only smoke-test strategy for ``PaperOptionsBroker``."""

    def __init__(self, config: SmokeLongAtmConfig | None = None) -> None:
        self.config = config or SmokeLongAtmConfig()
        self.completed_round_trips: int = 0
        self.last_entry_reason: str | None = None
        self.last_exit_reason: str | None = None
        self._active_token: str | None = None
        self._entry_time_ist: datetime | None = None
        self._entry_price: float | None = None
        self._had_open_position: bool = False
        self._logged_banner: bool = False

    def configure_session_window(
        self,
        *,
        target_expiry: date | None = None,
        entry_cutoff_ist: datetime | None = None,
        force_exit_after_ist: datetime | None = None,
    ) -> None:
        """Bind nearest expiry and timed exit bounds right before WebSocket streaming starts."""
        self.config = replace(
            self.config,
            target_expiry=target_expiry if target_expiry is not None else self.config.target_expiry,
            entry_cutoff_ist=(
                entry_cutoff_ist if entry_cutoff_ist is not None else self.config.entry_cutoff_ist
            ),
            force_exit_after_ist=(
                force_exit_after_ist
                if force_exit_after_ist is not None
                else self.config.force_exit_after_ist
            ),
        )

    def _reconcile_position_state(self, broker: PaperOptionsBroker) -> None:
        """Sync internal tracking strictly with ``broker.open_positions`` after each fill."""
        positions = broker.open_positions
        if positions:
            tok, pos = next(iter(positions.items()))
            if not self._had_open_position or self._active_token != tok:
                self._active_token = tok
                self._entry_time_ist = normalize_naive_ist(pos.opened_at_ist)
                self._entry_price = float(pos.avg_entry_price)
                self._had_open_position = True
        elif self._had_open_position:
            self.completed_round_trips += 1
            self._active_token = None
            self._entry_time_ist = None
            self._entry_price = None
            self._had_open_position = False

    def _evaluate_exit_reason(
        self,
        *,
        quote: MarketTick,
        now_ist: datetime,
    ) -> str | None:
        if self._entry_time_ist is None or self._entry_price is None or self._entry_price <= 0.0:
            return None
        if quote.bid <= 0.0 or quote.ask <= 0.0 or quote.ask < quote.bid:
            return None

        if (
            self.config.force_exit_after_ist is not None
            and now_ist >= normalize_naive_ist(self.config.force_exit_after_ist)
        ):
            return "SESSION_END"

        pnl_pct = 100.0 * (quote.bid - self._entry_price) / self._entry_price
        if pnl_pct >= self.config.take_profit_pct:
            return f"TAKE_PROFIT ({pnl_pct:+.2f}%)"
        if pnl_pct <= -self.config.stop_loss_pct:
            return f"STOP_LOSS ({pnl_pct:+.2f}%)"

        held_sec = (now_ist - self._entry_time_ist).total_seconds()
        if held_sec >= self.config.hold_seconds:
            return f"HOLD_TIMEOUT ({held_sec:.1f}s, {pnl_pct:+.2f}%)"
        return None

    def _is_eligible_entry(
        self,
        tick: MarketTick,
        broker: PaperOptionsBroker,
        now_ist: datetime,
    ) -> bool:
        if tick.instrument_kind != "OPTION":
            return False
        if tick.option_type != self.config.option_type:
            return False
        if tick.expiry_date is None or tick.strike_price is None or tick.lot_size is None:
            return False
        if self.config.target_expiry is not None and tick.expiry_date != self.config.target_expiry:
            return False
        if (
            self.config.entry_cutoff_ist is not None
            and now_ist > normalize_naive_ist(self.config.entry_cutoff_ist)
        ):
            return False

        spot = tick.spot_at_tick if (tick.spot_at_tick and tick.spot_at_tick > 0.0) else (
            broker.latest_spot
        )
        if spot is None or spot <= 0.0:
            return False
        if abs(tick.strike_price - spot) > self.config.max_strike_distance_pts:
            return False

        if tick.bid <= 0.0 or tick.ask <= 0.0 or tick.ask < tick.bid:
            return False
        if tick.ask < self.config.min_ask_price:
            return False
        mid = 0.5 * (tick.bid + tick.ask)
        spread_bps = 10_000.0 * (tick.ask - tick.bid) / mid if mid > 0.0 else float("inf")
        if spread_bps > self.config.max_spread_bps:
            return False

        est_debit = tick.ask * float(tick.lot_size * self.config.lots) * 1.05
        return est_debit <= broker.cash_inr

    def __call__(self, tick: MarketTick, broker: PaperOptionsBroker) -> list[PaperTradeRequest]:
        """Return BUY/SELL paper requests for the active smoke-test state."""
        if not self._logged_banner:
            self._logged_banner = True
            logger.warning(
                "SMOKE_TEST_NOT_STRATEGY_EDGE: SmokeLongAtmStrategy active "
                "(opt=%s, lots=%d, hold=%.1fs, target=+%.1f%%, stop=-%.1f%%, max_trades=%d).",
                self.config.option_type,
                self.config.lots,
                self.config.hold_seconds,
                self.config.take_profit_pct,
                self.config.stop_loss_pct,
                self.config.max_round_trips,
            )

        now_ist = normalize_naive_ist(tick.received_at_ist)
        self._reconcile_position_state(broker)

        # Exit path: check held contract's latest valid quote on every incoming tick.
        if self._active_token is not None:
            pos = broker.open_positions.get(self._active_token)
            if pos is None:
                return []
            held_quote = (
                tick if tick.instrument_token == self._active_token
                else broker.get_latest_quote(self._active_token)
            )
            if held_quote is None:
                return []
            reason = self._evaluate_exit_reason(quote=held_quote, now_ist=now_ist)
            if reason is not None:
                self.last_exit_reason = reason
                logger.info(
                    "SmokeLongAtmStrategy EXIT signal: %s %d lot(s) @ bid=%.2f [%s].",
                    pos.trading_symbol,
                    pos.lots,
                    held_quote.bid,
                    reason,
                )
                return [
                    PaperTradeRequest(
                        side="SELL",
                        instrument_token=pos.instrument_token,
                        lots=pos.lots,
                    )
                ]
            return []

        # Entry path: open at most max_round_trips long ATM options.
        if self.completed_round_trips >= self.config.max_round_trips:
            return []
        if not self._is_eligible_entry(tick, broker, now_ist):
            return []

        self.last_entry_reason = (
            f"ATM_{tick.option_type} ask={tick.ask:.2f} bid={tick.bid:.2f} "
            f"exp={tick.expiry_date}"
        )
        logger.info(
            "SmokeLongAtmStrategy ENTRY signal: BUY %s %d lot(s) @ ask=%.2f (bid=%.2f, exp=%s).",
            tick.trading_symbol,
            self.config.lots,
            tick.ask,
            tick.bid,
            tick.expiry_date,
        )
        return [
            PaperTradeRequest(
                side="BUY",
                instrument_token=tick.instrument_token,
                lots=self.config.lots,
            )
        ]

    def build_force_close_requests(self, broker: PaperOptionsBroker) -> list[PaperTradeRequest]:
        """Return SELL requests to flatten any remaining smoke-test position on session stop."""
        self._reconcile_position_state(broker)
        open_pos = broker.open_positions
        if not open_pos:
            return []
        reqs: list[PaperTradeRequest] = []
        for pos in open_pos.values():
            reqs.append(
                PaperTradeRequest(
                    side="SELL",
                    instrument_token=pos.instrument_token,
                    lots=pos.lots,
                )
            )
        return reqs
