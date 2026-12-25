"""Schema-identical live message parser reusing ``backend/collector/collect.py`` helpers.

Mirrors the collector's exact ``SFeedIndex`` and ``SFeedScrip`` normalization logic so live
inference and archive Parquet rows match field-for-field, while recording receipt timestamp
and end-to-end processing latency.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from neo_api_client.websocket.feed import SFeedIndex, SFeedScrip

from backend.live_feed.collector_compat import CollectorHelpers, load_collector_helpers

EventKind = Literal["TICK", "GAP", "RECONNECT", "DEGRADED"]


@dataclass(frozen=True, slots=True)
class LiveContract:
    """Contract metadata matching collector's ``Contract`` fields."""

    exchange_segment: str
    instrument_token: str
    trading_symbol: str
    option_type: str  # "CE", "PE", or "XX" (future)
    expiry_date: date
    strike_price: float
    lot_size: int
    tick_size: float = 0.05


@dataclass
class LiveParserState:
    """Mutable reference state maintained sequentially on the single live consumer thread."""

    latest_spot: float = 0.0
    latest_future: float | None = None
    latest_vix: float | None = None
    sequence_no: int = 0


@dataclass(frozen=True, slots=True)
class LiveEvent:
    """Replayable envelope wrapping every processed tick or lifecycle event."""

    event_kind: EventKind
    sequence_no: int
    received_epoch_ms: int
    processed_epoch_ms: int
    e2e_latency_ms: float
    payload: dict[str, Any]


class LiveFeedParser:
    """Convert Kotak ``SFeedIndex`` / ``SFeedScrip`` messages into collector-identical v2 rows."""

    def __init__(
        self,
        *,
        today_ist: date,
        schedule: Any,
        contracts_map: dict[str, LiveContract],
        risk_free_rate: float = 0.065,
        stale_after_ms: int = 5000,
        schema_version: str | None = None,
        pricing_model_version: str | None = None,
        helpers: CollectorHelpers | None = None,
    ) -> None:
        self._helpers = helpers or load_collector_helpers()
        self.today_ist = today_ist
        self.schedule = schedule
        self.contracts_map = contracts_map
        self.risk_free_rate = risk_free_rate
        self.stale_after_ms = stale_after_ms
        self.schema_version = schema_version or self._helpers.default_schema_version
        self.pricing_model_version = (
            pricing_model_version or self._helpers.default_pricing_model_version
        )
        self.state = LiveParserState()

    def parse_message(
        self,
        msg: Any,
        *,
        received_at_ist: datetime,
        received_epoch_ms: int,
        received_mono_ns: int | None = None,
    ) -> LiveEvent | None:
        """Parse one WS message using exact collector helpers; return ``None`` if ignored."""
        t0_ns = time.perf_counter_ns() if received_mono_ns is None else received_mono_ns
        h = self._helpers
        row: dict[str, Any] | None = None

        if isinstance(msg, SFeedIndex):
            tok = str(msg.instrument_token or "").strip()
            sym = str(msg.trading_symbol or msg.name or tok).strip()
            raw_exch = getattr(msg, "last_trade_time", None)
            exch_dt, has_exch = h.parse_exch_time(raw_exch, received_at_ist)
            ltp = h.nonneg_float(msg.last_traded_price)
            if ltp <= 0.0:
                ltp = h.nonneg_float(getattr(msg, "close_price", 0.0))
            is_vix = "vix" in sym.lower() or "vix" in tok.lower()
            kind = "VIX" if is_vix else "SPOT"
            if is_vix and ltp > 0.0:
                self.state.latest_vix = ltp
            elif not is_vix and ltp > 0.0:
                self.state.latest_spot = ltp
            age_ms, is_stale = h.evaluate_quote_staleness(
                received_at_ist=received_at_ist,
                exchange_time_ist=exch_dt,
                has_exchange_time=has_exch,
                stale_after_ms=self.stale_after_ms,
                is_option_or_future=False,
                bid=0.0,
                ask=0.0,
            )
            basis = (
                round(self.state.latest_future - self.state.latest_spot, 4)
                if (self.state.latest_future is not None and self.state.latest_spot > 0.0)
                else None
            )
            self.state.sequence_no += 1
            row = {
                "schema_version": self.schema_version,
                "pricing_model_version": self.pricing_model_version,
                "risk_free_rate": self.risk_free_rate,
                "received_at_ist": received_at_ist,
                "received_at_ms": received_at_ist,
                "received_epoch_ms": received_epoch_ms,
                "exchange_time_ist": exch_dt,
                "has_exchange_time": has_exch,
                "quote_age_ms": age_ms,
                "is_stale": is_stale,
                "trade_date": received_at_ist.date(),
                "instrument_kind": kind,
                "exchange_segment": (msg.exchange_segment or "nse_cm").strip().lower(),
                "instrument_token": tok,
                "trading_symbol": sym,
                "expiry_date": None,
                "strike_price": None,
                "option_type": None,
                "lot_size": None,
                "ltp": ltp,
                "open_price": h.nonneg_float(getattr(msg, "open_price", 0.0)),
                "high_price": h.nonneg_float(getattr(msg, "high_price", 0.0)),
                "low_price": h.nonneg_float(getattr(msg, "low_price", 0.0)),
                "close_price": h.nonneg_float(getattr(msg, "close_price", 0.0)),
                "avg_trade_price": 0.0,
                "last_trade_qty": 0,
                "total_traded_value": 0.0,
                "total_buy_qty": 0,
                "total_sell_qty": 0,
                "spot_at_tick": self.state.latest_spot,
                "forward_price": self.state.latest_future,
                "basis_pts": basis,
                "india_vix_at_tick": self.state.latest_vix,
                "moneyness_pts": None,
                "bid": 0.0,
                "bid_qty": 0,
                "bid_orders": 0,
                "ask": 0.0,
                "ask_qty": 0,
                "ask_orders": 0,
                **h.flatten_5_levels((), "bid"),
                **h.flatten_5_levels((), "ask"),
                "spread_pts": 0.0,
                "full_spread_bps": None,
                "book_pressure": 0.0,
                "depth_level": 0,
                "depth_bids_json": None,
                "depth_asks_json": None,
                "volume": 0,
                "open_interest": 0,
                "time_to_expiry_years": None,
                "intrinsic_value": None,
                "iv": None,
                "delta": None,
                "gamma": None,
                "vega": None,
                "theta_per_day": None,
                "greeks_status": "not_option",
                "sequence_no": self.state.sequence_no,
            }
        elif isinstance(msg, SFeedScrip):
            tok = str(msg.instrument_token or "").strip()
            c = self.contracts_map.get(tok)
            if c is None:
                return None
            raw_exch = (
                msg.last_update_time
                if msg.last_update_time is not None
                else msg.last_trade_time
            )
            exch_dt, has_exch = h.parse_exch_time(raw_exch, received_at_ist)
            best_bid = h.nonneg_float(msg.buy[0].price) if msg.buy else 0.0
            best_bid_qty = h.nonneg_int(msg.buy[0].quantity) if msg.buy else 0
            best_bid_ord = h.nonneg_int(msg.buy[0].orders) if msg.buy else 0
            best_ask = h.nonneg_float(msg.sell[0].price) if msg.sell else 0.0
            best_ask_qty = h.nonneg_int(msg.sell[0].quantity) if msg.sell else 0
            best_ask_ord = h.nonneg_int(msg.sell[0].orders) if msg.sell else 0
            ltp = h.nonneg_float(msg.last_traded_price)
            mid = 0.5 * (best_bid + best_ask) if (best_bid > 0 and best_ask > 0) else ltp
            spread = (
                round(best_ask - best_bid, 4) if (best_bid > 0 and best_ask >= best_bid) else 0.0
            )
            full_bps = (
                round((spread / mid) * 10_000.0, 2)
                if (best_bid > 0 and best_ask >= best_bid and mid > 0)
                else None
            )
            age_ms, is_stale = h.evaluate_quote_staleness(
                received_at_ist=received_at_ist,
                exchange_time_ist=exch_dt,
                has_exchange_time=has_exch,
                stale_after_ms=self.stale_after_ms,
                is_option_or_future=True,
                bid=best_bid,
                ask=best_ask,
            )
            is_fut = c.option_type == "XX"
            if is_fut and mid > 0.0:
                self.state.latest_future = mid
            basis = (
                round(self.state.latest_future - self.state.latest_spot, 4)
                if (self.state.latest_future is not None and self.state.latest_spot > 0.0)
                else None
            )
            moneyness = None if is_fut else round(c.strike_price - self.state.latest_spot, 2)
            if is_fut:
                iv = delta = gamma = vega = theta_day = t_yr = intr = None
                g_status = "not_option"
            else:
                exp_close = h.contract_expiry_close_ist(
                    c.expiry_date, self.today_ist, self.schedule
                )
                iv, delta, gamma, vega, theta_day, t_yr, intr, g_status = (
                    h.compute_option_iv_and_greeks(
                        market_price=mid,
                        spot=self.state.latest_spot,
                        strike=c.strike_price,
                        expiry_close_ist=exp_close,
                        now_ist=received_at_ist,
                        opt_type=c.option_type,
                        r=self.risk_free_rate,
                        forward_price=self.state.latest_future,
                    )
                )
            self.state.sequence_no += 1
            row = {
                "schema_version": self.schema_version,
                "pricing_model_version": self.pricing_model_version,
                "risk_free_rate": self.risk_free_rate,
                "received_at_ist": received_at_ist,
                "received_at_ms": received_at_ist,
                "received_epoch_ms": received_epoch_ms,
                "exchange_time_ist": exch_dt,
                "has_exchange_time": has_exch,
                "quote_age_ms": age_ms,
                "is_stale": is_stale,
                "trade_date": received_at_ist.date(),
                "instrument_kind": "FUTURE" if is_fut else "OPTION",
                "exchange_segment": c.exchange_segment,
                "instrument_token": c.instrument_token,
                "trading_symbol": c.trading_symbol,
                "expiry_date": c.expiry_date,
                "strike_price": None if is_fut else c.strike_price,
                "option_type": None if is_fut else c.option_type,
                "lot_size": c.lot_size,
                "ltp": ltp,
                "open_price": h.nonneg_float(msg.open_price),
                "high_price": h.nonneg_float(msg.high_price),
                "low_price": h.nonneg_float(msg.low_price),
                "close_price": h.nonneg_float(msg.close_price),
                "avg_trade_price": h.nonneg_float(msg.average_trade_price),
                "last_trade_qty": h.nonneg_int(msg.last_trade_qty),
                "total_traded_value": h.nonneg_float(msg.total_traded_value),
                "total_buy_qty": h.nonneg_int(msg.total_buy_quantity),
                "total_sell_qty": h.nonneg_int(msg.total_sell_quantity),
                "spot_at_tick": self.state.latest_spot,
                "forward_price": self.state.latest_future,
                "basis_pts": basis,
                "india_vix_at_tick": self.state.latest_vix,
                "moneyness_pts": moneyness,
                "bid": best_bid,
                "bid_qty": best_bid_qty,
                "bid_orders": best_bid_ord,
                "ask": best_ask,
                "ask_qty": best_ask_qty,
                "ask_orders": best_ask_ord,
                **h.flatten_5_levels(msg.buy, "bid"),
                **h.flatten_5_levels(msg.sell, "ask"),
                "spread_pts": spread,
                "full_spread_bps": full_bps,
                "book_pressure": h.book_pressure(msg.buy, msg.sell),
                "depth_level": h.nonneg_int(getattr(msg, "level", 8)) or 8,
                "depth_bids_json": h.depth_json(msg.buy),
                "depth_asks_json": h.depth_json(msg.sell),
                "volume": h.nonneg_int(msg.volume_traded_today),
                "open_interest": h.nonneg_int(msg.open_interest),
                "time_to_expiry_years": t_yr,
                "intrinsic_value": intr,
                "iv": iv,
                "delta": delta,
                "gamma": gamma,
                "vega": vega,
                "theta_per_day": theta_day,
                "greeks_status": g_status,
                "sequence_no": self.state.sequence_no,
            }
        else:
            return None

        processed_epoch_ms = int(time.time() * 1000)
        latency_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 4)
        return LiveEvent(
            event_kind="TICK",
            sequence_no=int(row["sequence_no"]),
            received_epoch_ms=received_epoch_ms,
            processed_epoch_ms=processed_epoch_ms,
            e2e_latency_ms=latency_ms,
            payload=row,
        )
