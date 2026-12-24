"""Long-only NIFTY options paper-trading broker reusing existing pricing and cost engines."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from backend.broker.kotak.config import KotakPaperBrokerConfig
from backend.broker.kotak.storage import MarketTick, normalize_naive_ist
from backend.paper.dashboard_export import (
    export_dashboard_artifacts,
    upsert_daily_eod_snapshot,
)
from core.contracts.execution import CostConfig, OrderSide
from core.contracts.market_data import InstrumentType
from core.contracts.processing import PricingConfig
from ml.data_processing.pricing import black76_greeks, implied_volatility_from_config
from ml.evaluation.backtest.config import load_cost_config, resolve_cost_schedule
from ml.evaluation.backtest.risk_costs.costs import ExecutionChannel, compute_fill_cost_pure
from ml.training.config import load_strategy_config

logger = logging.getLogger(__name__)

_NSE_EXPIRY_CLOSE_TIME = time(15, 30, 0)
_MIN_EVAL_TIME_TO_EXPIRY_YEARS = 1.0 / (365.0 * 24.0 * 60.0)

PAPER_FILL_POLARS_SCHEMA: dict[str, pl.DataType] = {
    "fill_id": pl.String(),
    "executed_at_ist": pl.Datetime("us"),
    "trade_date": pl.Date(),
    "side": pl.String(),
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "expiry_date": pl.Date(),
    "strike_price": pl.Float64(),
    "option_type": pl.String(),
    "lots": pl.Int64(),
    "lot_size": pl.Int64(),
    "quantity_units": pl.Int64(),
    "fill_price": pl.Float64(),
    "quote_bid": pl.Float64(),
    "quote_ask": pl.Float64(),
    "spot_at_fill": pl.Float64(),
    "gross_turnover_inr": pl.Float64(),
    "brokerage_inr": pl.Float64(),
    "stt_inr": pl.Float64(),
    "exchange_txn_inr": pl.Float64(),
    "sebi_turnover_inr": pl.Float64(),
    "stamp_duty_inr": pl.Float64(),
    "gst_inr": pl.Float64(),
    "total_charges_inr": pl.Float64(),
    "cash_after_inr": pl.Float64(),
    "realized_gross_pnl_inr": pl.Float64(),
    "implied_vol": pl.Float64(),
    "delta": pl.Float64(),
    "gamma": pl.Float64(),
    "theta_per_day": pl.Float64(),
    "vega_per_pct": pl.Float64(),
}


class PaperTradeRequest(BaseModel):
    """Long-only options trade request submitted to the local paper broker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    side: Literal["BUY", "SELL"]
    instrument_token: str = Field(min_length=1)
    lots: int = Field(ge=1)


class PaperFillRecord(BaseModel):
    """Executed paper fill with L1 quote context, itemized costs, and Greeks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fill_id: str
    executed_at_ist: datetime
    trade_date: date
    side: Literal["BUY", "SELL"]
    exchange_segment: str
    instrument_token: str
    trading_symbol: str
    expiry_date: date
    strike_price: float
    option_type: Literal["CE", "PE"]
    lots: int
    lot_size: int
    quantity_units: int
    fill_price: float
    quote_bid: float
    quote_ask: float
    spot_at_fill: float | None = None
    gross_turnover_inr: float
    brokerage_inr: float
    stt_inr: float
    exchange_txn_inr: float
    sebi_turnover_inr: float
    stamp_duty_inr: float
    gst_inr: float
    total_charges_inr: float
    cash_after_inr: float
    realized_gross_pnl_inr: float
    implied_vol: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta_per_day: float | None = None
    vega_per_pct: float | None = None


class PaperPosition(BaseModel):
    """Active long option holding maintained by the paper broker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_segment: str
    instrument_token: str
    trading_symbol: str
    expiry_date: date
    strike_price: float
    option_type: Literal["CE", "PE"]
    lots: int = Field(ge=1)
    lot_size: int = Field(ge=1)
    avg_entry_price: float = Field(gt=0.0)
    entry_charges_inr: float = Field(ge=0.0)
    opened_at_ist: datetime
    tick_size: float = Field(default=0.05, gt=0.0)

    @property
    def quantity_units(self) -> int:
        """Total option units currently held long."""
        return self.lots * self.lot_size


@dataclass(frozen=True)
class PaperTradeResult:
    """Outcome of submitting a ``PaperTradeRequest`` to ``PaperOptionsBroker``."""

    accepted: bool
    reason: str
    fill: PaperFillRecord | None = None


@dataclass(frozen=True)
class OptionValuationSnapshot:
    """Marked value, unrealized PnL, IV, and Black-76 Greeks for one held option position."""

    instrument_token: str
    trading_symbol: str
    option_type: Literal["CE", "PE"]
    strike_price: float
    expiry_date: date
    lots: int
    lot_size: int
    avg_entry_price: float
    mark_price: float
    mark_source: Literal["BID", "LTP_FALLBACK", "ENTRY_FALLBACK"]
    market_value_inr: float
    unrealized_gross_pnl_inr: float
    spot_used: float | None
    implied_vol: float | None
    delta: float | None
    gamma: float | None
    theta_per_day: float | None
    vega_per_pct: float | None
    net_delta_units: float | None


@dataclass(frozen=True)
class EodReport:
    """End-of-day portfolio summary and conservation breakdown."""

    trade_date: date
    as_of_ist: datetime
    starting_cash_inr: float
    ending_cash_inr: float
    open_market_value_inr: float
    equity_inr: float
    realized_gross_pnl_inr: float
    unrealized_gross_pnl_inr: float
    total_costs_inr: float
    net_pnl_inr: float
    total_fills: int
    rejected_requests: int
    open_positions_count: int
    net_portfolio_delta_units: float
    positions: tuple[OptionValuationSnapshot, ...]


class _PersistedBrokerState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    starting_cash_inr: float
    cash_inr: float
    realized_gross_pnl_inr: float
    total_costs_inr: float
    next_fill_seq: int
    rejected_requests: int
    last_spot: float | None = None
    last_tick_time_ist: datetime | None = None
    open_positions: dict[str, PaperPosition] = Field(default_factory=dict)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def _compute_option_greeks(
    *,
    market_price: float,
    spot: float | None,
    strike: float,
    expiry_date: date,
    is_call: bool,
    as_of_ist: datetime,
    pricing_config: PricingConfig,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """Compute implied volatility and Black-76 Greeks using ``data_processing.pricing``."""
    if spot is None or spot <= 0.0 or market_price <= 0.0 or strike <= 0.0:
        return None, None, None, None, None

    expiry_dt = datetime.combine(expiry_date, _NSE_EXPIRY_CLOSE_TIME)
    seconds_remaining = (expiry_dt - as_of_ist).total_seconds()
    if seconds_remaining <= 0.0:
        return None, None, None, None, None

    sec_per_year = float(pricing_config.calendar_days_per_year) * 86_400.0
    t_years = max(seconds_remaining / sec_per_year, _MIN_EVAL_TIME_TO_EXPIRY_YEARS)
    carry_rate = pricing_config.risk_free_rate - pricing_config.dividend_yield
    forward = spot * math.exp(carry_rate * t_years)

    iv_arr = implied_volatility_from_config(
        market_price=np.array([market_price], dtype=np.float64),
        forward=np.array([forward], dtype=np.float64),
        strike=np.array([strike], dtype=np.float64),
        time_to_expiry_years=np.array([t_years], dtype=np.float64),
        is_call=np.array([is_call], dtype=bool),
        pricing_config=pricing_config,
    )
    iv_val = float(iv_arr[0])
    if not math.isfinite(iv_val) or iv_val <= 0.0:
        return None, None, None, None, None

    greeks = black76_greeks(
        forward=np.array([forward], dtype=np.float64),
        strike=np.array([strike], dtype=np.float64),
        time_to_expiry_years=np.array([t_years], dtype=np.float64),
        risk_free_rate=np.array([pricing_config.risk_free_rate], dtype=np.float64),
        vol=np.array([iv_val], dtype=np.float64),
        is_call=np.array([is_call], dtype=bool),
        calendar_days_per_year=pricing_config.calendar_days_per_year,
    )
    return (
        iv_val,
        float(greeks.delta[0]),
        float(greeks.gamma[0]),
        float(greeks.theta_per_day[0]),
        float(greeks.vega_per_pct[0]),
    )


def validate_option_quote(
    quote: MarketTick | None,
    *,
    as_of_ist: datetime,
    max_quote_age_sec: float,
    reject_zero_or_crossed: bool = True,
) -> tuple[bool, str]:
    """Validate L1 bid/ask quote freshness and integrity before executing a paper trade."""
    if quote is None:
        return False, "NO_QUOTE"
    if quote.instrument_kind != "OPTION" or quote.option_type not in {"CE", "PE"}:
        return False, "OPTIONS_ONLY"
    if quote.expiry_date is None or quote.strike_price is None or quote.lot_size is None:
        return False, "INCOMPLETE_CONTRACT_METADATA"
    if not math.isfinite(quote.bid) or not math.isfinite(quote.ask):
        return False, "NON_FINITE_QUOTE"
    if reject_zero_or_crossed:
        if quote.bid <= 0.0 or quote.ask <= 0.0:
            return False, "ZERO_OR_NONPOSITIVE_QUOTE"
        if quote.ask < quote.bid:
            return False, "CROSSED_QUOTE"

    ref_now = normalize_naive_ist(as_of_ist)
    recv_age = max(0.0, (ref_now - normalize_naive_ist(quote.received_at_ist)).total_seconds())
    exch_age = max(0.0, (ref_now - normalize_naive_ist(quote.exchange_time_ist)).total_seconds())
    quote_age = max(recv_age, exch_age)
    if quote_age > max_quote_age_sec:
        return False, f"STALE_QUOTE(age={quote_age:.2f}s>{max_quote_age_sec:.2f}s)"
    return True, "OK"


class PaperOptionsBroker:
    """Persistent long-only virtual options broker starting with Rs 1,00,000 cash."""

    def __init__(
        self,
        *,
        broker_config: KotakPaperBrokerConfig,
        state_dir: Path,
        dashboard_export_dir: Path | None = None,
        cost_config: CostConfig | None = None,
        pricing_config: PricingConfig | None = None,
        tick_size: float = 0.05,
        warn_on_placeholder_costs: bool = True,
    ) -> None:
        self._config = broker_config
        self._state_dir = state_dir
        self._dashboard_export_dir = (
            state_dir if dashboard_export_dir is None else dashboard_export_dir
        )
        self._cost_config = cost_config or load_cost_config(
            warn_on_placeholder=warn_on_placeholder_costs
        )
        self._pricing_config = pricing_config or load_strategy_config().pricing
        self._tick_size = tick_size

        self._cash_inr = float(broker_config.starting_cash_inr)
        self._realized_gross_pnl_inr = 0.0
        self._total_costs_inr = 0.0
        self._next_fill_seq = 1
        self._rejected_requests = 0
        self._last_spot: float | None = None
        self._last_tick_time_ist: datetime | None = None
        self._positions: dict[str, PaperPosition] = {}
        self._fills: list[PaperFillRecord] = []
        self._latest_quotes: dict[str, MarketTick] = {}

    @property
    def state_path(self) -> Path:
        """Path to persistent JSON state for restart recovery."""
        return self._state_dir / "broker_state.json"

    @property
    def trades_path(self) -> Path:
        """Path to persisted trade fills Parquet log."""
        return self._state_dir / "trades.parquet"

    @property
    def cash_inr(self) -> float:
        """Current unencumbered virtual cash balance."""
        return self._cash_inr

    @property
    def open_positions(self) -> dict[str, PaperPosition]:
        """Read-only copy of currently open long option positions keyed by token."""
        return dict(self._positions)

    @property
    def fills(self) -> tuple[PaperFillRecord, ...]:
        """Immutable tuple of executed paper fills in sequence order."""
        return tuple(self._fills)

    @property
    def total_costs_inr(self) -> float:
        """Cumulative transaction charges deducted across all fills."""
        return self._total_costs_inr

    @property
    def realized_gross_pnl_inr(self) -> float:
        """Cumulative closed gross option PnL before transaction charges."""
        return self._realized_gross_pnl_inr

    @property
    def latest_spot(self) -> float | None:
        """Latest positive NIFTY spot price seen on stream or tick history."""
        return self._last_spot

    @classmethod
    def load_or_create(
        cls,
        *,
        broker_config: KotakPaperBrokerConfig,
        state_dir: Path,
        dashboard_export_dir: Path | None = None,
        cost_config: CostConfig | None = None,
        pricing_config: PricingConfig | None = None,
        tick_size: float = 0.05,
        warn_on_placeholder_costs: bool = True,
    ) -> PaperOptionsBroker:
        """Restore previously persisted cash, open positions, and fills if present."""
        broker = cls(
            broker_config=broker_config,
            state_dir=state_dir,
            dashboard_export_dir=dashboard_export_dir,
            cost_config=cost_config,
            pricing_config=pricing_config,
            tick_size=tick_size,
            warn_on_placeholder_costs=warn_on_placeholder_costs,
        )
        if broker.state_path.exists():
            raw = broker.state_path.read_text(encoding="utf-8")
            persisted = _PersistedBrokerState.model_validate_json(raw)
            if abs(persisted.starting_cash_inr - broker_config.starting_cash_inr) > 1e-6:
                logger.warning(
                    "Persisted starting_cash_inr=%.2f differs from config=%.2f; "
                    "preserving persisted state.",
                    persisted.starting_cash_inr,
                    broker_config.starting_cash_inr,
                )
            broker._cash_inr = persisted.cash_inr
            broker._realized_gross_pnl_inr = persisted.realized_gross_pnl_inr
            broker._total_costs_inr = persisted.total_costs_inr
            broker._next_fill_seq = persisted.next_fill_seq
            broker._rejected_requests = persisted.rejected_requests
            broker._last_spot = persisted.last_spot
            broker._last_tick_time_ist = persisted.last_tick_time_ist
            broker._positions = dict(persisted.open_positions)

        if broker.trades_path.exists():
            trades_df = pl.read_parquet(broker.trades_path)
            broker._fills = [
                PaperFillRecord.model_validate(row)
                for row in trades_df.iter_rows(named=True)
            ]

        logger.info(
            "Initialized PaperOptionsBroker (cash=%.2f, open_positions=%d, historical_fills=%d).",
            broker._cash_inr,
            len(broker._positions),
            len(broker._fills),
        )
        return broker

    def save_state(self) -> None:
        """Atomically persist broker state JSON and fills Parquet to disk."""
        persisted = _PersistedBrokerState(
            starting_cash_inr=self._config.starting_cash_inr,
            cash_inr=self._cash_inr,
            realized_gross_pnl_inr=self._realized_gross_pnl_inr,
            total_costs_inr=self._total_costs_inr,
            next_fill_seq=self._next_fill_seq,
            rejected_requests=self._rejected_requests,
            last_spot=self._last_spot,
            last_tick_time_ist=self._last_tick_time_ist,
            open_positions=self._positions,
        )
        _atomic_write_text(self.state_path, persisted.model_dump_json(indent=2))

        if self._fills:
            rows = [
                {
                    **f.model_dump(),
                    "executed_at_ist": normalize_naive_ist(f.executed_at_ist),
                }
                for f in self._fills
            ]
            trades_df = pl.DataFrame(rows, schema=PAPER_FILL_POLARS_SCHEMA)
        else:
            trades_df = pl.DataFrame(schema=PAPER_FILL_POLARS_SCHEMA)
        _atomic_write_parquet(self.trades_path, trades_df)

    def on_tick(self, tick: MarketTick) -> None:
        """Update latest spot and option quote cache from a stream or replay tick."""
        ts = normalize_naive_ist(tick.received_at_ist)
        if self._last_tick_time_ist is None or ts > self._last_tick_time_ist:
            self._last_tick_time_ist = ts
        if tick.instrument_kind == "SPOT":
            if tick.ltp > 0.0:
                self._last_spot = tick.ltp
            return
        if tick.spot_at_tick is not None and tick.spot_at_tick > 0.0:
            self._last_spot = tick.spot_at_tick
        self._latest_quotes[tick.instrument_token] = tick

    def get_latest_quote(self, instrument_token: str) -> MarketTick | None:
        """Return latest captured option tick for ``instrument_token``."""
        return self._latest_quotes.get(instrument_token)

    def submit_trade(
        self,
        request: PaperTradeRequest,
        *,
        as_of_ist: datetime | None = None,
    ) -> PaperTradeResult:
        """Execute a long-only BUY (open/add) or SELL (close long) against latest L1 quote."""
        now_ist = normalize_naive_ist(
            as_of_ist
            if as_of_ist is not None
            else (self._last_tick_time_ist or datetime.now())
        )
        quote = self._latest_quotes.get(request.instrument_token)
        ok, reason = validate_option_quote(
            quote,
            as_of_ist=now_ist,
            max_quote_age_sec=self._config.max_quote_age_sec,
            reject_zero_or_crossed=self._config.reject_zero_or_crossed_quotes,
        )
        if not ok or quote is None:
            self._rejected_requests += 1
            logger.warning(
                "Rejected %s %d lot(s) for token=%s: %s",
                request.side,
                request.lots,
                request.instrument_token,
                reason,
            )
            return PaperTradeResult(accepted=False, reason=reason)

        assert quote.expiry_date is not None
        assert quote.strike_price is not None
        assert quote.option_type in {"CE", "PE"}
        assert quote.lot_size is not None

        existing = self._positions.get(request.instrument_token)
        if request.side == "SELL":
            if existing is None:
                self._rejected_requests += 1
                logger.warning(
                    "Rejected SELL for %s: short selling is disabled in long-only mode.",
                    quote.trading_symbol,
                )
                return PaperTradeResult(accepted=False, reason="SHORTING_FORBIDDEN")
            if request.lots > existing.lots:
                self._rejected_requests += 1
                logger.warning(
                    "Rejected SELL %d lots for %s: only %d lots held long.",
                    request.lots,
                    quote.trading_symbol,
                    existing.lots,
                )
                return PaperTradeResult(accepted=False, reason="INSUFFICIENT_LONG_POSITION")

        fill_price = quote.ask if request.side == "BUY" else quote.bid
        lot_size = existing.lot_size if existing is not None else quote.lot_size
        qty_units = request.lots * lot_size

        schedule = resolve_cost_schedule(self._cost_config, now_ist.date())
        cost_breakdown = compute_fill_cost_pure(
            contract_symbol=quote.trading_symbol,
            instrument_type=InstrumentType.OPTIDX,
            side=OrderSide.BUY if request.side == "BUY" else OrderSide.SELL,
            trade_date=now_ist.date(),
            quantity_lots=request.lots,
            lot_size=lot_size,
            reference_price=fill_price,
            bid_ask_spread=max(0.0, quote.ask - quote.bid),
            tick_size=self._tick_size,
            schedule=schedule,
            execution_channel=ExecutionChannel.MARKET_ORDER,
            is_long_option_exercise=False,
            apply_costs=self._config.enforce_trading_costs,
            apply_slippage=False,
        )
        charges_inr = float(cost_breakdown.total_charges_inr)
        turnover_inr = fill_price * float(qty_units)

        realized_gross_delta = 0.0
        if request.side == "BUY":
            total_debit = turnover_inr + charges_inr
            if total_debit > self._cash_inr + 1e-9:
                self._rejected_requests += 1
                logger.warning(
                    "Rejected BUY %d lots %s: required Rs %.2f exceeds available cash Rs %.2f.",
                    request.lots,
                    quote.trading_symbol,
                    total_debit,
                    self._cash_inr,
                )
                return PaperTradeResult(accepted=False, reason="INSUFFICIENT_CASH")

            self._cash_inr -= total_debit
            if existing is None:
                self._positions[request.instrument_token] = PaperPosition(
                    exchange_segment=quote.exchange_segment,
                    instrument_token=quote.instrument_token,
                    trading_symbol=quote.trading_symbol,
                    expiry_date=quote.expiry_date,
                    strike_price=quote.strike_price,
                    option_type=quote.option_type,
                    lots=request.lots,
                    lot_size=lot_size,
                    avg_entry_price=fill_price,
                    entry_charges_inr=charges_inr,
                    opened_at_ist=now_ist,
                    tick_size=self._tick_size,
                )
            else:
                new_lots = existing.lots + request.lots
                new_units = new_lots * lot_size
                weighted_avg = (
                    existing.avg_entry_price * existing.quantity_units + turnover_inr
                ) / float(new_units)
                self._positions[request.instrument_token] = PaperPosition(
                    exchange_segment=existing.exchange_segment,
                    instrument_token=existing.instrument_token,
                    trading_symbol=existing.trading_symbol,
                    expiry_date=existing.expiry_date,
                    strike_price=existing.strike_price,
                    option_type=existing.option_type,
                    lots=new_lots,
                    lot_size=lot_size,
                    avg_entry_price=weighted_avg,
                    entry_charges_inr=existing.entry_charges_inr + charges_inr,
                    opened_at_ist=existing.opened_at_ist,
                    tick_size=existing.tick_size,
                )
        else:
            assert existing is not None
            net_credit = turnover_inr - charges_inr
            self._cash_inr += net_credit
            realized_gross_delta = (fill_price - existing.avg_entry_price) * float(qty_units)
            self._realized_gross_pnl_inr += realized_gross_delta
            remaining_lots = existing.lots - request.lots
            if remaining_lots == 0:
                del self._positions[request.instrument_token]
            else:
                frac_remaining = float(remaining_lots) / float(existing.lots)
                self._positions[request.instrument_token] = PaperPosition(
                    exchange_segment=existing.exchange_segment,
                    instrument_token=existing.instrument_token,
                    trading_symbol=existing.trading_symbol,
                    expiry_date=existing.expiry_date,
                    strike_price=existing.strike_price,
                    option_type=existing.option_type,
                    lots=remaining_lots,
                    lot_size=existing.lot_size,
                    avg_entry_price=existing.avg_entry_price,
                    entry_charges_inr=existing.entry_charges_inr * frac_remaining,
                    opened_at_ist=existing.opened_at_ist,
                    tick_size=existing.tick_size,
                )

        self._total_costs_inr += charges_inr

        spot_for_fill = quote.spot_at_tick if quote.spot_at_tick else self._last_spot
        iv, delta, gamma, theta_day, vega_pct = _compute_option_greeks(
            market_price=fill_price,
            spot=spot_for_fill,
            strike=quote.strike_price,
            expiry_date=quote.expiry_date,
            is_call=(quote.option_type == "CE"),
            as_of_ist=now_ist,
            pricing_config=self._pricing_config,
        )

        fill_id = f"KP-{now_ist.strftime('%Y%m%d')}-{self._next_fill_seq:06d}"
        self._next_fill_seq += 1

        fill_record = PaperFillRecord(
            fill_id=fill_id,
            executed_at_ist=now_ist,
            trade_date=now_ist.date(),
            side=request.side,
            exchange_segment=quote.exchange_segment,
            instrument_token=quote.instrument_token,
            trading_symbol=quote.trading_symbol,
            expiry_date=quote.expiry_date,
            strike_price=quote.strike_price,
            option_type=quote.option_type,
            lots=request.lots,
            lot_size=lot_size,
            quantity_units=qty_units,
            fill_price=fill_price,
            quote_bid=quote.bid,
            quote_ask=quote.ask,
            spot_at_fill=spot_for_fill,
            gross_turnover_inr=turnover_inr,
            brokerage_inr=float(cost_breakdown.brokerage_inr),
            stt_inr=float(cost_breakdown.stt_inr),
            exchange_txn_inr=float(cost_breakdown.exchange_txn_inr),
            sebi_turnover_inr=float(cost_breakdown.sebi_turnover_inr),
            stamp_duty_inr=float(cost_breakdown.stamp_duty_inr),
            gst_inr=float(cost_breakdown.gst_inr),
            total_charges_inr=charges_inr,
            cash_after_inr=self._cash_inr,
            realized_gross_pnl_inr=realized_gross_delta,
            implied_vol=iv,
            delta=delta,
            gamma=gamma,
            theta_per_day=theta_day,
            vega_per_pct=vega_pct,
        )
        self._fills.append(fill_record)
        if self._config.persist_on_every_fill:
            self.save_state()

        logger.info(
            "Paper %s %d lots (%d units) %s @ %.2f (charges=Rs %.2f, cash=Rs %.2f)",
            request.side,
            request.lots,
            qty_units,
            quote.trading_symbol,
            fill_price,
            charges_inr,
            self._cash_inr,
        )
        return PaperTradeResult(accepted=True, reason="FILLED", fill=fill_record)

    def valuate_positions(
        self,
        *,
        as_of_ist: datetime | None = None,
    ) -> tuple[OptionValuationSnapshot, ...]:
        """Mark all open positions at liquidation bid price and compute IV/Greeks."""
        eval_time = normalize_naive_ist(
            as_of_ist
            if as_of_ist is not None
            else (self._last_tick_time_ist or datetime.now())
        )
        snapshots: list[OptionValuationSnapshot] = []
        for token, pos in sorted(self._positions.items()):
            quote = self._latest_quotes.get(token)
            mark_source: Literal["BID", "LTP_FALLBACK", "ENTRY_FALLBACK"] = "ENTRY_FALLBACK"
            mark_price = pos.avg_entry_price
            spot_used = self._last_spot
            if quote is not None:
                if quote.spot_at_tick is not None and quote.spot_at_tick > 0.0:
                    spot_used = quote.spot_at_tick
                if math.isfinite(quote.bid) and quote.bid > 0.0:
                    mark_price = quote.bid
                    mark_source = "BID"
                elif math.isfinite(quote.ltp) and quote.ltp > 0.0:
                    mark_price = quote.ltp
                    mark_source = "LTP_FALLBACK"

            market_val = mark_price * float(pos.quantity_units)
            unreal_gross = (mark_price - pos.avg_entry_price) * float(pos.quantity_units)
            iv, delta, gamma, theta_day, vega_pct = _compute_option_greeks(
                market_price=mark_price,
                spot=spot_used,
                strike=pos.strike_price,
                expiry_date=pos.expiry_date,
                is_call=(pos.option_type == "CE"),
                as_of_ist=eval_time,
                pricing_config=self._pricing_config,
            )
            net_delta = delta * float(pos.quantity_units) if delta is not None else None
            snapshots.append(
                OptionValuationSnapshot(
                    instrument_token=pos.instrument_token,
                    trading_symbol=pos.trading_symbol,
                    option_type=pos.option_type,
                    strike_price=pos.strike_price,
                    expiry_date=pos.expiry_date,
                    lots=pos.lots,
                    lot_size=pos.lot_size,
                    avg_entry_price=pos.avg_entry_price,
                    mark_price=mark_price,
                    mark_source=mark_source,
                    market_value_inr=market_val,
                    unrealized_gross_pnl_inr=unreal_gross,
                    spot_used=spot_used,
                    implied_vol=iv,
                    delta=delta,
                    gamma=gamma,
                    theta_per_day=theta_day,
                    vega_per_pct=vega_pct,
                    net_delta_units=net_delta,
                )
            )
        return tuple(snapshots)

    def generate_eod_report(
        self,
        *,
        trade_date: date | None = None,
        as_of_ist: datetime | None = None,
        persist: bool = True,
    ) -> EodReport:
        """Compute and optionally persist end-of-day mark-to-market P&L and Greeks report."""
        eval_time = normalize_naive_ist(
            as_of_ist
            if as_of_ist is not None
            else (self._last_tick_time_ist or datetime.now())
        )
        report_date = trade_date or eval_time.date()
        valuations = self.valuate_positions(as_of_ist=eval_time)
        open_mv = sum(v.market_value_inr for v in valuations)
        unrealized_gross = sum(v.unrealized_gross_pnl_inr for v in valuations)
        equity = self._cash_inr + open_mv
        net_pnl = equity - self._config.starting_cash_inr
        net_delta = sum(v.net_delta_units or 0.0 for v in valuations)

        report = EodReport(
            trade_date=report_date,
            as_of_ist=eval_time,
            starting_cash_inr=self._config.starting_cash_inr,
            ending_cash_inr=self._cash_inr,
            open_market_value_inr=open_mv,
            equity_inr=equity,
            realized_gross_pnl_inr=self._realized_gross_pnl_inr,
            unrealized_gross_pnl_inr=unrealized_gross,
            total_costs_inr=self._total_costs_inr,
            net_pnl_inr=net_pnl,
            total_fills=len(self._fills),
            rejected_requests=self._rejected_requests,
            open_positions_count=len(valuations),
            net_portfolio_delta_units=net_delta,
            positions=valuations,
        )

        if persist:
            self.save_state()
            report_payload: dict[str, Any] = {
                "trade_date": report.trade_date.isoformat(),
                "as_of_ist": report.as_of_ist.isoformat(),
                "starting_cash_inr": report.starting_cash_inr,
                "ending_cash_inr": report.ending_cash_inr,
                "open_market_value_inr": report.open_market_value_inr,
                "equity_inr": report.equity_inr,
                "realized_gross_pnl_inr": report.realized_gross_pnl_inr,
                "unrealized_gross_pnl_inr": report.unrealized_gross_pnl_inr,
                "total_costs_inr": report.total_costs_inr,
                "net_pnl_inr": report.net_pnl_inr,
                "total_fills": report.total_fills,
                "rejected_requests": report.rejected_requests,
                "open_positions_count": report.open_positions_count,
                "net_portfolio_delta_units": report.net_portfolio_delta_units,
                "positions": [
                    {
                        "instrument_token": p.instrument_token,
                        "trading_symbol": p.trading_symbol,
                        "option_type": p.option_type,
                        "strike_price": p.strike_price,
                        "expiry_date": p.expiry_date.isoformat(),
                        "lots": p.lots,
                        "lot_size": p.lot_size,
                        "avg_entry_price": p.avg_entry_price,
                        "mark_price": p.mark_price,
                        "mark_source": p.mark_source,
                        "market_value_inr": p.market_value_inr,
                        "unrealized_gross_pnl_inr": p.unrealized_gross_pnl_inr,
                        "spot_used": p.spot_used,
                        "implied_vol": p.implied_vol,
                        "delta": p.delta,
                        "gamma": p.gamma,
                        "theta_per_day": p.theta_per_day,
                        "vega_per_pct": p.vega_per_pct,
                        "net_delta_units": p.net_delta_units,
                    }
                    for p in valuations
                ],
            }
            out_json = self._state_dir / f"eod_report_{report_date.isoformat()}.json"
            _atomic_write_text(out_json, json.dumps(report_payload, indent=2))
            if valuations:
                pos_df = pl.DataFrame(report_payload["positions"])
                _atomic_write_parquet(
                    self._state_dir / f"eod_positions_{report_date.isoformat()}.parquet",
                    pos_df,
                )
            tot_theta = sum((v.theta_per_day or 0.0) * v.lots * v.lot_size for v in valuations)
            tot_vega = sum((v.vega_per_pct or 0.0) * v.lots * v.lot_size for v in valuations)
            upsert_daily_eod_snapshot(
                self._dashboard_export_dir,
                trade_date=report_date,
                as_of_ist=report.as_of_ist,
                starting_cash_inr=report.starting_cash_inr,
                underlying_spot=self._last_spot,
                cash_inr=report.ending_cash_inr,
                option_mtm_inr=report.open_market_value_inr,
                equity_net_inr=report.equity_inr,
                realized_gross_pnl_cum_inr=report.realized_gross_pnl_inr,
                unrealized_gross_pnl_inr=report.unrealized_gross_pnl_inr,
                total_costs_cum_inr=report.total_costs_inr,
                net_pnl_cum_inr=report.net_pnl_inr,
                open_positions_count=report.open_positions_count,
                primary_open_symbol=valuations[0].trading_symbol if valuations else None,
                net_portfolio_delta_units=report.net_portfolio_delta_units,
                portfolio_theta_per_day_inr=tot_theta,
                portfolio_vega_inr=tot_vega,
            )
            export_dashboard_artifacts(
                self._state_dir,
                output_dir=self._dashboard_export_dir,
                starting_cash_inr=report.starting_cash_inr,
            )

        return report
