"""Pydantic v2, PyArrow, and Polars schemas for volatility forecasts and trading signals."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from enum import StrEnum

import polars as pl
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SignalAction(StrEnum):
    """Discrete strategy signal actions emitted by the research signal layer."""

    ENTER_SHORT_STRADDLE = "ENTER_SHORT_STRADDLE"
    EXIT_PROFIT_TARGET = "EXIT_PROFIT_TARGET"
    EXIT_DTE = "EXIT_DTE"
    EXIT_STOP_LOSS = "EXIT_STOP_LOSS"
    DELTA_HEDGE = "DELTA_HEDGE"
    HOLD = "HOLD"


class VolatilityForecast(BaseModel):
    """Model forecast output pairing forward RV expectations with market IV."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_date: date
    symbol: str = Field(min_length=1, max_length=16)
    model_name: str = Field(min_length=1, max_length=64)
    horizon_days: int = Field(ge=1)
    forecast_rv: float = Field(gt=0.0, le=5.0)
    atm_iv: float = Field(gt=0.0, le=5.0)
    iv_rank: float = Field(ge=0.0, le=100.0)
    iv_rv_spread: float

    @model_validator(mode="after")
    def _validate_spread_consistency(self) -> VolatilityForecast:
        expected = self.atm_iv - self.forecast_rv
        if abs(self.iv_rv_spread - expected) > 1e-9:
            raise ValueError(
                f"iv_rv_spread ({self.iv_rv_spread}) must equal atm_iv - forecast_rv ({expected})."
            )
        return self


class TradingSignal(BaseModel):
    """Validated EOD strategy signal contract passed to the execution/risk interface."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_id: str = Field(min_length=1, max_length=64)
    trade_date: date
    generated_at: datetime
    symbol: str = Field(min_length=1, max_length=16)
    action: SignalAction
    target_expiry: date
    atm_strike: float | None = Field(default=None, gt=0.0)
    iv_rank: float = Field(ge=0.0, le=100.0)
    atm_iv: float = Field(gt=0.0, le=5.0)
    forecast_rv: float = Field(gt=0.0, le=5.0)
    iv_rv_spread: float
    net_portfolio_delta_lots: float
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=256)
    is_synthetic_data: bool = False

    @model_validator(mode="after")
    def _validate_signal_fields(self) -> TradingSignal:
        if self.generated_at.tzinfo is None:
            raise ValueError("generated_at must be timezone-aware.")
        if self.target_expiry < self.trade_date:
            raise ValueError("target_expiry must be >= trade_date.")
        if self.action == SignalAction.ENTER_SHORT_STRADDLE and self.atm_strike is None:
            raise ValueError("ENTER_SHORT_STRADDLE signal must specify atm_strike.")
        expected = self.atm_iv - self.forecast_rv
        if abs(self.iv_rv_spread - expected) > 1e-9:
            raise ValueError("iv_rv_spread must equal atm_iv - forecast_rv.")
        return self


TRADING_SIGNAL_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("signal_id", pa.string(), nullable=False),
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("generated_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("action", pa.string(), nullable=False),
        pa.field("target_expiry", pa.date32(), nullable=False),
        pa.field("atm_strike", pa.float64(), nullable=True),
        pa.field("iv_rank", pa.float64(), nullable=False),
        pa.field("atm_iv", pa.float64(), nullable=False),
        pa.field("forecast_rv", pa.float64(), nullable=False),
        pa.field("iv_rv_spread", pa.float64(), nullable=False),
        pa.field("net_portfolio_delta_lots", pa.float64(), nullable=False),
        pa.field("confidence", pa.float64(), nullable=False),
        pa.field("reason", pa.string(), nullable=False),
        pa.field("is_synthetic_data", pa.bool_(), nullable=False),
    ]
)

TRADING_SIGNAL_POLARS_SCHEMA: pl.Schema = pl.Schema(
    {
        "signal_id": pl.String(),
        "trade_date": pl.Date(),
        "generated_at": pl.Datetime("us", "UTC"),
        "symbol": pl.String(),
        "action": pl.String(),
        "target_expiry": pl.Date(),
        "atm_strike": pl.Float64(),
        "iv_rank": pl.Float64(),
        "atm_iv": pl.Float64(),
        "forecast_rv": pl.Float64(),
        "iv_rv_spread": pl.Float64(),
        "net_portfolio_delta_lots": pl.Float64(),
        "confidence": pl.Float64(),
        "reason": pl.String(),
        "is_synthetic_data": pl.Boolean(),
    }
)


def signals_to_arrow_table(signals: Sequence[TradingSignal]) -> pa.Table:
    """Serialize validated ``TradingSignal`` records to a strongly typed PyArrow Table."""
    rows = [sig.model_dump(mode="python") for sig in signals]
    for row in rows:
        row["action"] = row["action"].value
    return pa.Table.from_pylist(rows, schema=TRADING_SIGNAL_ARROW_SCHEMA)
