"""Standalone read-only Kotak Neo L8 (5x5 depth) market-data collector (schema v2).

Zero imports from the main repository. Strictly DATA ONLY: never imports or calls any
order placement, modify, or cancel API.

Key guarantees (v2):
  1. Safe v2 isolation: writes ONLY to data/kotak_ticks/schema=v2/date=YYYY-MM-DD/
     (ticks_v2.parquet, gaps.jsonl, quality_report.json). Never mixes with legacy v1 rows.
  2. Coverage: two nearest weekly expiries every trading day (no DTE filter), nearest
     future, Nifty 50 spot, India VIX, plus every CE/PE priced Rs 10-80 AND within
     +/-100 pts of ATM. Sticky add-only subscriptions within max_subscriptions (<= 3000).
  3. Dated market hours (market_hours.yaml): effective 2026-12-07 NSE CAS 2.0:
     09:15-15:45 non-expiring, 15:30 expiring index contracts, 15:47 collector stop.
     Uses each contract's own close for time-to-expiry.
  4. Timestamps & staleness: whole-second exchange_time_ist, millisecond received_at_ms
     & received_epoch_ms, quote_age_ms, and is_stale flag.
  5. Reliability: outer reconnect + full sticky resubscribe supervisor, gap logging to
     gaps.jsonl, atomic .tmp->rename Parquet flushes, silent-feed watchdog (CRITICAL log
     + optional ALERT_WEBHOOK_URL).
  6. Separate 1-min candle backfill (index + nearest future + subscribed options) stored
     in data/kotak_candles_backfill/date=YYYY-MM-DD/candles_1min.parquet with
     microstructure_usable=False (never mixed with ticks or OFI/book pressure).
  7. Audited TICK_SCHEMA: flat 5-level L8 bid/ask prices & sizes + JSON depth, LTP,
     cumulative volume, OI, spot, nearest future, India VIX, strike, option type, expiry,
     Black-76 IV/delta/gamma/theta/vega, risk_free_rate, pricing_model_version, and
     explicit greeks_status reason when Greeks are null.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import getpass
import io
import json
import logging
import os
import signal
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from math import erf, exp, isfinite, log, pi, sqrt
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from neo_api_client.neo_api import NeoAPI
from neo_api_client.websocket.feed import SFeedIndex, SFeedScrip, WsToken
from quality_report import generate_quality_report

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
NSE_EPOCH_OFFSET_SECONDS = 315_532_800  # 1980-01-01 vs 1970-01-01
SQRT_2PI = sqrt(2.0 * pi)
SDK_MAX_SUBSCRIPTIONS = 3000
DEFAULT_SCHEMA_VERSION = "v2"
DEFAULT_PRICING_MODEL_VERSION = "black76_v1.0"

_LOT_SIZE_COLS = ("lLotSize", "iLotSize", "pLotSize", "lot_size", "iBnfLotSize")
_TICK_SIZE_COLS = ("dTickSize;", "dTickSize", "iTickSize", "tick_size")
_STRIKE_COLS = ("dStrikePrice;", "dStrikePrice", "strike_price")
_EXCH_SEG_COLS = ("pExchSeg", "pExchange", "exchange_segment")

TICK_SCHEMA: dict[str, pl.DataType] = {
    "schema_version": pl.String(),
    "pricing_model_version": pl.String(),
    "risk_free_rate": pl.Float64(),
    "received_at_ist": pl.Datetime("us"),
    "received_at_ms": pl.Datetime("ms"),
    "received_epoch_ms": pl.Int64(),
    "exchange_time_ist": pl.Datetime("us"),
    "has_exchange_time": pl.Boolean(),
    "quote_age_ms": pl.Int64(),
    "is_stale": pl.Boolean(),
    "trade_date": pl.Date(),
    "instrument_kind": pl.String(),
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "expiry_date": pl.Date(),
    "strike_price": pl.Float64(),
    "option_type": pl.String(),
    "lot_size": pl.Int64(),
    "ltp": pl.Float64(),
    "open_price": pl.Float64(),
    "high_price": pl.Float64(),
    "low_price": pl.Float64(),
    "close_price": pl.Float64(),
    "avg_trade_price": pl.Float64(),
    "last_trade_qty": pl.Int64(),
    "total_traded_value": pl.Float64(),
    "total_buy_qty": pl.Int64(),
    "total_sell_qty": pl.Int64(),
    "spot_at_tick": pl.Float64(),
    "forward_price": pl.Float64(),
    "basis_pts": pl.Float64(),
    "india_vix_at_tick": pl.Float64(),
    "moneyness_pts": pl.Float64(),
    "bid": pl.Float64(),
    "bid_qty": pl.Int64(),
    "bid_orders": pl.Int64(),
    "ask": pl.Float64(),
    "ask_qty": pl.Int64(),
    "ask_orders": pl.Int64(),
    "bid_p1": pl.Float64(),
    "bid_q1": pl.Int64(),
    "bid_p2": pl.Float64(),
    "bid_q2": pl.Int64(),
    "bid_p3": pl.Float64(),
    "bid_q3": pl.Int64(),
    "bid_p4": pl.Float64(),
    "bid_q4": pl.Int64(),
    "bid_p5": pl.Float64(),
    "bid_q5": pl.Int64(),
    "ask_p1": pl.Float64(),
    "ask_q1": pl.Int64(),
    "ask_p2": pl.Float64(),
    "ask_q2": pl.Int64(),
    "ask_p3": pl.Float64(),
    "ask_q3": pl.Int64(),
    "ask_p4": pl.Float64(),
    "ask_q4": pl.Int64(),
    "ask_p5": pl.Float64(),
    "ask_q5": pl.Int64(),
    "spread_pts": pl.Float64(),
    "full_spread_bps": pl.Float64(),
    "book_pressure": pl.Float64(),
    "depth_level": pl.Int64(),
    "depth_bids_json": pl.String(),
    "depth_asks_json": pl.String(),
    "volume": pl.Int64(),
    "open_interest": pl.Int64(),
    "time_to_expiry_years": pl.Float64(),
    "intrinsic_value": pl.Float64(),
    "iv": pl.Float64(),
    "delta": pl.Float64(),
    "gamma": pl.Float64(),
    "vega": pl.Float64(),
    "theta_per_day": pl.Float64(),
    "greeks_status": pl.String(),
    "sequence_no": pl.Int64(),
}

CANDLE_BACKFILL_SCHEMA: dict[str, pl.DataType] = {
    "timestamp_ist": pl.Datetime("us"),
    "trade_date": pl.Date(),
    "exchange_segment": pl.String(),
    "instrument_token": pl.String(),
    "trading_symbol": pl.String(),
    "instrument_kind": pl.String(),
    "interval": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
    "source": pl.String(),
    "microstructure_usable": pl.Boolean(),
    "fetched_at_ist": pl.Datetime("us"),
}

_STOP_REQUESTED = False


@dataclass(frozen=True, slots=True)
class Contract:
    exchange_segment: str
    instrument_token: str
    trading_symbol: str
    option_type: str  # "CE", "PE", or "XX" (future)
    expiry_date: date
    strike_price: float
    lot_size: int
    tick_size: float


@dataclass(frozen=True, slots=True)
class MarketHoursSchedule:
    name: str
    effective_from: date
    effective_to: date | None
    open_ist: str
    non_expiring_close_ist: str
    expiring_index_close_ist: str
    collector_start_ist: str
    collector_stop_ist: str
    is_holiday: bool = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    logging.getLogger("ec2_collector").info("Received signal %s; shutting down cleanly.", signum)


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return dict(data) if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Dated market-hours config helpers
# ---------------------------------------------------------------------------


def load_market_hours(path: Path) -> tuple[list[MarketHoursSchedule], set[date]]:
    raw = load_config(path)
    schedules: list[MarketHoursSchedule] = []
    for item in raw.get("schedules", []):
        eff_from = date.fromisoformat(str(item["effective_from"]))
        eff_to_raw = item.get("effective_to")
        eff_to = date.fromisoformat(str(eff_to_raw)) if eff_to_raw else None
        schedules.append(
            MarketHoursSchedule(
                name=str(item["name"]),
                effective_from=eff_from,
                effective_to=eff_to,
                open_ist=str(item["open_ist"]),
                non_expiring_close_ist=str(item["non_expiring_close_ist"]),
                expiring_index_close_ist=str(item["expiring_index_close_ist"]),
                collector_start_ist=str(item["collector_start_ist"]),
                collector_stop_ist=str(item["collector_stop_ist"]),
            )
        )
    holidays = {date.fromisoformat(str(d)) for d in raw.get("holidays", []) if str(d).strip()}
    return schedules, holidays


def resolve_market_hours(
    schedules_or_tuple: list[MarketHoursSchedule] | tuple[list[MarketHoursSchedule], set[date]],
    trade_date: date,
) -> MarketHoursSchedule:
    if isinstance(schedules_or_tuple, tuple):
        schedules, holidays = schedules_or_tuple
    else:
        schedules, holidays = schedules_or_tuple, set()
    for s in schedules:
        if trade_date >= s.effective_from and (
            s.effective_to is None or trade_date <= s.effective_to
        ):
            return MarketHoursSchedule(
                name=s.name,
                effective_from=s.effective_from,
                effective_to=s.effective_to,
                open_ist=s.open_ist,
                non_expiring_close_ist=s.non_expiring_close_ist,
                expiring_index_close_ist=s.expiring_index_close_ist,
                collector_start_ist=s.collector_start_ist,
                collector_stop_ist=s.collector_stop_ist,
                is_holiday=(trade_date in holidays),
            )
    raise ValueError(f"No market-hours schedule found covering {trade_date.isoformat()}.")


def _hhmm_to_dt(hhmm: str, on_date: date, *, aware: bool = True) -> datetime:
    hh, mm = (int(x) for x in hhmm.split(":", maxsplit=1))
    return datetime(
        on_date.year, on_date.month, on_date.day, hh, mm, tzinfo=IST if aware else None
    )


def contract_expiry_close_ist(
    expiry_date: date,
    trade_date: date,
    schedule: MarketHoursSchedule,
) -> datetime:
    """Return naive IST close datetime for a specific contract's expiry date.

    Effective 2026-12-07 (NSE CAS 2.0): contracts expiring on ``trade_date`` close at
    15:30 IST, while non-expiring index contracts trade until 15:45 IST.
    """
    hhmm = (
        schedule.expiring_index_close_ist
        if expiry_date == trade_date
        else schedule.non_expiring_close_ist
    )
    return _hhmm_to_dt(hhmm, expiry_date, aware=False)


# ---------------------------------------------------------------------------
# Versioned storage path helper (never mixes v1 and v2 rows)
# ---------------------------------------------------------------------------


def v2_day_dir(
    data_dir: Path, trade_date: date, schema_version: str = DEFAULT_SCHEMA_VERSION
) -> Path:
    return data_dir / "kotak_ticks" / f"schema={schema_version}" / f"date={trade_date.isoformat()}"


def backfill_parquet_path(data_dir: Path, trade_date: date) -> Path:
    return (
        data_dir
        / "kotak_candles_backfill"
        / f"date={trade_date.isoformat()}"
        / "candles_1min.parquet"
    )


# ---------------------------------------------------------------------------
# Auth & session helpers
# ---------------------------------------------------------------------------


def _extract_jwt_exp(token: str) -> int | None:
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
    except Exception:
        return None
    raw_exp = payload.get("exp") if isinstance(payload, dict) else None
    return int(raw_exp) if isinstance(raw_exp, (int, float)) else None


def _apply_session_to_sdk(
    client: Any,
    *,
    trading_token: str,
    trading_sid: str,
    ucc: str,
    base_url: str | None = None,
    feed_url: str | None = None,
    data_center: str | None = None,
) -> None:
    configs: list[Any] = []
    direct_cfg = getattr(client, "configuration", None)
    if direct_cfg is not None:
        configs.append(direct_cfg)
    api_client = getattr(client, "api_client", None)
    api_cfg = getattr(api_client, "configuration", None) if api_client is not None else None
    if api_cfg is not None and api_cfg is not direct_cfg:
        configs.append(api_cfg)
    for cfg in configs:
        cfg.edit_token = trading_token
        cfg.edit_sid = trading_sid
        cfg.ucc = ucc
        if base_url:
            cfg.base_url = base_url.rstrip("/")
        if feed_url:
            cfg.feed_url = feed_url
        if data_center:
            cfg.data_center = data_center
    if api_client is not None:
        rest_client = getattr(api_client, "rest_client", None)
        session = getattr(rest_client, "session", None)
        headers = getattr(session, "headers", None)
        if headers is not None and hasattr(headers, "update"):
            headers.update({"Auth": trading_token, "Sid": trading_sid})


def _restore_cached_session(
    client: Any,
    session_path: Path,
    *,
    expected_ucc: str,
    min_remaining_sec: int = 60,
) -> bool:
    if not session_path.exists():
        return False
    try:
        saved = json.loads(session_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(saved, dict):
        return False
    token = str(saved.get("trading_token") or "").strip()
    sid = str(saved.get("trading_sid") or "").strip()
    saved_ucc = str(saved.get("ucc") or "").strip()
    if not (token and sid):
        return False
    if saved_ucc and saved_ucc != expected_ucc:
        return False
    raw_exp = saved.get("expires_at_epoch")
    exp = int(raw_exp) if isinstance(raw_exp, (int, float)) else _extract_jwt_exp(token)
    if exp is not None and exp <= int(time.time()) + min_remaining_sec:
        return False
    _apply_session_to_sdk(
        client,
        trading_token=token,
        trading_sid=sid,
        ucc=expected_ucc,
        base_url=str(saved.get("base_url") or "") or None,
        feed_url=str(saved.get("feed_url") or "") or None,
        data_center=str(saved.get("data_center") or "") or None,
    )
    return True


def _save_cached_session(
    session_path: Path,
    *,
    trading_token: str,
    trading_sid: str,
    ucc: str,
    base_url: str | None,
    feed_url: str | None,
    data_center: str | None,
) -> None:
    session_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "trading_token": trading_token,
        "trading_sid": trading_sid,
        "base_url": base_url,
        "feed_url": feed_url,
        "data_center": data_center,
        "expires_at_epoch": _extract_jwt_exp(trading_token),
        "ucc": ucc,
    }
    tmp = session_path.with_suffix(f"{session_path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(session_path)
    with contextlib.suppress(OSError):
        os.chmod(session_path, 0o600)


# ---------------------------------------------------------------------------
# Black-76 forward-price IV & Greeks with explicit failure reason
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / SQRT_2PI


def _black76_price_and_greeks(
    forward: float,
    strike: float,
    t_years: float,
    r: float,
    sigma: float,
    opt_type: str,
) -> tuple[float, float, float, float, float]:
    sqrt_t = sqrt(t_years)
    d1 = (log(forward / strike) + 0.5 * sigma * sigma * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = exp(-r * t_years)
    pdf_d1 = _norm_pdf(d1)
    if opt_type == "CE":
        price = disc * (forward * _norm_cdf(d1) - strike * _norm_cdf(d2))
        delta = disc * _norm_cdf(d1)
    else:
        price = disc * (strike * _norm_cdf(-d2) - forward * _norm_cdf(-d1))
        delta = disc * (_norm_cdf(d1) - 1.0)
    gamma = disc * pdf_d1 / (forward * sigma * sqrt_t)
    vega = disc * forward * pdf_d1 * sqrt_t
    theta_ann = -(disc * forward * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * price
    return price, delta, gamma, vega, theta_ann / 365.0


def compute_option_iv_and_greeks(
    *,
    market_price: float,
    spot: float,
    strike: float,
    expiry_close_ist: datetime,
    now_ist: datetime,
    opt_type: str,
    r: float = 0.065,
    forward_price: float | None = None,
) -> tuple[
    float | None, float | None, float | None, float | None, float | None, float, float, str
]:
    """Return (iv, delta, gamma, vega, theta_per_day, t_years, intrinsic, status)."""
    secs_left = max(60.0, (expiry_close_ist - now_ist).total_seconds())
    t_years = secs_left / (365.0 * 86400.0)
    fwd = forward_price if (forward_price is not None and forward_price > 0.0) else spot
    disc = exp(-r * t_years)
    intrinsic = (
        disc * max(0.0, fwd - strike) if opt_type == "CE" else disc * max(0.0, strike - fwd)
    )
    t_r = round(t_years, 8)
    i_r = round(intrinsic, 4)
    if fwd <= 0.0 or strike <= 0.0:
        return None, None, None, None, None, t_r, i_r, "no_spot_or_forward"
    if market_price <= 0.05 or not isfinite(market_price):
        return None, None, None, None, None, t_r, i_r, "invalid_market_price"
    if market_price <= intrinsic + 1e-4:
        return None, None, None, None, None, t_r, i_r, "below_intrinsic"

    lo, hi = 0.01, 5.0
    p_lo = _black76_price_and_greeks(fwd, strike, t_years, r, lo, opt_type)[0]
    p_hi = _black76_price_and_greeks(fwd, strike, t_years, r, hi, opt_type)[0]
    if market_price < p_lo or market_price > p_hi:
        return None, None, None, None, None, t_r, i_r, "out_of_solver_bounds"

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p_mid = _black76_price_and_greeks(fwd, strike, t_years, r, mid, opt_type)[0]
        if abs(p_mid - market_price) < 1e-4:
            lo = hi = mid
            break
        if p_mid < market_price:
            lo = mid
        else:
            hi = mid

    iv = 0.5 * (lo + hi)
    _, delta, gamma, vega, theta_day = _black76_price_and_greeks(
        fwd, strike, t_years, r, iv, opt_type
    )
    return (
        round(iv, 6),
        round(delta, 6),
        round(gamma, 8),
        round(vega, 6),
        round(theta_day, 6),
        round(t_years, 8),
        round(intrinsic, 4),
        "OK",
    )


# ---------------------------------------------------------------------------
# Scrip master & sticky strike selection (2 nearest expiries, Rs 10-80 + +/-100 ATM)
# ---------------------------------------------------------------------------


def _pick_col(cols: set[str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def _parse_nse_expiry(raw_val: Any) -> date:
    text = str(raw_val).strip()
    try:
        epoch = int(float(text))
        if epoch < 1_600_000_000:
            epoch += NSE_EPOCH_OFFSET_SECONDS
        return datetime.fromtimestamp(epoch, tz=UTC).date()
    except ValueError:
        pass
    for fmt in ("%d%b%Y", "%Y-%m-%d", "%d-%m-%Y", "%d-%b-%Y"):
        with contextlib.suppress(ValueError):
            return datetime.strptime(text, fmt).date()
    raise ValueError(f"Unrecognized pExpiryDate: {text!r}")


def fetch_nifty_scrip_master(
    client: Any,
    *,
    data_dir: Path,
    today_ist: date,
    log: logging.Logger,
) -> list[Contract]:
    cache_path = (
        data_dir / "kotak_scrip_master" / f"date={today_ist.isoformat()}" / "nifty_nse_fo.parquet"
    )
    if cache_path.exists():
        df = pl.read_parquet(cache_path)
        log.info("Loaded cached scrip master (%d contracts) from %s.", df.height, cache_path)
    else:
        payload = client.scrip_master(exchange_segment="nse_fo")
        urls: list[str] = []
        if isinstance(payload, str) and payload.strip():
            urls = [payload.strip()]
        elif isinstance(payload, dict):
            data = payload.get("data", payload)
            paths = data.get("filesPaths") if isinstance(data, dict) else None
            if isinstance(paths, list):
                urls = [str(u).strip() for u in paths if str(u).strip()]
        if not urls:
            raise RuntimeError(f"No scrip_master CSV URLs returned: {type(payload)}")
        log.info("Downloading nse_fo scrip master CSV...")
        with urllib.request.urlopen(urls[0], timeout=30) as resp:
            csv_text = resp.read().decode("utf-8", errors="replace")
        raw_df = pl.read_csv(io.StringIO(csv_text), infer_schema=False)
        raw_df = raw_df.rename({c: c.strip() for c in raw_df.columns})
        cols = set(raw_df.columns)
        strike_col = _pick_col(cols, _STRIKE_COLS)
        lot_col = _pick_col(cols, _LOT_SIZE_COLS)
        tick_col = _pick_col(cols, _TICK_SIZE_COLS)
        exch_col = _pick_col(cols, _EXCH_SEG_COLS)
        if not strike_col or not lot_col:
            raise RuntimeError(f"Missing strike/lot columns in scrip master: {sorted(cols)}")
        filtered = raw_df.filter(
            pl.col("pSymbolName").cast(pl.String).str.strip_chars().str.to_uppercase() == "NIFTY"
        ).filter(
            pl.col("pOptionType")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .is_in(["CE", "PE", "XX"])
        )
        raw_strikes = filtered.get_column(strike_col).cast(pl.Float64, strict=False).drop_nulls()
        med_val = raw_strikes.median()
        med = float(med_val) if isinstance(med_val, (int, float)) else 0.0
        rows: list[dict[str, Any]] = []
        for r in filtered.iter_rows(named=True):
            opt_type = str(r["pOptionType"]).strip().upper()
            raw_s = r.get(strike_col)
            strike = 0.0
            if raw_s is not None and str(raw_s).strip():
                strike = float(str(raw_s))
                if strike_col == "dStrikePrice;" or (
                    strike_col == "dStrikePrice" and med >= 500_000
                ):
                    strike /= 100.0
            lot_size = int(float(str(r[lot_col])))
            tick_size = 0.05
            if tick_col and r.get(tick_col):
                tv = float(str(r[tick_col]))
                if tv > 0:
                    tick_size = tv / 100.0 if tick_col == "dTickSize;" and tv >= 1.0 else tv
            exch = str(r[exch_col]).strip().lower() if exch_col and r.get(exch_col) else "nse_fo"
            rows.append(
                {
                    "exchange_segment": exch,
                    "instrument_token": str(r["pSymbol"]).strip(),
                    "trading_symbol": str(r["pTrdSymbol"]).strip(),
                    "option_type": opt_type,
                    "expiry_date": _parse_nse_expiry(r["pExpiryDate"]),
                    "strike_price": max(0.0, strike),
                    "lot_size": lot_size,
                    "tick_size": tick_size,
                }
            )
        df = pl.DataFrame(rows)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp")
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(cache_path)
        log.info("Saved scrip master (%d NIFTY contracts) to %s.", df.height, cache_path)

    return [
        Contract(
            exchange_segment=str(r["exchange_segment"]),
            instrument_token=str(r["instrument_token"]),
            trading_symbol=str(r["trading_symbol"]),
            option_type=str(r["option_type"]),
            expiry_date=r["expiry_date"],
            strike_price=float(r["strike_price"]),
            lot_size=int(r["lot_size"]),
            tick_size=float(r["tick_size"]),
        )
        for r in df.iter_rows(named=True)
    ]


def fetch_quotes_by_token(
    client: Any,
    contracts: Sequence[Contract],
    *,
    batch_size: int = 40,
    batch_sleep_seconds: float = 1.0,
    log: logging.Logger | None = None,
) -> dict[str, float]:
    """Batch-poll REST quotes (max 50 tokens/call) with rate-limit pacing."""
    prices: dict[str, float] = {}
    for i in range(0, len(contracts), batch_size):
        if i > 0 and batch_sleep_seconds > 0:
            time.sleep(batch_sleep_seconds)
        chunk = contracts[i : i + batch_size]
        req = [
            {"instrument_token": c.instrument_token, "exchange_segment": c.exchange_segment}
            for c in chunk
        ]
        try:
            raw = client.quotes(instrument_tokens=req, quote_type="all")
        except Exception as exc:
            msg = str(exc).lower()
            if log:
                log.warning("REST quotes batch failed (%s); continuing.", exc)
            if "429" in msg or "too many request" in msg:
                break
            continue
        items = (
            raw
            if isinstance(raw, list)
            else raw.get("data", [])
            if isinstance(raw, dict)
            else []
        )
        if isinstance(raw, dict) and (raw.get("error") is True or "429" in str(raw)):
            if log:
                log.warning("REST quotes rate-limited; stopping re-check early.")
            break
        if isinstance(items, dict):
            items = [items]
        for item in items:
            if not isinstance(item, dict):
                continue
            tok = str(
                item.get("exchange_token")
                or item.get("instrument_token")
                or item.get("tk")
                or ""
            ).strip()
            if not tok:
                continue
            ltp = _nonneg_float(item.get("ltp") or item.get("last_traded_price") or item.get("lp"))
            if ltp > 0.0:
                prices[tok] = ltp
    return prices


def select_sticky_universe(
    all_contracts: Sequence[Contract],
    *,
    existing_map: dict[str, Contract],
    spot: float,
    today_ist: date,
    option_prices: dict[str, float],
    num_expiries: int = 2,
    premium_min_inr: float = 10.0,
    premium_max_inr: float = 80.0,
    atm_band_points: float = 100.0,
    max_subscriptions: int = 1000,
    reserved_index_tokens: int = 2,  # Nifty 50 + India VIX
) -> list[Contract]:
    """Return NEW contracts to add (sticky: never removes anything in existing_map).

    Collects:
      - Nearest live NIFTY future
      - Two nearest weekly expiries every trading day (no DTE filter)
      - Every CE/PE in those expiries priced in [premium_min_inr, premium_max_inr]
        OR within +/- atm_band_points of spot.
    Respects min(max_subscriptions, SDK_MAX_SUBSCRIPTIONS).
    """
    cap = min(max_subscriptions, SDK_MAX_SUBSCRIPTIONS)
    remaining_budget = max(0, cap - reserved_index_tokens - len(existing_map))
    if remaining_budget == 0:
        return []

    candidates: list[Contract] = []
    live_futs = sorted(
        [c for c in all_contracts if c.option_type == "XX" and c.expiry_date >= today_ist],
        key=lambda c: c.expiry_date,
    )
    if live_futs and live_futs[0].instrument_token not in existing_map:
        candidates.append(live_futs[0])

    expiries = sorted(
        {
            c.expiry_date
            for c in all_contracts
            if c.option_type in {"CE", "PE"} and c.expiry_date >= today_ist
        }
    )[: max(1, num_expiries)]
    exp_set = set(expiries)

    opts: list[Contract] = []
    for c in all_contracts:
        if c.option_type not in {"CE", "PE"} or c.expiry_date not in exp_set:
            continue
        if c.instrument_token in existing_map:
            continue
        in_atm = abs(c.strike_price - spot) <= atm_band_points
        px = option_prices.get(c.instrument_token)
        in_prem = px is not None and premium_min_inr <= px <= premium_max_inr
        if in_atm or in_prem:
            opts.append(c)

    # Prioritize ATM strikes first, then nearest expiry & closest strike
    opts.sort(
        key=lambda c: (
            0 if abs(c.strike_price - spot) <= atm_band_points else 1,
            c.expiry_date,
            abs(c.strike_price - spot),
            c.option_type,
        )
    )
    candidates.extend(opts)
    return candidates[:remaining_budget]


def fetch_initial_spot(client: Any, log: logging.Logger) -> float | None:
    try:
        raw = client.quotes(
            instrument_tokens=[{"instrument_token": "Nifty 50", "exchange_segment": "nse_cm"}],
            quote_type="all",
        )
        items = raw if isinstance(raw, list) else raw.get("data", [])
        if isinstance(items, dict):
            items = [items]
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("ltp", "last_traded_price", "lp", "c", "close"):
                val = item.get(key)
                if val is not None:
                    fval = float(val)
                    if isfinite(fval) and fval > 0:
                        return fval
    except Exception as exc:
        log.warning("Initial REST spot lookup failed (%s).", exc)
    return None


# ---------------------------------------------------------------------------
# Separate 1-minute candle backfill (never mixed with ticks / OFI / book pressure)
# ---------------------------------------------------------------------------


def _parse_candle_ts(raw_ts: Any) -> datetime:
    text = str(raw_ts).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
        return dt.astimezone(IST).replace(tzinfo=None) if dt.tzinfo else dt
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            with contextlib.suppress(ValueError):
                return datetime.strptime(text, fmt)
    raise ValueError(f"Unrecognized candle timestamp: {raw_ts!r}")


def backfill_today_candles(
    client: Any,
    *,
    data_dir: Path,
    today_ist: date,
    contracts: Sequence[Contract],
    include_options: bool,
    sleep_seconds: float,
    log: logging.Logger,
) -> Path | None:
    targets: list[tuple[str, str, str, str]] = [("nse_cm", "Nifty 50", "NIFTY 50", "SPOT")]
    for c in contracts:
        if c.option_type == "XX":
            targets.append((c.exchange_segment, c.instrument_token, c.trading_symbol, "FUTURE"))
        elif include_options and c.option_type in {"CE", "PE"}:
            targets.append((c.exchange_segment, c.instrument_token, c.trading_symbol, "OPTION"))

    fetched_at = datetime.now(tz=IST).replace(tzinfo=None)
    day_str = today_ist.isoformat()
    records: list[dict[str, Any]] = []

    for idx, (seg, tok, sym, kind) in enumerate(targets):
        if idx > 0 and sleep_seconds > 0:
            time.sleep(sleep_seconds)
        try:
            payload = client.historical_data(
                neosymbol=f"{seg}|{tok}",
                interval="1min",
                from_date=day_str,
                to_date=day_str,
            )
            data = payload.get("data", payload) if isinstance(payload, dict) else payload
            raw_rows = (
                data.get("candles", data.get("result", []))
                if isinstance(data, dict)
                else (data if isinstance(data, list) else [])
            )
            if not isinstance(raw_rows, list):
                raw_rows = []
            for item in raw_rows:
                if not isinstance(item, (list, tuple)) or len(item) < 5:
                    continue
                records.append(
                    {
                        "timestamp_ist": _parse_candle_ts(item[0]),
                        "trade_date": today_ist,
                        "exchange_segment": seg,
                        "instrument_token": tok,
                        "trading_symbol": sym,
                        "instrument_kind": kind,
                        "interval": "1min",
                        "open": float(item[1]),
                        "high": float(item[2]),
                        "low": float(item[3]),
                        "close": float(item[4]),
                        "volume": (
                            int(float(item[5]))
                            if len(item) > 5 and item[5] is not None
                            else 0
                        ),
                        "source": "rest_1min_backfill",
                        "microstructure_usable": False,
                        "fetched_at_ist": fetched_at,
                    }
                )
        except Exception as exc:
            log.warning("Backfill skipped for %s (%s): %s", sym, kind, exc)

    if not records:
        return None
    out_path = backfill_parquet_path(data_dir, today_ist)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    pl.DataFrame(records, schema=CANDLE_BACKFILL_SCHEMA).write_parquet(tmp, compression="zstd")
    tmp.replace(out_path)
    log.info("Saved separate 1-min candle backfill (%d rows) to %s.", len(records), out_path)
    return out_path


# ---------------------------------------------------------------------------
# Normalization, staleness, atomic flush, gap log, and alerting
# ---------------------------------------------------------------------------


def _nonneg_float(val: Any) -> float:
    try:
        f = float(val)
        return f if isfinite(f) and f >= 0.0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _nonneg_int(val: Any) -> int:
    try:
        return max(0, int(float(val)))
    except (TypeError, ValueError):
        return 0


def _parse_exch_time(raw: Any, fallback_ist: datetime) -> tuple[datetime, bool]:
    if raw is None:
        return fallback_ist, False
    try:
        epoch = int(float(raw))
        if epoch <= 0:
            return fallback_ist, False
        if epoch > 10**12:
            epoch //= 1000
        dt = datetime.fromtimestamp(epoch, tz=UTC).astimezone(IST).replace(tzinfo=None)
        return dt, True
    except (TypeError, ValueError, OSError):
        return fallback_ist, False


def _depth_json(levels: Any) -> str | None:
    if not levels:
        return None
    return json.dumps(
        [
            [_nonneg_float(lvl.price), _nonneg_int(lvl.quantity), _nonneg_int(lvl.orders)]
            for lvl in levels
        ],
        separators=(",", ":"),
    )


def _flatten_5_levels(levels: Any, prefix: str) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    seq = list(levels or ())
    for idx in range(1, 6):
        if idx - 1 < len(seq):
            out[f"{prefix}_p{idx}"] = _nonneg_float(seq[idx - 1].price)
            out[f"{prefix}_q{idx}"] = _nonneg_int(seq[idx - 1].quantity)
        else:
            out[f"{prefix}_p{idx}"] = 0.0
            out[f"{prefix}_q{idx}"] = 0
    return out


def _book_pressure(bids: Any, asks: Any) -> float:
    bvol = sum(_nonneg_int(lvl.quantity) for lvl in (bids or ()))
    avol = sum(_nonneg_int(lvl.quantity) for lvl in (asks or ()))
    denom = bvol + avol
    return round((bvol - avol) / denom, 6) if denom > 0 else 0.0


def evaluate_quote_staleness(
    *,
    received_at_ist: datetime,
    exchange_time_ist: datetime,
    has_exchange_time: bool,
    stale_after_ms: int,
    is_option_or_future: bool,
    bid: float,
    ask: float,
) -> tuple[int, bool]:
    age_ms = int((received_at_ist - exchange_time_ist).total_seconds() * 1000.0)
    if not has_exchange_time:
        return age_ms, True
    if abs(age_ms) > stale_after_ms:
        return age_ms, True
    if is_option_or_future and (bid <= 0.0 or ask <= 0.0 or ask < bid):
        return age_ms, True
    return age_ms, False


def flush_chunk(rows: list[dict[str, Any]], parts_dir: Path) -> Path | None:
    if not rows:
        return None
    parts_dir.mkdir(parents=True, exist_ok=True)
    final_path = parts_dir / f"part-{time.time_ns()}.parquet"
    tmp_path = final_path.with_suffix(".parquet.tmp")
    pl.DataFrame(rows, schema=TICK_SCHEMA).write_parquet(tmp_path, compression="zstd")
    tmp_path.replace(final_path)
    return final_path


def _count_parquet_rows_streaming(source: str) -> int:
    return int(
        pl.scan_parquet(source).select(pl.len().alias("n")).collect(engine="streaming")["n"][0]
    )


def compact_day(day_dir: Path, *, delete_parts_after_verify: bool = False) -> Path | None:
    parts_dir = day_dir / "parts"
    part_files = (
        sorted(p for p in parts_dir.glob("part-*.parquet") if p.is_file())
        if parts_dir.exists()
        else []
    )
    if not part_files:
        return None
    out_path = day_dir / "ticks_v2.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    parts_glob = str(parts_dir / "part-*.parquet")
    existing_rows = _count_parquet_rows_streaming(str(out_path)) if out_path.exists() else 0
    parts_rows = _count_parquet_rows_streaming(parts_glob)

    parts_lf = pl.scan_parquet(parts_glob)
    if out_path.exists() and existing_rows > 0:
        combined_lf = pl.concat(
            [pl.scan_parquet(str(out_path)), parts_lf],
            how="diagonal_relaxed",
        )
    else:
        combined_lf = parts_lf
    combined_lf.sink_parquet(str(tmp_path), compression="zstd")
    tmp_path.replace(out_path)

    if delete_parts_after_verify:
        expected_rows = existing_rows + parts_rows
        actual_rows = _count_parquet_rows_streaming(str(out_path))
        if actual_rows > 0 and actual_rows == expected_rows:
            for p in part_files:
                with contextlib.suppress(OSError):
                    p.unlink()
            for tmp_part in parts_dir.glob("*.tmp"):
                with contextlib.suppress(OSError):
                    tmp_part.unlink()
            with contextlib.suppress(OSError):
                parts_dir.rmdir()
        else:
            logging.getLogger("ec2_collector").critical(
                "Keeping parts/ because compacted row count mismatch: actual=%d expected=%d",
                actual_rows,
                expected_rows,
            )
    return out_path


def append_gap_event(
    gaps_path: Path,
    *,
    gap_start_ist: datetime,
    gap_end_ist: datetime,
    reason: str,
) -> dict[str, Any]:
    duration_ms = int(max(0.0, (gap_end_ist - gap_start_ist).total_seconds() * 1000.0))
    event = {
        "gap_start_ist": gap_start_ist.isoformat(),
        "gap_end_ist": gap_end_ist.isoformat(),
        "duration_ms": duration_ms,
        "reason": reason,
    }
    gaps_path.parent.mkdir(parents=True, exist_ok=True)
    with gaps_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    return event


def emit_alert(
    message: str,
    *,
    log: logging.Logger,
    webhook_url: str | None = None,
) -> None:
    log.critical("ALERT: %s", message)
    if not webhook_url:
        return
    try:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps({"text": message, "content": message}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as exc:
        log.warning("Alert webhook delivery failed: %s", exc)


# ---------------------------------------------------------------------------
# Async reconnect + sticky resubscribe supervisor loop
# ---------------------------------------------------------------------------


async def _stream_with_supervisor(
    client: Any,
    *,
    all_contracts: list[Contract],
    contracts_map: dict[str, Contract],
    today_ist: date,
    schedule: MarketHoursSchedule,
    initial_spot: float,
    day_dir: Path,
    parts_dir: Path,
    stop_at: datetime,
    flush_interval: float,
    summary_interval: float,
    price_recheck_interval: float,
    band_shift_pts: float,
    num_expiries: int,
    premium_min_inr: float,
    premium_max_inr: float,
    atm_band_points: float,
    max_subscriptions: int,
    risk_free_rate: float,
    pricing_model_version: str,
    schema_version: str,
    stale_after_ms: int,
    silence_gap_seconds: float,
    alert_no_ticks_seconds: float,
    reconnect_delay: float,
    reconnect_max_delay: float,
    reconnect_max_attempts: int,
    webhook_url: str | None,
    log: logging.Logger,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
) -> tuple[int, int]:
    """Stream with outer reconnect + full sticky resubscribe, gap logging, and alerts."""
    gaps_path = day_dir / "gaps.jsonl"
    market_open_dt = _hhmm_to_dt(schedule.open_ist, today_ist, aware=True)
    market_close_dt = _hhmm_to_dt(schedule.non_expiring_close_ist, today_ist, aware=True)
    buffer: list[dict[str, Any]] = []
    latest_spot = initial_spot
    latest_future: float | None = None
    latest_vix: float | None = None
    band_anchor_spot = initial_spot
    seq = 0
    total_saved = 0
    opt_with_iv = 0
    attempt = 0
    last_flush = time.monotonic()
    last_summary = time.monotonic()
    last_recheck = time.monotonic()
    last_tick_mono = time.monotonic()
    last_tick_ist = datetime.now(tz=UTC).astimezone(IST).replace(tzinfo=None)
    last_alert_mono = 0.0
    last_atm_note = "n/a"

    def _in_active_market() -> bool:
        now = datetime.now(tz=IST)
        return (not schedule.is_holiday) and (market_open_dt <= now <= market_close_dt)

    async def _watchdog() -> None:
        nonlocal last_alert_mono
        while not _STOP_REQUESTED and datetime.now(tz=IST) < stop_at:
            await sleep_fn(5.0)
            if not _in_active_market():
                continue
            now_m = time.monotonic()
            silent_for = now_m - last_tick_mono
            if silent_for >= alert_no_ticks_seconds and (now_m - last_alert_mono) >= 60.0:
                emit_alert(
                    f"No ticks received for {silent_for:.1f}s during market hours on {today_ist}.",
                    log=log,
                    webhook_url=webhook_url,
                )
                last_alert_mono = now_m

    watchdog_task = asyncio.create_task(_watchdog())
    try:
        while not _STOP_REQUESTED and datetime.now(tz=IST) < stop_at:
            disconnect_started: datetime | None = None
            try:
                async with client.create_websocket(
                    max_subscriptions=min(max_subscriptions, SDK_MAX_SUBSCRIPTIONS)
                ) as ws:
                    await ws.subscribe_index([WsToken("nse_cm", "Nifty 50")])
                    with contextlib.suppress(Exception):
                        await ws.subscribe_index([WsToken("nse_cm", "India VIX")])
                    all_tokens = [
                        WsToken(c.exchange_segment, c.instrument_token)
                        for c in contracts_map.values()
                    ]
                    if all_tokens:
                        await ws.subscribe_depth(all_tokens)
                    log.info(
                        "WS connected & subscribed: Nifty 50 + India VIX + %d F&O (attempt=%d).",
                        len(all_tokens),
                        attempt,
                    )
                    attempt = 0

                    async for msg in ws:
                        now_aware = datetime.now(tz=UTC).astimezone(IST)
                        now_ist = now_aware.replace(tzinfo=None)
                        now_epoch_ms = int(now_aware.timestamp() * 1000.0)
                        now_mono = time.monotonic()

                        # Log silence gap between consecutive ticks
                        gap_sec = now_mono - last_tick_mono
                        if seq > 0 and gap_sec > silence_gap_seconds:
                            append_gap_event(
                                gaps_path,
                                gap_start_ist=last_tick_ist,
                                gap_end_ist=now_ist,
                                reason="tick_silence",
                            )
                        last_tick_mono = now_mono
                        last_tick_ist = now_ist
                        seq += 1
                        row: dict[str, Any] | None = None

                        if isinstance(msg, SFeedIndex):
                            ltp = _nonneg_float(msg.last_traded_price) or _nonneg_float(
                                msg.close_price
                            )
                            sym = str(msg.trading_symbol or msg.name or "Nifty 50").strip()
                            tok = str(msg.instrument_token or sym).strip()
                            is_vix = "vix" in sym.lower() or "vix" in tok.lower()
                            if is_vix:
                                if ltp > 0:
                                    latest_vix = ltp
                                kind = "VIX"
                            else:
                                if ltp > 0:
                                    latest_spot = ltp
                                kind = "SPOT"
                            exch_dt, has_exch = _parse_exch_time(msg.last_trade_time, now_ist)
                            age_ms, is_stale = evaluate_quote_staleness(
                                received_at_ist=now_ist,
                                exchange_time_ist=exch_dt,
                                has_exchange_time=has_exch,
                                stale_after_ms=stale_after_ms,
                                is_option_or_future=False,
                                bid=0.0,
                                ask=0.0,
                            )
                            basis = (
                                round(latest_future - latest_spot, 4)
                                if (latest_future is not None and latest_spot > 0)
                                else None
                            )
                            row = {
                                "schema_version": schema_version,
                                "pricing_model_version": pricing_model_version,
                                "risk_free_rate": risk_free_rate,
                                "received_at_ist": now_ist,
                                "received_at_ms": now_ist,
                                "received_epoch_ms": now_epoch_ms,
                                "exchange_time_ist": exch_dt,
                                "has_exchange_time": has_exch,
                                "quote_age_ms": age_ms,
                                "is_stale": is_stale,
                                "trade_date": now_ist.date(),
                                "instrument_kind": kind,
                                "exchange_segment": (msg.exchange_segment or "nse_cm")
                                .strip()
                                .lower(),
                                "instrument_token": tok,
                                "trading_symbol": sym,
                                "expiry_date": None,
                                "strike_price": None,
                                "option_type": None,
                                "lot_size": None,
                                "ltp": ltp,
                                "open_price": _nonneg_float(getattr(msg, "open_price", 0.0)),
                                "high_price": _nonneg_float(getattr(msg, "high_price", 0.0)),
                                "low_price": _nonneg_float(getattr(msg, "low_price", 0.0)),
                                "close_price": _nonneg_float(getattr(msg, "close_price", 0.0)),
                                "avg_trade_price": 0.0,
                                "last_trade_qty": 0,
                                "total_traded_value": 0.0,
                                "total_buy_qty": 0,
                                "total_sell_qty": 0,
                                "spot_at_tick": latest_spot,
                                "forward_price": latest_future,
                                "basis_pts": basis,
                                "india_vix_at_tick": latest_vix,
                                "moneyness_pts": None,
                                "bid": 0.0,
                                "bid_qty": 0,
                                "bid_orders": 0,
                                "ask": 0.0,
                                "ask_qty": 0,
                                "ask_orders": 0,
                                **_flatten_5_levels((), "bid"),
                                **_flatten_5_levels((), "ask"),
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
                                "sequence_no": seq,
                            }
                            need_recheck = (
                                kind == "SPOT"
                                and (
                                    abs(latest_spot - band_anchor_spot) >= band_shift_pts
                                    or (now_mono - last_recheck) >= price_recheck_interval
                                )
                            )
                            if need_recheck:
                                last_recheck = now_mono
                                band_anchor_spot = latest_spot
                                exp_set = set(
                                    sorted(
                                        {
                                            c.expiry_date
                                            for c in all_contracts
                                            if c.option_type in {"CE", "PE"}
                                            and c.expiry_date >= today_ist
                                        }
                                    )[: max(1, num_expiries)]
                                )
                                unsub_opts = [
                                    c
                                    for c in all_contracts
                                    if c.option_type in {"CE", "PE"}
                                    and c.expiry_date in exp_set
                                    and abs(c.strike_price - latest_spot) <= 1500.0
                                    and c.instrument_token not in contracts_map
                                ]
                                opt_prices = await asyncio.to_thread(
                                    fetch_quotes_by_token, client, unsub_opts
                                )
                                to_add = select_sticky_universe(
                                    all_contracts,
                                    existing_map=contracts_map,
                                    spot=latest_spot,
                                    today_ist=today_ist,
                                    option_prices=opt_prices,
                                    num_expiries=num_expiries,
                                    premium_min_inr=premium_min_inr,
                                    premium_max_inr=premium_max_inr,
                                    atm_band_points=atm_band_points,
                                    max_subscriptions=max_subscriptions,
                                )
                                if to_add:
                                    add_tokens = [
                                        WsToken(c.exchange_segment, c.instrument_token)
                                        for c in to_add
                                    ]
                                    await ws.subscribe_depth(add_tokens)
                                    for added_c in to_add:
                                        contracts_map[added_c.instrument_token] = added_c
                                    log.info(
                                        "Sticky expand @ spot=%.2f: +%d contracts (total=%d).",
                                        latest_spot,
                                        len(to_add),
                                        len(contracts_map),
                                    )
                        elif isinstance(msg, SFeedScrip):
                            tok = str(msg.instrument_token or "").strip()
                            c = contracts_map.get(tok)
                            if c is not None:
                                raw_exch = (
                                    msg.last_update_time
                                    if msg.last_update_time is not None
                                    else msg.last_trade_time
                                )
                                exch_dt, has_exch = _parse_exch_time(raw_exch, now_ist)
                                best_bid = _nonneg_float(msg.buy[0].price) if msg.buy else 0.0
                                best_bid_qty = _nonneg_int(msg.buy[0].quantity) if msg.buy else 0
                                best_bid_ord = _nonneg_int(msg.buy[0].orders) if msg.buy else 0
                                best_ask = _nonneg_float(msg.sell[0].price) if msg.sell else 0.0
                                best_ask_qty = _nonneg_int(msg.sell[0].quantity) if msg.sell else 0
                                best_ask_ord = _nonneg_int(msg.sell[0].orders) if msg.sell else 0
                                ltp = _nonneg_float(msg.last_traded_price)
                                mid = (
                                    0.5 * (best_bid + best_ask)
                                    if (best_bid > 0 and best_ask > 0)
                                    else ltp
                                )
                                spread = (
                                    round(best_ask - best_bid, 4)
                                    if (best_bid > 0 and best_ask >= best_bid)
                                    else 0.0
                                )
                                full_bps = (
                                    round((spread / mid) * 10_000.0, 2)
                                    if (best_bid > 0 and best_ask >= best_bid and mid > 0)
                                    else None
                                )
                                age_ms, is_stale = evaluate_quote_staleness(
                                    received_at_ist=now_ist,
                                    exchange_time_ist=exch_dt,
                                    has_exchange_time=has_exch,
                                    stale_after_ms=stale_after_ms,
                                    is_option_or_future=True,
                                    bid=best_bid,
                                    ask=best_ask,
                                )
                                is_fut = c.option_type == "XX"
                                if is_fut and mid > 0:
                                    latest_future = mid
                                basis = (
                                    round(latest_future - latest_spot, 4)
                                    if (latest_future is not None and latest_spot > 0)
                                    else None
                                )
                                moneyness = (
                                    None if is_fut else round(c.strike_price - latest_spot, 2)
                                )
                                if is_fut:
                                    iv = delta = gamma = vega = theta_day = t_yr = intr = None
                                    g_status = "not_option"
                                else:
                                    exp_close = contract_expiry_close_ist(
                                        c.expiry_date, today_ist, schedule
                                    )
                                    iv, delta, gamma, vega, theta_day, t_yr, intr, g_status = (
                                        compute_option_iv_and_greeks(
                                            market_price=mid,
                                            spot=latest_spot,
                                            strike=c.strike_price,
                                            expiry_close_ist=exp_close,
                                            now_ist=now_ist,
                                            opt_type=c.option_type,
                                            r=risk_free_rate,
                                            forward_price=latest_future,
                                        )
                                    )
                                    if g_status == "OK" and iv is not None:
                                        opt_with_iv += 1
                                        if abs(c.strike_price - latest_spot) <= 50.0:
                                            last_atm_note = (
                                                f"{c.trading_symbol} mid={mid:.2f} "
                                                f"iv={iv * 100:.2f}% "
                                                f"d={delta:.3f} th={theta_day:.2f}"
                                            )
                                row = {
                                    "schema_version": schema_version,
                                    "pricing_model_version": pricing_model_version,
                                    "risk_free_rate": risk_free_rate,
                                    "received_at_ist": now_ist,
                                    "received_at_ms": now_ist,
                                    "received_epoch_ms": now_epoch_ms,
                                    "exchange_time_ist": exch_dt,
                                    "has_exchange_time": has_exch,
                                    "quote_age_ms": age_ms,
                                    "is_stale": is_stale,
                                    "trade_date": now_ist.date(),
                                    "instrument_kind": "FUTURE" if is_fut else "OPTION",
                                    "exchange_segment": c.exchange_segment,
                                    "instrument_token": c.instrument_token,
                                    "trading_symbol": c.trading_symbol,
                                    "expiry_date": c.expiry_date,
                                    "strike_price": None if is_fut else c.strike_price,
                                    "option_type": None if is_fut else c.option_type,
                                    "lot_size": c.lot_size,
                                    "ltp": ltp,
                                    "open_price": _nonneg_float(msg.open_price),
                                    "high_price": _nonneg_float(msg.high_price),
                                    "low_price": _nonneg_float(msg.low_price),
                                    "close_price": _nonneg_float(msg.close_price),
                                    "avg_trade_price": _nonneg_float(msg.average_trade_price),
                                    "last_trade_qty": _nonneg_int(msg.last_trade_qty),
                                    "total_traded_value": _nonneg_float(msg.total_traded_value),
                                    "total_buy_qty": _nonneg_int(msg.total_buy_quantity),
                                    "total_sell_qty": _nonneg_int(msg.total_sell_quantity),
                                    "spot_at_tick": latest_spot,
                                    "forward_price": latest_future,
                                    "basis_pts": basis,
                                    "india_vix_at_tick": latest_vix,
                                    "moneyness_pts": moneyness,
                                    "bid": best_bid,
                                    "bid_qty": best_bid_qty,
                                    "bid_orders": best_bid_ord,
                                    "ask": best_ask,
                                    "ask_qty": best_ask_qty,
                                    "ask_orders": best_ask_ord,
                                    **_flatten_5_levels(msg.buy, "bid"),
                                    **_flatten_5_levels(msg.sell, "ask"),
                                    "spread_pts": spread,
                                    "full_spread_bps": full_bps,
                                    "book_pressure": _book_pressure(msg.buy, msg.sell),
                                    "depth_level": _nonneg_int(getattr(msg, "level", 8)) or 8,
                                    "depth_bids_json": _depth_json(msg.buy),
                                    "depth_asks_json": _depth_json(msg.sell),
                                    "volume": _nonneg_int(msg.volume_traded_today),
                                    "open_interest": _nonneg_int(msg.open_interest),
                                    "time_to_expiry_years": t_yr,
                                    "intrinsic_value": intr,
                                    "iv": iv,
                                    "delta": delta,
                                    "gamma": gamma,
                                    "vega": vega,
                                    "theta_per_day": theta_day,
                                    "greeks_status": g_status,
                                    "sequence_no": seq,
                                }

                        if row is not None:
                            buffer.append(row)

                        if (now_mono - last_flush) >= flush_interval and buffer:
                            n = len(buffer)
                            await asyncio.to_thread(flush_chunk, buffer.copy(), parts_dir)
                            buffer.clear()
                            total_saved += n
                            last_flush = now_mono

                        if (now_mono - last_summary) >= summary_interval:
                            vix_s = f"{latest_vix:.2f}" if latest_vix is not None else "n/a"
                            fut_s = f"{latest_future:.2f}" if latest_future is not None else "n/a"
                            log.info(
                                "LIVE v2 | spot=%.2f fut=%s vix=%s | saved=%d (iv=%d) | atm=[%s]",
                                latest_spot,
                                fut_s,
                                vix_s,
                                total_saved + len(buffer),
                                opt_with_iv,
                                last_atm_note,
                            )
                            last_summary = now_mono

                        if _STOP_REQUESTED or datetime.now(tz=IST) >= stop_at:
                            break
            except Exception as exc:
                disconnect_started = datetime.now(tz=UTC).astimezone(IST).replace(tzinfo=None)
                attempt += 1
                if _STOP_REQUESTED or datetime.now(tz=IST) >= stop_at:
                    break
                delay = min(reconnect_max_delay, reconnect_delay * (2 ** min(attempt - 1, 5)))
                log.warning(
                    "WS disconnected (%s); reconnect attempt %d/%d in %.1fs.",
                    exc,
                    attempt,
                    reconnect_max_attempts,
                    delay,
                )
                if attempt > reconnect_max_attempts:
                    emit_alert(
                        f"Exceeded max reconnect attempts ({reconnect_max_attempts}) "
                        f"on {today_ist}.",
                        log=log,
                        webhook_url=webhook_url,
                    )
                    break
                await sleep_fn(delay)
                if disconnect_started is not None:
                    append_gap_event(
                        gaps_path,
                        gap_start_ist=disconnect_started,
                        gap_end_ist=datetime.now(tz=UTC).astimezone(IST).replace(tzinfo=None),
                        reason=f"ws_disconnect:{type(exc).__name__}",
                    )
    finally:
        watchdog_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watchdog_task
        if buffer:
            n = len(buffer)
            await asyncio.to_thread(flush_chunk, buffer.copy(), parts_dir)
            buffer.clear()
            total_saved += n
        compacted = await asyncio.to_thread(
            compact_day, day_dir, delete_parts_after_verify=True
        )
        expected_syms = [c.trading_symbol for c in contracts_map.values()]
        report = await asyncio.to_thread(
            generate_quality_report, day_dir, expected_symbols=expected_syms
        )
        log.info(
            "Shutdown complete. saved=%d (iv=%d) | compacted=%s | quality=%s %s",
            total_saved,
            opt_with_iv,
            compacted,
            report.get("status"),
            report.get("reasons"),
        )
    return total_saved, opt_with_iv


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Standalone Kotak Neo L8 v2 collector")
    parser.add_argument("--config", default=str(base_dir / "config.yaml"))
    parser.add_argument("--auth-only", action="store_true")
    parser.add_argument("--no-prompt", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log = logging.getLogger("ec2_collector")

    _load_env_file(base_dir / ".env")
    cfg = load_config(Path(args.config))

    consumer_key = os.environ.get("NEO_CONSUMER_KEY", "").strip()
    mobile = os.environ.get("NEO_MOBILE_NUMBER", "").strip()
    ucc = os.environ.get("NEO_UCC", "").strip()
    mpin = os.environ.get("NEO_MPIN", "").strip()
    webhook_url = os.environ.get("ALERT_WEBHOOK_URL", "").strip() or None
    if not all([consumer_key, mobile, ucc, mpin]):
        log.error("Missing NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, or NEO_MPIN in .env")
        return 1

    raw_data_dir = Path(os.environ.get("DATA_DIR") or str(cfg.get("data_dir", "./data")))
    data_dir = raw_data_dir if raw_data_dir.is_absolute() else (base_dir / raw_data_dir).resolve()
    raw_mh_path = Path(str(cfg.get("market_hours_file", "./market_hours.yaml")))
    mh_path = raw_mh_path if raw_mh_path.is_absolute() else (base_dir / raw_mh_path).resolve()

    now_ist_dt = datetime.now(tz=IST)
    today_ist = now_ist_dt.date()
    schedule = resolve_market_hours(load_market_hours(mh_path), today_ist)
    if args.no_prompt and (today_ist.weekday() >= 5 or schedule.is_holiday):
        log.info(
            "Skipping unattended run on %s (weekend=%s, holiday=%s).",
            today_ist.isoformat(),
            today_ist.weekday() >= 5,
            schedule.is_holiday,
        )
        return 0
    schema_version = str(cfg.get("schema_version", DEFAULT_SCHEMA_VERSION))
    day_dir = v2_day_dir(data_dir, today_ist, schema_version=schema_version)
    parts_dir = day_dir / "parts"
    stop_at = _hhmm_to_dt(schedule.collector_stop_ist, today_ist, aware=True)
    open_at = _hhmm_to_dt(schedule.open_ist, today_ist, aware=True)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    session_path = Path(os.environ.get("KOTAK_SESSION_PATH") or (data_dir / "kotak_session.json"))
    client = NeoAPI(environment=str(cfg.get("environment", "prod")), consumer_key=consumer_key)
    reused = _restore_cached_session(client, session_path, expected_ucc=ucc)
    if reused:
        log.info("Reused active Kotak session from %s (no TOTP prompt).", session_path)
    else:
        totp_secret = os.environ.get("NEO_TOTP_SECRET", "").replace(" ", "").strip().upper()
        if totp_secret:
            import pyotp

            totp = pyotp.TOTP(totp_secret).now()
            log.info("Generated daily 6-digit TOTP automatically from NEO_TOTP_SECRET.")
        elif args.no_prompt:
            log.error("Session missing/expired and NEO_TOTP_SECRET is not set.")
            return 2
        else:
            totp = getpass.getpass("Enter 6-digit Kotak Neo TOTP: ").strip()
        client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)
        val = client.totp_validate(mpin=mpin)
        vdata = val.get("data", {}) if isinstance(val, dict) else {}
        token = str(vdata.get("token") or "").strip()
        sid = str(vdata.get("sid") or "").strip()
        if not (token and sid):
            log.error("totp_validate did not return token/sid.")
            return 1
        base_url = str(vdata.get("baseUrl") or "").strip() or None
        feed_url = str(vdata.get("feedUrl") or "").strip() or None
        data_center = str(vdata.get("dataCenter") or "").strip() or None
        _apply_session_to_sdk(
            client,
            trading_token=token,
            trading_sid=sid,
            ucc=ucc,
            base_url=base_url,
            feed_url=feed_url,
            data_center=data_center,
        )
        _save_cached_session(
            session_path,
            trading_token=token,
            trading_sid=sid,
            ucc=ucc,
            base_url=base_url,
            feed_url=feed_url,
            data_center=data_center,
        )
        log.info("Saved reusable Kotak session to %s.", session_path)

    if args.auth_only:
        return 0

    log.info(
        "Schedule=%s (open=%s, expiring_close=%s, non_exp_close=%s, stop=%s) | out=%s",
        schedule.name,
        schedule.open_ist,
        schedule.expiring_index_close_ist,
        schedule.non_expiring_close_ist,
        schedule.collector_stop_ist,
        day_dir,
    )

    all_contracts = fetch_nifty_scrip_master(
        client, data_dir=data_dir, today_ist=today_ist, log=log
    )
    initial_spot = fetch_initial_spot(client, log)
    if initial_spot is None:
        log.error("Could not determine initial NIFTY 50 spot via REST quotes.")
        return 1

    num_expiries = int(cfg.get("num_expiries", 2))
    premium_min = float(cfg.get("premium_min_inr", 10.0))
    premium_max = float(cfg.get("premium_max_inr", 80.0))
    atm_band = float(cfg.get("atm_band_points", 100.0))
    max_subs = int(cfg.get("max_subscriptions", 1000))

    exp_set = set(
        sorted(
            {
                c.expiry_date
                for c in all_contracts
                if c.option_type in {"CE", "PE"} and c.expiry_date >= today_ist
            }
        )[: max(1, num_expiries)]
    )
    candidate_opts = [
        c
        for c in all_contracts
        if c.option_type in {"CE", "PE"}
        and c.expiry_date in exp_set
        and abs(c.strike_price - initial_spot) <= 1500.0
    ]
    opt_prices = fetch_quotes_by_token(client, candidate_opts, log=log)
    contracts_map: dict[str, Contract] = {}
    initial_selected = select_sticky_universe(
        all_contracts,
        existing_map=contracts_map,
        spot=initial_spot,
        today_ist=today_ist,
        option_prices=opt_prices,
        num_expiries=num_expiries,
        premium_min_inr=premium_min,
        premium_max_inr=premium_max,
        atm_band_points=atm_band,
        max_subscriptions=max_subs,
    )
    for c in initial_selected:
        contracts_map[c.instrument_token] = c

    # Separate 1-minute candle backfill if started after market open
    if bool(cfg.get("backfill_enabled", True)) and now_ist_dt > open_at:
        backfill_today_candles(
            client,
            data_dir=data_dir,
            today_ist=today_ist,
            contracts=list(contracts_map.values()),
            include_options=bool(cfg.get("backfill_include_options", True)),
            sleep_seconds=float(cfg.get("backfill_sleep_seconds", 2.0)),
            log=log,
        )

    parts_dir.mkdir(parents=True, exist_ok=True)
    asyncio.run(
        _stream_with_supervisor(
            client,
            all_contracts=all_contracts,
            contracts_map=contracts_map,
            today_ist=today_ist,
            schedule=schedule,
            initial_spot=initial_spot,
            day_dir=day_dir,
            parts_dir=parts_dir,
            stop_at=stop_at,
            flush_interval=float(cfg.get("flush_interval_seconds", 5.0)),
            summary_interval=float(cfg.get("summary_interval_seconds", 60.0)),
            price_recheck_interval=float(cfg.get("price_recheck_interval_seconds", 120.0)),
            band_shift_pts=float(cfg.get("band_shift_points", 100.0)),
            num_expiries=num_expiries,
            premium_min_inr=premium_min,
            premium_max_inr=premium_max,
            atm_band_points=atm_band,
            max_subscriptions=max_subs,
            risk_free_rate=float(cfg.get("risk_free_rate", 0.065)),
            pricing_model_version=str(
                cfg.get("pricing_model_version", DEFAULT_PRICING_MODEL_VERSION)
            ),
            schema_version=schema_version,
            stale_after_ms=int(cfg.get("stale_after_ms", 5000)),
            silence_gap_seconds=float(cfg.get("silence_gap_seconds", 10.0)),
            alert_no_ticks_seconds=float(cfg.get("alert_no_ticks_seconds", 30.0)),
            reconnect_delay=float(cfg.get("reconnect_delay_seconds", 3.0)),
            reconnect_max_delay=float(cfg.get("reconnect_max_delay_seconds", 30.0)),
            reconnect_max_attempts=int(cfg.get("reconnect_max_attempts", 50)),
            webhook_url=webhook_url,
            log=log,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
