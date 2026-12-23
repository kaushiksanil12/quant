"""Standalone read-only Kotak Neo L8 (5x5 depth) full market-data collector for EC2/local.

Zero imports from the main repository. Strictly DATA ONLY: never imports or calls any
order placement, modify, or cancel API.

Collects everything needed for modeling into ./data/:
  - Daily nse_fo scrip master: data/kotak_scrip_master/date=YYYY-MM-DD/nifty_nse_fo.parquet
  - NIFTY 50 spot (subscribe_index)
  - Nearest NIFTY future + nearest N weekly expiry CE/PE within +/- strike_band_points
    via Level-8 subscribe_depth (full 5x5 bid/ask order book)
  - Volume, Open Interest (OI), spread, book pressure, L8 JSON depth
  - Inline Black-Scholes IV & Greeks (delta, gamma, vega, theta_per_day)
  - Saved as append-only Zstd Parquet chunks, compacted into ticks.parquet on clean stop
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
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from math import erf, exp, isfinite, log, pi, sqrt
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from neo_api_client import NeoAPI
from neo_api_client.websocket.feed import SFeedIndex, SFeedScrip, WsToken

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
NSE_EPOCH_OFFSET_SECONDS = 315_532_800  # 1980-01-01 vs 1970-01-01
SQRT_2PI = sqrt(2.0 * pi)

_LOT_SIZE_COLS = ("lLotSize", "iLotSize", "pLotSize", "lot_size", "iBnfLotSize")
_TICK_SIZE_COLS = ("dTickSize;", "dTickSize", "iTickSize", "tick_size")
_STRIKE_COLS = ("dStrikePrice;", "dStrikePrice", "strike_price")
_EXCH_SEG_COLS = ("pExchSeg", "pExchange", "exchange_segment")

TICK_SCHEMA: dict[str, pl.DataType] = {
    "received_at_ist": pl.Datetime("us"),
    "exchange_time_ist": pl.Datetime("us"),
    "has_exchange_time": pl.Boolean(),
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
    "spot_at_tick": pl.Float64(),
    "bid": pl.Float64(),
    "bid_qty": pl.Int64(),
    "bid_orders": pl.Int64(),
    "ask": pl.Float64(),
    "ask_qty": pl.Int64(),
    "ask_orders": pl.Int64(),
    "spread_pts": pl.Float64(),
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
    "sequence_no": pl.Int64(),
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


def _handle_stop(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    logging.getLogger("ec2_collector").info("Received signal %s; shutting down cleanly.", signum)


def _load_env_file(env_path: Path) -> None:
    """Minimal stdlib .env loader (does not override already-set env vars)."""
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
# Inline Black-Scholes IV & Greeks (pure stdlib math, zero extra dependencies)
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / SQRT_2PI


def _bs_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    r: float,
    sigma: float,
    opt_type: str,
) -> tuple[float, float, float, float, float]:
    """Return (price, delta, gamma, vega, theta_per_day) for European CE/PE."""
    sqrt_t = sqrt(t_years)
    d1 = (log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = exp(-r * t_years)
    pdf_d1 = _norm_pdf(d1)

    if opt_type == "CE":
        price = spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_ann = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * strike * disc * _norm_cdf(d2)
    else:
        price = strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_ann = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * strike * disc * _norm_cdf(-d2)

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t
    return price, delta, gamma, vega, theta_ann / 365.0


def compute_option_iv_and_greeks(
    *,
    market_price: float,
    spot: float,
    strike: float,
    expiry: date,
    now_ist: datetime,
    opt_type: str,
    r: float = 0.065,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float, float]:
    """Solve Black-Scholes IV via bisection and compute Greeks.

    Returns (iv, delta, gamma, vega, theta_per_day, t_years, intrinsic_value).
    """
    expiry_close = datetime(expiry.year, expiry.month, expiry.day, 15, 30, 0)
    secs_left = max(60.0, (expiry_close - now_ist).total_seconds())
    t_years = secs_left / (365.0 * 86400.0)
    intrinsic = max(0.0, spot - strike) if opt_type == "CE" else max(0.0, strike - spot)

    if market_price <= 0.05 or spot <= 0.0 or strike <= 0.0:
        return None, None, None, None, None, t_years, intrinsic
    if market_price <= intrinsic + 1e-4:
        return None, None, None, None, None, t_years, intrinsic

    lo, hi = 0.01, 5.0
    p_lo = _bs_price_and_greeks(spot, strike, t_years, r, lo, opt_type)[0]
    p_hi = _bs_price_and_greeks(spot, strike, t_years, r, hi, opt_type)[0]
    if market_price < p_lo or market_price > p_hi:
        return None, None, None, None, None, t_years, intrinsic

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p_mid = _bs_price_and_greeks(spot, strike, t_years, r, mid, opt_type)[0]
        if abs(p_mid - market_price) < 1e-4:
            lo = hi = mid
            break
        if p_mid < market_price:
            lo = mid
        else:
            hi = mid

    iv = 0.5 * (lo + hi)
    _, delta, gamma, vega, theta_day = _bs_price_and_greeks(spot, strike, t_years, r, iv, opt_type)
    return (
        round(iv, 6),
        round(delta, 6),
        round(gamma, 8),
        round(vega, 6),
        round(theta_day, 6),
        round(t_years, 8),
        round(intrinsic, 4),
    )


# ---------------------------------------------------------------------------
# Daily scrip master downloader & NIFTY universe selector (standalone)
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
    cache_path = data_dir / "kotak_scrip_master" / f"date={today_ist.isoformat()}" / (
        "nifty_nse_fo.parquet"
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
        med = float(raw_strikes.median()) if raw_strikes.len() > 0 else 0.0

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
        df.write_parquet(cache_path, compression="zstd")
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


def select_universe(
    contracts: list[Contract],
    *,
    spot: float,
    today_ist: date,
    strike_band: float,
    num_expiries: int,
    max_subscriptions: int,
) -> list[Contract]:
    live_futs = sorted(
        [c for c in contracts if c.option_type == "XX" and c.expiry_date >= today_ist],
        key=lambda c: c.expiry_date,
    )
    selected: list[Contract] = live_futs[:1]

    opt_expiries = sorted(
        {
            c.expiry_date
            for c in contracts
            if c.option_type in {"CE", "PE"} and c.expiry_date >= today_ist
        }
    )[: max(1, num_expiries)]
    exp_set = set(opt_expiries)

    opts = [
        c
        for c in contracts
        if c.option_type in {"CE", "PE"}
        and c.expiry_date in exp_set
        and abs(c.strike_price - spot) <= strike_band
    ]
    opts.sort(key=lambda c: (c.expiry_date, abs(c.strike_price - spot), c.option_type))
    budget = max(0, max_subscriptions - 1 - len(selected))  # reserve 1 for Nifty 50 spot
    selected.extend(opts[:budget])
    return selected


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
        log.warning("Initial REST spot lookup failed (%s); will fallback to first WS tick.", exc)
    return None


# ---------------------------------------------------------------------------
# Tick normalization & Parquet persistence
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


def _book_pressure(bids: Any, asks: Any) -> float:
    bvol = sum(_nonneg_int(lvl.quantity) for lvl in (bids or ()))
    avol = sum(_nonneg_int(lvl.quantity) for lvl in (asks or ()))
    denom = bvol + avol
    return round((bvol - avol) / denom, 6) if denom > 0 else 0.0


def flush_chunk(rows: list[dict[str, Any]], parts_dir: Path) -> Path | None:
    if not rows:
        return None
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = parts_dir / f"part-{time.time_ns()}.parquet"
    pl.DataFrame(rows, schema=TICK_SCHEMA).write_parquet(chunk_path, compression="zstd")
    return chunk_path


def compact_day(day_dir: Path) -> Path | None:
    parts_dir = day_dir / "parts"
    if not parts_dir.exists() or not list(parts_dir.glob("part-*.parquet")):
        return None
    out_path = day_dir / "ticks.parquet"
    pl.scan_parquet(str(parts_dir / "part-*.parquet")).sink_parquet(
        str(out_path), compression="zstd"
    )
    return out_path


def _parse_stop_ist(stop_str: str, today_ist: date) -> datetime:
    hh, mm = (int(x) for x in stop_str.split(":", maxsplit=1))
    return datetime(today_ist.year, today_ist.month, today_ist.day, hh, mm, tzinfo=IST)


# ---------------------------------------------------------------------------
# Async streaming loop
# ---------------------------------------------------------------------------


async def _stream_until_stop(
    client: Any,
    *,
    contracts_map: dict[str, Contract],
    initial_spot: float,
    parts_dir: Path,
    day_dir: Path,
    stop_at: datetime,
    flush_interval: float,
    summary_interval: float,
    max_subscriptions: int,
    risk_free_rate: float,
    log: logging.Logger,
) -> None:
    buffer: list[dict[str, Any]] = []
    latest_spot = initial_spot
    seq = 0
    total_saved = 0
    opt_with_iv = 0
    last_flush = time.monotonic()
    last_summary = time.monotonic()
    last_atm_note = "n/a"

    depth_tokens = [
        WsToken(c.exchange_segment, c.instrument_token) for c in contracts_map.values()
    ]
    n_futs = sum(1 for c in contracts_map.values() if c.option_type == "XX")
    n_opts = len(contracts_map) - n_futs
    log.info(
        "Subscribing: 1 INDEX + %d FUT + %d OPT (Level-8 5x5 depth, total=%d/%d).",
        n_futs,
        n_opts,
        1 + len(depth_tokens),
        max_subscriptions,
    )

    try:
        async with client.create_websocket(max_subscriptions=max_subscriptions) as ws:
            await ws.subscribe_index([WsToken("nse_cm", "Nifty 50")])
            if depth_tokens:
                await ws.subscribe_depth(depth_tokens)
            async for msg in ws:
                now_ist = datetime.now(tz=UTC).astimezone(IST).replace(tzinfo=None)
                seq += 1
                row: dict[str, Any] | None = None

                if isinstance(msg, SFeedIndex):
                    ltp = _nonneg_float(msg.last_traded_price) or _nonneg_float(msg.close_price)
                    if ltp > 0:
                        latest_spot = ltp
                    exch_dt, has_exch = _parse_exch_time(msg.last_trade_time, now_ist)
                    row = {
                        "received_at_ist": now_ist,
                        "exchange_time_ist": exch_dt,
                        "has_exchange_time": has_exch,
                        "trade_date": now_ist.date(),
                        "instrument_kind": "SPOT",
                        "exchange_segment": (msg.exchange_segment or "nse_cm").strip().lower(),
                        "instrument_token": str(msg.instrument_token or "Nifty 50").strip(),
                        "trading_symbol": str(msg.trading_symbol or msg.name or "Nifty 50").strip(),
                        "expiry_date": None,
                        "strike_price": None,
                        "option_type": None,
                        "lot_size": None,
                        "ltp": ltp,
                        "spot_at_tick": latest_spot,
                        "bid": 0.0,
                        "bid_qty": 0,
                        "bid_orders": 0,
                        "ask": 0.0,
                        "ask_qty": 0,
                        "ask_orders": 0,
                        "spread_pts": 0.0,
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
                        "sequence_no": seq,
                    }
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
                        spread = (
                            round(best_ask - best_bid, 4)
                            if (best_bid > 0 and best_ask >= best_bid)
                            else 0.0
                        )
                        is_fut = c.option_type == "XX"
                        iv = delta = gamma = vega = theta_day = t_yr = intrinsic = None
                        if not is_fut and latest_spot > 0:
                            mid = (
                                0.5 * (best_bid + best_ask)
                                if (best_bid > 0 and best_ask > 0)
                                else ltp
                            )
                            iv, delta, gamma, vega, theta_day, t_yr, intrinsic = (
                                compute_option_iv_and_greeks(
                                    market_price=mid,
                                    spot=latest_spot,
                                    strike=c.strike_price,
                                    expiry=c.expiry_date,
                                    now_ist=now_ist,
                                    opt_type=c.option_type,
                                    r=risk_free_rate,
                                )
                            )
                            if iv is not None:
                                opt_with_iv += 1
                                if abs(c.strike_price - latest_spot) <= 50.0:
                                    last_atm_note = (
                                        f"{c.trading_symbol} mid={mid:.2f} "
                                        f"iv={iv * 100:.2f}% d={delta:.3f} th={theta_day:.2f}"
                                    )
                        row = {
                            "received_at_ist": now_ist,
                            "exchange_time_ist": exch_dt,
                            "has_exchange_time": has_exch,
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
                            "spot_at_tick": latest_spot,
                            "bid": best_bid,
                            "bid_qty": best_bid_qty,
                            "bid_orders": best_bid_ord,
                            "ask": best_ask,
                            "ask_qty": best_ask_qty,
                            "ask_orders": best_ask_ord,
                            "spread_pts": spread,
                            "book_pressure": _book_pressure(msg.buy, msg.sell),
                            "depth_level": _nonneg_int(getattr(msg, "level", 8)) or 8,
                            "depth_bids_json": _depth_json(msg.buy),
                            "depth_asks_json": _depth_json(msg.sell),
                            "volume": _nonneg_int(msg.volume_traded_today),
                            "open_interest": _nonneg_int(msg.open_interest),
                            "time_to_expiry_years": t_yr,
                            "intrinsic_value": intrinsic,
                            "iv": iv,
                            "delta": delta,
                            "gamma": gamma,
                            "vega": vega,
                            "theta_per_day": theta_day,
                            "sequence_no": seq,
                        }

                if row is not None:
                    buffer.append(row)

                now_mono = time.monotonic()
                if (now_mono - last_flush) >= flush_interval and buffer:
                    n = len(buffer)
                    await asyncio.to_thread(flush_chunk, buffer.copy(), parts_dir)
                    buffer.clear()
                    total_saved += n
                    last_flush = now_mono

                if (now_mono - last_summary) >= summary_interval:
                    log.info(
                        "LIVE | spot=%.2f | saved=%d ticks (iv_rows=%d) | sample_atm=[%s]",
                        latest_spot,
                        total_saved + len(buffer),
                        opt_with_iv,
                        last_atm_note,
                    )
                    last_summary = now_mono

                if _STOP_REQUESTED or datetime.now(tz=IST) >= stop_at:
                    break
    finally:
        if buffer:
            n = len(buffer)
            await asyncio.to_thread(flush_chunk, buffer.copy(), parts_dir)
            buffer.clear()
            total_saved += n
        compacted = await asyncio.to_thread(compact_day, day_dir)
        log.info(
            "Shutdown complete. Total saved=%d (iv_rows=%d). Compacted Parquet: %s",
            total_saved,
            opt_with_iv,
            compacted,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Kotak Neo L8 full-data collector")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--auth-only", action="store_true")
    parser.add_argument("--no-prompt", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log = logging.getLogger("ec2_collector")

    _load_env_file(Path(__file__).resolve().parent / ".env")
    cfg = load_config(Path(args.config))

    consumer_key = os.environ.get("NEO_CONSUMER_KEY", "").strip()
    mobile = os.environ.get("NEO_MOBILE_NUMBER", "").strip()
    ucc = os.environ.get("NEO_UCC", "").strip()
    mpin = os.environ.get("NEO_MPIN", "").strip()
    if not all([consumer_key, mobile, ucc, mpin]):
        log.error("Missing NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, or NEO_MPIN in .env")
        return 1

    data_dir = Path(os.environ.get("DATA_DIR") or cfg.get("data_dir", "./data"))
    today_ist = datetime.now(tz=IST).date()
    day_dir = data_dir / "kotak_ticks" / f"date={today_ist.isoformat()}"
    parts_dir = day_dir / "parts"
    stop_at = _parse_stop_ist(str(cfg.get("session_stop_ist", "15:45")), today_ist)
    flush_interval = float(cfg.get("flush_interval_seconds", 5))
    summary_interval = float(cfg.get("summary_interval_seconds", 60))
    strike_band = float(cfg.get("strike_band_points", 500))
    num_expiries = int(cfg.get("num_expiries", 2))
    max_subscriptions = int(cfg.get("max_subscriptions", 1000))
    risk_free_rate = float(cfg.get("risk_free_rate", 0.065))

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    session_path = Path(
        os.environ.get("KOTAK_SESSION_PATH") or (data_dir / "kotak_session.json")
    )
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
            log.error(
                "Cached session %s is missing or expired, and NEO_TOTP_SECRET is not set.",
                session_path,
            )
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

    all_contracts = fetch_nifty_scrip_master(
        client, data_dir=data_dir, today_ist=today_ist, log=log
    )
    initial_spot = fetch_initial_spot(client, log)
    if initial_spot is None:
        log.error("Could not determine initial NIFTY 50 spot via REST quotes.")
        return 1
    log.info("Initial NIFTY 50 spot reference: %.2f", initial_spot)

    universe = select_universe(
        all_contracts,
        spot=initial_spot,
        today_ist=today_ist,
        strike_band=strike_band,
        num_expiries=num_expiries,
        max_subscriptions=max_subscriptions,
    )
    contracts_map = {c.instrument_token: c for c in universe}
    parts_dir.mkdir(parents=True, exist_ok=True)

    asyncio.run(
        _stream_until_stop(
            client,
            contracts_map=contracts_map,
            initial_spot=initial_spot,
            parts_dir=parts_dir,
            day_dir=day_dir,
            stop_at=stop_at,
            flush_interval=flush_interval,
            summary_interval=summary_interval,
            max_subscriptions=max_subscriptions,
            risk_free_rate=risk_free_rate,
            log=log,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
