"""Silver-layer feature engineering for Kotak Neo schema=v2 L8 Parquet captures.

Processes 68-column v2 tick Parquet files produced by ``ec2_collector/collect.py`` into
ML-ready 5-minute intraday bars and daily RV/ATM-IV summaries without modifying Bronze data:
  - ``spot_5m.parquet``           : 5-min NIFTY spot OHLC, VIX, future/basis, causal returns
  - ``option_5m.parquet``         : 5-min per-contract OHLC, L8 OFI, book pressure, spreads,
                                    volume/OI deltas, Black-76 IV & Greeks, 5-level close snapshot
  - ``session_rv_atm_iv.parquet`` : Daily 5-min realized variance & per-expiry ATM IV

Strictly enforces ``schema_version == "v2"`` so legacy 35-column rows can never mix in.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from datetime import time
from math import log, sqrt
from pathlib import Path
from statistics import median
from typing import Any

import polars as pl

TRADING_DAYS_PER_YEAR: float = 252.0
CAS2_OPEN_MIN_IST: int = 9 * 60 + 15  # 09:15 IST
CM_CLOSE_MIN_IST: int = 15 * 60 + 30  # 15:30 IST (NSE Cash Market continuous close)
CAS2_CLOSE_MIN_IST: int = 15 * 60 + 45  # 15:45 IST (NSE CAS 2.0 F&O close, eff. 2026-12-07)
SPOT_SPIKE_MEDIAN_JUMP_PCT: float = 0.010  # >1.0% vs rolling 30s median
SPOT_SPIKE_FAST_JUMP_PCT: float = 0.005  # >0.5% within <2s
SPOT_SPIKE_WINDOW_SEC: float = 30.0
SPOT_SPIKE_FAST_SEC: float = 2.0
SPOT_SPIKE_CONFIRM_TICKS: int = 3  # >=3 consecutive consistent ticks confirm true move
MIN_FULL_CM_5M_BARS: int = 70  # Regular 09:15-15:30 CM session has 75 5m bars

REQUIRED_KOTAK_V2_COLUMNS: frozenset[str] = frozenset(
    {
        "schema_version",
        "pricing_model_version",
        "risk_free_rate",
        "received_at_ist",
        "received_epoch_ms",
        "exchange_time_ist",
        "has_exchange_time",
        "is_stale",
        "trade_date",
        "instrument_kind",
        "trading_symbol",
        "expiry_date",
        "strike_price",
        "option_type",
        "lot_size",
        "ltp",
        "avg_trade_price",
        "total_buy_qty",
        "total_sell_qty",
        "spot_at_tick",
        "forward_price",
        "basis_pts",
        "india_vix_at_tick",
        "moneyness_pts",
        "bid",
        "ask",
        "spread_pts",
        "full_spread_bps",
        "book_pressure",
        "volume",
        "open_interest",
        "iv",
        "delta",
        "gamma",
        "vega",
        "theta_per_day",
        "greeks_status",
        *[f"bid_p{i}" for i in range(1, 6)],
        *[f"bid_q{i}" for i in range(1, 6)],
        *[f"ask_p{i}" for i in range(1, 6)],
        *[f"ask_q{i}" for i in range(1, 6)],
    }
)


class KotakV2SchemaError(ValueError):
    """Raised when an input Parquet file does not conform to Kotak Neo schema=v2."""


@dataclass(frozen=True, slots=True)
class KotakV2ProcessingOutput:
    """Paths and row counts written by ``process_kotak_v2_day``."""

    spot_5m_path: Path
    option_5m_path: Path
    session_rv_atm_iv_path: Path
    spot_5m_rows: int
    option_5m_rows: int
    session_summary_rows: int


def validate_kotak_v2_schema(source: str | Path) -> list[str]:
    """Validate required v2 columns via lazy Parquet metadata inspection."""
    lf = pl.scan_parquet(str(source))
    cols = lf.collect_schema().names()
    missing = sorted(REQUIRED_KOTAK_V2_COLUMNS - set(cols))
    if missing:
        raise KotakV2SchemaError(
            f"Input {source} is missing required Kotak v2 columns: {missing}. "
            "Do not pass legacy 35-column v1 tick files into v2 processing."
        )
    versions = (
        lf.select(pl.col("schema_version").drop_nulls().unique())
        .collect(engine="streaming")["schema_version"]
        .to_list()
    )
    bad = [str(v) for v in versions if str(v) != "v2"]
    if bad:
        raise KotakV2SchemaError(
            f"Expected schema_version='v2' in {source}, found unexpected values: {bad}."
        )
    return list(cols)


def _compute_ofi_expr(levels: int = 3) -> pl.Expr:
    """Causal multi-level Order Flow Imbalance (OFI) computed per contract."""
    parts: list[pl.Expr] = []
    for i in range(1, levels + 1):
        bp, bq = pl.col(f"bid_p{i}"), pl.col(f"bid_q{i}").cast(pl.Float64)
        ap, aq = pl.col(f"ask_p{i}"), pl.col(f"ask_q{i}").cast(pl.Float64)
        pbp = bp.shift(1).over("trading_symbol")
        pbq = bq.shift(1).over("trading_symbol")
        pap = ap.shift(1).over("trading_symbol")
        paq = aq.shift(1).over("trading_symbol")

        bid_flow = (
            pl.when(pbp.is_null())
            .then(0.0)
            .when(bp > pbp)
            .then(bq)
            .when(bp == pbp)
            .then(bq - pbq)
            .otherwise(-pbq)
        )
        ask_flow = (
            pl.when(pap.is_null())
            .then(0.0)
            .when(ap < pap)
            .then(aq)
            .when(ap == pap)
            .then(aq - paq)
            .otherwise(-paq)
        )
        parts.append(bid_flow - ask_flow)
    expr = parts[0]
    for p in parts[1:]:
        expr = expr + p
    return expr


class CausalSpotSpikeGuard:
    """Strictly causal streaming spike quarantine for continuous SPOT index ticks.

    Quarantines any tick jumping ``> 1.0%`` from the rolling 30-second accepted
    median OR ``> 0.5%`` within ``< 2.0s`` unless confirmed by ``>= 3``
    consecutive mutually-consistent ticks. Zero look-ahead.
    """

    def __init__(
        self,
        *,
        median_jump_pct: float = SPOT_SPIKE_MEDIAN_JUMP_PCT,
        fast_jump_pct: float = SPOT_SPIKE_FAST_JUMP_PCT,
        window_sec: float = SPOT_SPIKE_WINDOW_SEC,
        fast_sec: float = SPOT_SPIKE_FAST_SEC,
        confirm_ticks: int = SPOT_SPIKE_CONFIRM_TICKS,
    ) -> None:
        self._med_pct = median_jump_pct
        self._fast_pct = fast_jump_pct
        self._win_sec = window_sec
        self._fast_sec = fast_sec
        self._confirm = max(1, confirm_ticks)
        self._window: deque[tuple[float, float]] = deque()
        self._last_ts: float | None = None
        self._last_px: float | None = None
        self._pending: list[tuple[float, float, Any]] = []
        self.quarantined_count: int = 0

    def step(self, ts_sec: float, price: float, payload: Any = None) -> list[Any]:
        """Process one tick in time order; return list of newly accepted payloads."""
        while self._window and (ts_sec - self._window[0][0]) > self._win_sec:
            self._window.popleft()

        if self._last_ts is None or self._last_px is None or self._last_px <= 0.0:
            self._window.append((ts_sec, price))
            self._last_ts = ts_sec
            self._last_px = price
            return [payload]

        med_base = (
            float(median(p for _, p in self._window)) if self._window else self._last_px
        )
        jump_med = med_base > 0.0 and abs(price - med_base) / med_base > self._med_pct
        dt_prev = max(0.0, ts_sec - self._last_ts)
        jump_fast = (
            dt_prev < self._fast_sec
            and abs(price - self._last_px) / self._last_px > self._fast_pct
        )

        if not (jump_med or jump_fast):
            if self._pending:
                self.quarantined_count += len(self._pending)
                self._pending.clear()
            self._window.append((ts_sec, price))
            self._last_ts = ts_sec
            self._last_px = price
            return [payload]

        if not self._pending:
            self._pending.append((ts_sec, price, payload))
        else:
            ref_px = self._pending[-1][1]
            if ref_px > 0.0 and abs(price - ref_px) / ref_px <= self._fast_pct:
                self._pending.append((ts_sec, price, payload))
            else:
                self.quarantined_count += len(self._pending)
                self._pending = [(ts_sec, price, payload)]

        if len(self._pending) >= self._confirm:
            accepted = [item[2] for item in self._pending]
            # Flush pre-jump window so post-confirmation ticks anchor on the new regime
            # instead of flapping against stale pre-jump median ticks.
            self._window.clear()
            for pt, pp, _ in self._pending:
                while self._window and (pt - self._window[0][0]) > self._win_sec:
                    self._window.popleft()
                self._window.append((pt, pp))
                self._last_ts = pt
                self._last_px = pp
            self._pending.clear()
            return accepted
        return []

    def finalize_drop_pending(self) -> int:
        """Drop any unconfirmed buffered tail ticks at session end."""
        dropped = len(self._pending)
        if dropped > 0:
            self.quarantined_count += dropped
            self._pending.clear()
        return dropped


def quarantine_causal_spot_spikes(
    spot_df: pl.DataFrame,
    *,
    median_jump_pct: float = SPOT_SPIKE_MEDIAN_JUMP_PCT,
    fast_jump_pct: float = SPOT_SPIKE_FAST_JUMP_PCT,
    confirm_ticks: int = SPOT_SPIKE_CONFIRM_TICKS,
) -> tuple[pl.DataFrame, int]:
    """Filter unconfirmed causal SPOT spikes from a sorted tick DataFrame."""
    if spot_df.is_empty():
        return spot_df, 0
    ordered = spot_df.sort(["trade_date", "received_at_ist"])
    ts_ns = ordered["received_at_ist"].cast(pl.Datetime("ns")).to_numpy().astype("int64")
    prices = ordered["ltp"].to_numpy().astype(float)
    tdates = ordered["trade_date"].to_list()

    kept_indices: list[int] = []
    quarantined = 0
    cur_day = None
    guard: CausalSpotSpikeGuard | None = None

    for idx in range(ordered.height):
        td = tdates[idx]
        if td != cur_day or guard is None:
            if guard is not None:
                guard.finalize_drop_pending()
                quarantined += guard.quarantined_count
            cur_day = td
            guard = CausalSpotSpikeGuard(
                median_jump_pct=median_jump_pct,
                fast_jump_pct=fast_jump_pct,
                confirm_ticks=confirm_ticks,
            )
        t_sec = float(ts_ns[idx]) / 1_000_000_000.0
        kept_indices.extend(guard.step(t_sec, float(prices[idx]), idx))

    if guard is not None:
        guard.finalize_drop_pending()
        quarantined += guard.quarantined_count

    if quarantined == 0:
        return ordered, 0
    return ordered[kept_indices], quarantined


def build_spot_5m_bars(
    source: str | Path,
    *,
    include_post_1530_spot: bool = False,
    quarantine_spikes: bool = True,
) -> pl.DataFrame:
    """Resample non-stale CM-session SPOT ticks into causal 5m bars with spike quarantine.

    Hard-clips SPOT ticks to regular Cash Equities continuous hours
    (``[09:15:00, 15:29:59.999999]`` IST) by default so ``15:31-15:40`` NSE
    post-close closing-price sweeps never corrupt intraday bars or daily RV.
    """
    validate_kotak_v2_schema(source)
    lf = pl.scan_parquet(str(source)).filter(
        (pl.col("instrument_kind") == "SPOT")
        & (~pl.col("is_stale"))
        & (pl.col("ltp") > 0.0)
    )
    if not include_post_1530_spot:
        lf = lf.filter(
            (pl.col("received_at_ist").dt.time() >= time(9, 15, 0))
            & (pl.col("received_at_ist").dt.time() < time(15, 30, 0))
        )

    raw_spot = (
        lf.select(
            [
                "received_at_ist",
                "trade_date",
                "ltp",
                "forward_price",
                "basis_pts",
                "india_vix_at_tick",
            ]
        )
        .sort("received_at_ist")
        .collect(engine="streaming")
    )
    if raw_spot.is_empty():
        bars = raw_spot.rename({"received_at_ist": "bar_start_ist"}).clear()
        return bars

    if quarantine_spikes:
        raw_spot, _ = quarantine_causal_spot_spikes(raw_spot)
    if raw_spot.is_empty():
        return pl.DataFrame()

    bars = (
        raw_spot.lazy()
        .group_by_dynamic(
            "received_at_ist",
            every="5m",
            group_by="trade_date",
            closed="left",
            label="left",
        )
        .agg(
            [
                pl.col("ltp").first().alias("spot_open"),
                pl.col("ltp").max().alias("spot_high"),
                pl.col("ltp").min().alias("spot_low"),
                pl.col("ltp").last().alias("spot_close"),
                pl.len().cast(pl.Int64).alias("spot_ticks"),
                pl.col("forward_price").drop_nulls().last().alias("future_close"),
                pl.col("basis_pts").drop_nulls().last().alias("basis_close"),
                pl.col("india_vix_at_tick").drop_nulls().last().alias("india_vix_close"),
            ]
        )
        .rename({"received_at_ist": "bar_start_ist"})
        .sort("bar_start_ist")
        .collect(engine="streaming")
    )
    if bars.is_empty():
        return bars

    close_min = CAS2_CLOSE_MIN_IST if include_post_1530_spot else CM_CLOSE_MIN_IST
    span = float(close_min - CAS2_OPEN_MIN_IST)
    minutes_expr = (
        pl.col("bar_start_ist").dt.hour().cast(pl.Float64) * 60.0
        + pl.col("bar_start_ist").dt.minute().cast(pl.Float64)
    )
    return bars.with_columns(
        [
            ((minutes_expr - float(CAS2_OPEN_MIN_IST)) / span)
            .clip(0.0, 1.0)
            .round(6)
            .alias("session_time_bucket"),
            (pl.col("spot_close") / pl.col("spot_close").shift(3) - 1.0)
            .over("trade_date")
            .alias("spot_return_15m"),
            (pl.col("spot_close") / pl.col("spot_close").shift(6) - 1.0)
            .over("trade_date")
            .alias("spot_return_30m"),
            (pl.col("spot_close") / pl.col("spot_open").first() - 1.0)
            .over("trade_date")
            .alias("return_from_session_open"),
        ]
    )


def build_option_5m_features(
    source: str | Path,
    *,
    ofi_levels: int = 3,
    require_ok_greeks: bool = True,
    continuous_cm_only: bool = False,
) -> pl.DataFrame:
    """Build 5-min per-contract option features with L8 OFI, book pressure, spreads & Greeks.

    Retains CAS 2.0 continuous F&O hours ``[09:15, 15:45)`` IST by default (excluding stray
    ``>= 15:45`` closing ticks). Pass ``continuous_cm_only=True`` to align strictly with the
    ``< 15:30 IST`` Cash Market spot session.
    """
    validate_kotak_v2_schema(source)
    needed = [
        "received_at_ist",
        "trade_date",
        "trading_symbol",
        "expiry_date",
        "strike_price",
        "option_type",
        "lot_size",
        "ltp",
        "bid",
        "ask",
        "spread_pts",
        "full_spread_bps",
        "book_pressure",
        "avg_trade_price",
        "total_buy_qty",
        "total_sell_qty",
        "volume",
        "open_interest",
        "spot_at_tick",
        "forward_price",
        "basis_pts",
        "india_vix_at_tick",
        "moneyness_pts",
        "iv",
        "delta",
        "gamma",
        "vega",
        "theta_per_day",
        "greeks_status",
        *[f"bid_p{i}" for i in range(1, 6)],
        *[f"bid_q{i}" for i in range(1, 6)],
        *[f"ask_p{i}" for i in range(1, 6)],
        *[f"ask_q{i}" for i in range(1, 6)],
    ]
    close_t = time(15, 30, 0) if continuous_cm_only else time(15, 45, 0)
    filt = (
        (pl.col("instrument_kind") == "OPTION")
        & (~pl.col("is_stale"))
        & (pl.col("bid") > 0.0)
        & (pl.col("ask") >= pl.col("bid"))
        & (pl.col("received_at_ist").dt.time() >= time(9, 15, 0))
        & (pl.col("received_at_ist").dt.time() < close_t)
    )
    if require_ok_greeks:
        filt = filt & (pl.col("greeks_status") == "OK")

    lf = (
        pl.scan_parquet(str(source))
        .filter(filt)
        .select(needed)
        .sort(["trading_symbol", "received_at_ist"])
        .with_columns(
            [
                (0.5 * (pl.col("bid") + pl.col("ask"))).alias("mid"),
                _compute_ofi_expr(ofi_levels).alias("ofi_tick"),
            ]
        )
    )
    agg_exprs: list[pl.Expr] = [
        pl.col("expiry_date").last().alias("expiry_date"),
        pl.col("strike_price").last().alias("strike_price"),
        pl.col("option_type").last().alias("option_type"),
        pl.col("lot_size").last().alias("lot_size"),
        pl.len().cast(pl.Int64).alias("tick_count"),
        pl.col("mid").first().alias("mid_open"),
        pl.col("mid").max().alias("mid_high"),
        pl.col("mid").min().alias("mid_low"),
        pl.col("mid").last().alias("mid_close"),
        pl.col("ltp").last().alias("ltp_close"),
        pl.col("avg_trade_price").last().alias("vwap_close"),
        pl.col("spread_pts").median().alias("spread_pts_median"),
        pl.col("full_spread_bps").median().alias("full_spread_bps_median"),
        pl.col("book_pressure").mean().alias("book_pressure_mean"),
        pl.col("book_pressure").last().alias("book_pressure_close"),
        pl.col("ofi_tick").sum().alias("ofi_sum"),
        pl.col("total_buy_qty").last().alias("total_buy_qty_close"),
        pl.col("total_sell_qty").last().alias("total_sell_qty_close"),
        (pl.col("volume").last() - pl.col("volume").first()).clip(0).alias("volume_delta"),
        pl.col("volume").last().alias("volume_close"),
        (pl.col("open_interest").last() - pl.col("open_interest").first()).alias("oi_delta"),
        pl.col("open_interest").last().alias("oi_close"),
        pl.col("spot_at_tick").last().alias("spot_close"),
        pl.col("forward_price").drop_nulls().last().alias("forward_close"),
        pl.col("basis_pts").drop_nulls().last().alias("basis_close"),
        pl.col("india_vix_at_tick").drop_nulls().last().alias("india_vix_close"),
        pl.col("moneyness_pts").last().alias("moneyness_pts_close"),
        pl.col("iv").last().alias("iv_close"),
        pl.col("delta").last().alias("delta_close"),
        pl.col("gamma").last().alias("gamma_close"),
        pl.col("vega").last().alias("vega_close"),
        pl.col("theta_per_day").last().alias("theta_per_day_close"),
    ]
    for i in range(1, 6):
        agg_exprs.extend(
            [
                pl.col(f"bid_p{i}").last().alias(f"bid_p{i}"),
                pl.col(f"bid_q{i}").last().alias(f"bid_q{i}"),
                pl.col(f"ask_p{i}").last().alias(f"ask_p{i}"),
                pl.col(f"ask_q{i}").last().alias(f"ask_q{i}"),
            ]
        )

    return (
        lf.group_by_dynamic(
            "received_at_ist",
            every="5m",
            group_by=["trade_date", "trading_symbol"],
            closed="left",
            label="left",
        )
        .agg(agg_exprs)
        .rename({"received_at_ist": "bar_start_ist"})
        .sort(["bar_start_ist", "trading_symbol"])
        .collect(engine="streaming")
    )


def build_daily_session_rv_and_atm_iv(
    spot_5m_df: pl.DataFrame,
    option_5m_df: pl.DataFrame,
    *,
    atm_max_distance_pts: float = 75.0,
) -> pl.DataFrame:
    """Summarize daily 5-min realized variance alongside per-expiry ATM IV."""
    if spot_5m_df.is_empty():
        return pl.DataFrame(
            schema={
                "trade_date": pl.Date(),
                "expiry_date": pl.Date(),
                "spot_bars": pl.Int64(),
                "realized_var_daily": pl.Float64(),
                "realized_vol_ann": pl.Float64(),
                "atm_iv_median": pl.Float64(),
                "india_vix_median": pl.Float64(),
                "rv_to_atm_iv_ratio": pl.Float64(),
            }
        )

    rv_rows: list[dict[str, object]] = []
    for (td,), grp in spot_5m_df.sort("bar_start_ist").group_by("trade_date", maintain_order=True):
        closes = grp["spot_close"].to_list()
        rv = 0.0
        for idx in range(1, len(closes)):
            prev, curr = float(closes[idx - 1]), float(closes[idx])
            if prev > 0.0 and curr > 0.0:
                r = log(curr / prev)
                rv += r * r
        rv_ann = sqrt(rv * TRADING_DAYS_PER_YEAR) if rv > 0.0 else 0.0
        vix_med = grp["india_vix_close"].drop_nulls().median()
        rv_rows.append(
            {
                "trade_date": td,
                "spot_bars": int(grp.height),
                "realized_var_daily": rv,
                "realized_vol_ann": round(rv_ann, 6),
                "india_vix_median": round(float(vix_med), 4)
                if isinstance(vix_med, (int, float))
                else None,
            }
        )
    rv_df = pl.DataFrame(rv_rows)

    if option_5m_df.is_empty():
        return rv_df.with_columns(
            [
                pl.lit(None, dtype=pl.Date).alias("expiry_date"),
                pl.lit(None, dtype=pl.Float64).alias("atm_iv_median"),
                pl.lit(None, dtype=pl.Float64).alias("rv_to_atm_iv_ratio"),
            ]
        )

    opt_filtered = option_5m_df.filter(
        (pl.col("moneyness_pts_close").abs() <= atm_max_distance_pts)
        & pl.col("iv_close").is_not_null()
    )
    if "bar_start_ist" in spot_5m_df.columns and "bar_start_ist" in opt_filtered.columns:
        max_spot_t = spot_5m_df["bar_start_ist"].dt.time().max()
        if isinstance(max_spot_t, time) and max_spot_t < time(15, 30, 0):
            opt_cm = opt_filtered.filter(pl.col("bar_start_ist").dt.time() < time(15, 30, 0))
            if not opt_cm.is_empty():
                opt_filtered = opt_cm

    atm = (
        opt_filtered.group_by(["trade_date", "expiry_date"])
        .agg(pl.col("iv_close").median().round(6).alias("atm_iv_median"))
    )
    joined = rv_df.join(atm, on="trade_date", how="left").with_columns(
        pl.when(pl.col("atm_iv_median") > 0.0)
        .then((pl.col("realized_vol_ann") / pl.col("atm_iv_median")).round(6))
        .otherwise(None)
        .alias("rv_to_atm_iv_ratio")
    )
    return joined.select(
        [
            "trade_date",
            "expiry_date",
            "spot_bars",
            "realized_var_daily",
            "realized_vol_ann",
            "atm_iv_median",
            "india_vix_median",
            "rv_to_atm_iv_ratio",
        ]
    ).sort(["trade_date", "expiry_date"])


def process_kotak_v2_day(
    source_path: Path,
    output_dir: Path,
    *,
    ofi_levels: int = 3,
    atm_max_distance_pts: float = 75.0,
) -> KotakV2ProcessingOutput:
    """Run full streaming Silver ETL for one Kotak Neo schema=v2 capture file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    spot_5m = build_spot_5m_bars(source_path)
    opt_5m = build_option_5m_features(source_path, ofi_levels=ofi_levels)
    summary = build_daily_session_rv_and_atm_iv(
        spot_5m, opt_5m, atm_max_distance_pts=atm_max_distance_pts
    )

    spot_path = output_dir / "spot_5m.parquet"
    opt_path = output_dir / "option_5m.parquet"
    sum_path = output_dir / "session_rv_atm_iv.parquet"
    spot_5m.write_parquet(spot_path, compression="zstd")
    opt_5m.write_parquet(opt_path, compression="zstd")
    summary.write_parquet(sum_path, compression="zstd")

    return KotakV2ProcessingOutput(
        spot_5m_path=spot_path,
        option_5m_path=opt_path,
        session_rv_atm_iv_path=sum_path,
        spot_5m_rows=spot_5m.height,
        option_5m_rows=opt_5m.height,
        session_summary_rows=summary.height,
    )


def load_clean_silver_daily_rv(
    silver_root: Path,
    *,
    bronze_root: Path | None = None,
    min_spot_bars: int = MIN_FULL_CM_5M_BARS,
    require_quality_pass: bool = True,
) -> pl.DataFrame:
    """Load daily CM realized variance from Silver, excluding partial & QA-FAIL sessions.

    Prevents truncated days (e.g. ``2026-12-23`` with 32 bars) from poisoning HAR-RV
    with unscaled half-day variance. If ``require_quality_pass`` is True and
    ``bronze_root`` is supplied, requires ``quality_report.json`` status ``== "PASS"``.
    """
    files = sorted(silver_root.glob("date=*/session_rv_atm_iv.parquet"))
    empty = pl.DataFrame(
        schema={
            "trade_date": pl.Date(),
            "spot_bars": pl.Int64(),
            "realized_var_daily": pl.Float64(),
            "realized_vol_ann": pl.Float64(),
        }
    )
    if not files:
        return empty

    frames: list[pl.DataFrame] = []
    for path in files:
        day_name = path.parent.name
        if require_quality_pass and bronze_root is not None:
            qa_path = bronze_root / day_name / "quality_report.json"
            if not qa_path.exists():
                continue
            try:
                qa_status = str(json.loads(qa_path.read_text(encoding="utf-8")).get("status"))
            except (OSError, json.JSONDecodeError):
                continue
            if qa_status != "PASS":
                continue

        df = pl.read_parquet(path).select(
            ["trade_date", "spot_bars", "realized_var_daily", "realized_vol_ann"]
        )
        df = df.unique(subset=["trade_date"], keep="first").filter(
            (pl.col("spot_bars") >= min_spot_bars)
            & pl.col("realized_var_daily").is_finite()
            & (pl.col("realized_var_daily") > 0.0)
        )
        if not df.is_empty():
            frames.append(df)

    if not frames:
        return empty
    return pl.concat(frames).sort("trade_date")

