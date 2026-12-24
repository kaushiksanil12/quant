"""Export paper_runner daily EOD state & fills into dashboard_api-compatible Parquet tables."""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.evaluation.backtest.config import load_cost_config

logger = logging.getLogger(__name__)

_TRADING_DAYS_PER_YEAR = 252.0

DAILY_EOD_SNAPSHOT_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date(),
    "as_of_ist": pl.Datetime("us"),
    "starting_cash_inr": pl.Float64(),
    "underlying_spot": pl.Float64(),
    "cash_inr": pl.Float64(),
    "option_mtm_inr": pl.Float64(),
    "equity_net_inr": pl.Float64(),
    "realized_gross_pnl_cum_inr": pl.Float64(),
    "unrealized_gross_pnl_inr": pl.Float64(),
    "total_costs_cum_inr": pl.Float64(),
    "net_pnl_cum_inr": pl.Float64(),
    "open_positions_count": pl.Int64(),
    "primary_open_symbol": pl.String(),
    "net_portfolio_delta_units": pl.Float64(),
    "portfolio_theta_per_day_inr": pl.Float64(),
    "portfolio_vega_inr": pl.Float64(),
}

DASHBOARD_EQUITY_SCHEMA: dict[str, pl.DataType] = {
    "trade_date": pl.Date(),
    "underlying_spot": pl.Float64(),
    "cash_inr": pl.Float64(),
    "option_mtm_inr": pl.Float64(),
    "equity_net_inr": pl.Float64(),
    "equity_gross_inr": pl.Float64(),
    "daily_option_gross_pnl_inr": pl.Float64(),
    "daily_hedge_gross_pnl_inr": pl.Float64(),
    "daily_gross_pnl_inr": pl.Float64(),
    "daily_explicit_charges_inr": pl.Float64(),
    "daily_slippage_inr": pl.Float64(),
    "daily_total_costs_inr": pl.Float64(),
    "daily_net_pnl_inr": pl.Float64(),
    "has_open_position": pl.Boolean(),
    "open_position_id": pl.String(),
    "net_delta_lots": pl.Float64(),
    "portfolio_theta_per_day_inr": pl.Float64(),
    "portfolio_vega_inr": pl.Float64(),
    "required_span_inr": pl.Float64(),
    "required_exposure_inr": pl.Float64(),
    "total_required_margin_inr": pl.Float64(),
    "margin_utilization_pct": pl.Float64(),
    "margin_approved": pl.Boolean(),
}

DASHBOARD_TRADE_LOG_SCHEMA: dict[str, pl.DataType] = {
    "position_id": pl.String(),
    "structure_type": pl.String(),
    "entry_signal_date": pl.Date(),
    "entry_date": pl.Date(),
    "exit_date": pl.Date(),
    "exit_reason": pl.String(),
    "target_expiry": pl.Date(),
    "atm_strike": pl.Float64(),
    "lots": pl.Int32(),
    "lot_size": pl.Int32(),
    "initial_credit_ref_inr": pl.Float64(),
    "initial_credit_exec_inr": pl.Float64(),
    "gross_option_pnl_inr": pl.Float64(),
    "gross_hedge_pnl_inr": pl.Float64(),
    "explicit_charges_inr": pl.Float64(),
    "slippage_inr": pl.Float64(),
    "total_costs_inr": pl.Float64(),
    "net_pnl_inr": pl.Float64(),
    "holding_trading_days": pl.Int32(),
    "hedge_rebalance_count": pl.Int32(),
    "is_closed": pl.Boolean(),
}

DASHBOARD_METRICS_SCHEMA: dict[str, pl.DataType] = {
    "scope": pl.String(),
    "num_trading_days": pl.Int64(),
    "starting_capital_inr": pl.Float64(),
    "ending_equity_inr": pl.Float64(),
    "total_pnl_inr": pl.Float64(),
    "total_return_pct": pl.Float64(),
    "cagr_pct": pl.Float64(),
    "annualized_vol_pct": pl.Float64(),
    "sharpe_ratio": pl.Float64(),
    "sortino_ratio": pl.Float64(),
    "max_drawdown_pct": pl.Float64(),
    "max_drawdown_duration_days": pl.Int64(),
    "calmar_ratio": pl.Float64(),
    "num_trades": pl.Int64(),
    "winning_trades": pl.Int64(),
    "losing_trades": pl.Int64(),
    "win_rate_pct": pl.Float64(),
    "profit_factor": pl.Float64(),
    "avg_win_inr": pl.Float64(),
    "avg_loss_inr": pl.Float64(),
    "expectancy_inr": pl.Float64(),
    "time_in_market_pct": pl.Float64(),
    "total_explicit_charges_inr": pl.Float64(),
    "total_slippage_inr": pl.Float64(),
    "total_costs_with_slippage_inr": pl.Float64(),
}


@dataclass(frozen=True)
class DashboardExportPaths:
    """Output paths written into the ``paper_live`` artifact folder."""

    snapshots_path: Path
    equity_curve_path: Path
    trade_log_path: Path
    metrics_path: Path
    metadata_path: Path


@dataclass
class _OpenFifoLot:
    token: str
    symbol: str
    option_type: str
    strike_price: float
    expiry_date: date
    entry_date: date
    entry_price: float
    lot_size: int
    remaining_lots: int
    remaining_entry_charges: float


def _atomic_write_parquet(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def upsert_daily_eod_snapshot(
    state_dir: Path,
    *,
    trade_date: date,
    as_of_ist: datetime,
    starting_cash_inr: float,
    underlying_spot: float | None,
    cash_inr: float,
    option_mtm_inr: float,
    equity_net_inr: float,
    realized_gross_pnl_cum_inr: float,
    unrealized_gross_pnl_inr: float,
    total_costs_cum_inr: float,
    net_pnl_cum_inr: float,
    open_positions_count: int,
    primary_open_symbol: str | None,
    net_portfolio_delta_units: float,
    portfolio_theta_per_day_inr: float,
    portfolio_vega_inr: float,
) -> pl.DataFrame:
    """Insert or update one trading day's EOD snapshot row idempotently."""
    snap_path = state_dir / "daily_eod_snapshots.parquet"
    naive_as_of = as_of_ist.replace(tzinfo=None) if as_of_ist.tzinfo is not None else as_of_ist
    new_row = pl.DataFrame(
        [
            {
                "trade_date": trade_date,
                "as_of_ist": naive_as_of,
                "starting_cash_inr": float(starting_cash_inr),
                "underlying_spot": (
                    float(underlying_spot)
                    if underlying_spot is not None and math.isfinite(underlying_spot)
                    else None
                ),
                "cash_inr": float(cash_inr),
                "option_mtm_inr": float(option_mtm_inr),
                "equity_net_inr": float(equity_net_inr),
                "realized_gross_pnl_cum_inr": float(realized_gross_pnl_cum_inr),
                "unrealized_gross_pnl_inr": float(unrealized_gross_pnl_inr),
                "total_costs_cum_inr": float(total_costs_cum_inr),
                "net_pnl_cum_inr": float(net_pnl_cum_inr),
                "open_positions_count": int(open_positions_count),
                "primary_open_symbol": primary_open_symbol,
                "net_portfolio_delta_units": float(net_portfolio_delta_units),
                "portfolio_theta_per_day_inr": float(portfolio_theta_per_day_inr),
                "portfolio_vega_inr": float(portfolio_vega_inr),
            }
        ],
        schema=DAILY_EOD_SNAPSHOT_SCHEMA,
    )
    if snap_path.exists():
        existing = pl.read_parquet(snap_path)
        combined = pl.concat([existing, new_row], how="vertical")
    else:
        combined = new_row

    merged = (
        combined.unique(subset=["trade_date"], keep="last")
        .sort("trade_date")
    )
    _atomic_write_parquet(snap_path, merged)
    return merged


def build_paper_trade_log_frame(trades_df: pl.DataFrame) -> pl.DataFrame:
    """Reconstruct FIFO round-trip and open-lot rows matching ``TRADE_LOG_SCHEMA``."""
    if trades_df.is_empty():
        return pl.DataFrame(schema=DASHBOARD_TRADE_LOG_SCHEMA)

    ordered = trades_df.sort(["executed_at_ist", "fill_id"])
    queues: dict[str, deque[_OpenFifoLot]] = {}
    out_rows: list[dict[str, Any]] = []
    pos_seq = 1

    for row in ordered.iter_rows(named=True):
        token = str(row["instrument_token"])
        symbol = str(row["trading_symbol"])
        side = str(row["side"]).upper()
        opt_type = str(row["option_type"]).upper()
        strike = float(row["strike_price"])
        expiry_dt = row["expiry_date"]
        t_date = row["trade_date"]
        lots = int(row["lots"])
        lot_size = int(row["lot_size"])
        price = float(row["fill_price"])
        charges = float(row["total_charges_inr"])

        if side == "BUY":
            queues.setdefault(token, deque()).append(
                _OpenFifoLot(
                    token=token,
                    symbol=symbol,
                    option_type=opt_type,
                    strike_price=strike,
                    expiry_date=expiry_dt,
                    entry_date=t_date,
                    entry_price=price,
                    lot_size=lot_size,
                    remaining_lots=lots,
                    remaining_entry_charges=charges,
                )
            )
            continue

        # SELL closes earliest open BUY lot(s) FIFO.
        lot_queue = queues.get(token)
        if not lot_queue:
            continue
        lots_to_close = lots
        exit_charge_per_lot = charges / float(max(lots, 1))
        while lots_to_close > 0 and lot_queue:
            head = lot_queue[0]
            matched = min(lots_to_close, head.remaining_lots)
            entry_charge_share = (
                head.remaining_entry_charges * (float(matched) / float(head.remaining_lots))
            )
            exit_charge_share = exit_charge_per_lot * float(matched)
            tot_charges = entry_charge_share + exit_charge_share
            qty = matched * head.lot_size
            gross_opt_pnl = (price - head.entry_price) * float(qty)
            init_debit = head.entry_price * float(qty)
            holding_days = max(1, (t_date - head.entry_date).days + 1)

            out_rows.append(
                {
                    "position_id": f"KP-POS-{pos_seq:05d}",
                    "structure_type": f"LONG_{head.option_type}",
                    # Live L1 fills execute immediately (no EOD t+1 signal lag).
                    "entry_signal_date": head.entry_date,
                    "entry_date": head.entry_date,
                    "exit_date": t_date,
                    "exit_reason": "PAPER_SELL",
                    "target_expiry": head.expiry_date,
                    "atm_strike": head.strike_price,
                    "lots": matched,
                    "lot_size": head.lot_size,
                    "initial_credit_ref_inr": -init_debit,
                    "initial_credit_exec_inr": -init_debit,
                    "gross_option_pnl_inr": gross_opt_pnl,
                    "gross_hedge_pnl_inr": 0.0,
                    "explicit_charges_inr": tot_charges,
                    "slippage_inr": 0.0,
                    "total_costs_inr": tot_charges,
                    "net_pnl_inr": gross_opt_pnl - tot_charges,
                    "holding_trading_days": holding_days,
                    "hedge_rebalance_count": 0,
                    "is_closed": True,
                }
            )
            pos_seq += 1
            head.remaining_lots -= matched
            head.remaining_entry_charges -= entry_charge_share
            lots_to_close -= matched
            if head.remaining_lots == 0:
                lot_queue.popleft()

    # Remaining open lots are exported as open rows (is_closed=False).
    for lot_queue in queues.values():
        for open_lot in lot_queue:
            if open_lot.remaining_lots <= 0:
                continue
            qty = open_lot.remaining_lots * open_lot.lot_size
            init_debit = open_lot.entry_price * float(qty)
            out_rows.append(
                {
                    "position_id": f"KP-POS-{pos_seq:05d}",
                    "structure_type": f"LONG_{open_lot.option_type}",
                    "entry_signal_date": open_lot.entry_date,
                    "entry_date": open_lot.entry_date,
                    "exit_date": None,
                    "exit_reason": None,
                    "target_expiry": open_lot.expiry_date,
                    "atm_strike": open_lot.strike_price,
                    "lots": open_lot.remaining_lots,
                    "lot_size": open_lot.lot_size,
                    "initial_credit_ref_inr": -init_debit,
                    "initial_credit_exec_inr": -init_debit,
                    "gross_option_pnl_inr": 0.0,
                    "gross_hedge_pnl_inr": 0.0,
                    "explicit_charges_inr": open_lot.remaining_entry_charges,
                    "slippage_inr": 0.0,
                    "total_costs_inr": open_lot.remaining_entry_charges,
                    "net_pnl_inr": -open_lot.remaining_entry_charges,
                    "holding_trading_days": None,
                    "hedge_rebalance_count": 0,
                    "is_closed": False,
                }
            )
            pos_seq += 1

    if not out_rows:
        return pl.DataFrame(schema=DASHBOARD_TRADE_LOG_SCHEMA)
    return pl.DataFrame(out_rows, schema=DASHBOARD_TRADE_LOG_SCHEMA).sort(
        ["entry_date", "position_id"]
    )


def build_paper_equity_curve_frame(snapshots_df: pl.DataFrame) -> pl.DataFrame:
    """Convert daily EOD snapshots into ``dashboard_api`` ``EQUITY_CURVE_SCHEMA`` rows."""
    if snapshots_df.is_empty():
        return pl.DataFrame(schema=DASHBOARD_EQUITY_SCHEMA)

    ordered = snapshots_df.sort("trade_date")
    rows: list[dict[str, Any]] = []
    prev_net = 0.0
    prev_costs = 0.0
    prev_gross = 0.0

    for idx, row in enumerate(ordered.iter_rows(named=True)):
        start_cash = float(row["starting_cash_inr"])
        if idx == 0:
            prev_net = start_cash
            prev_gross = start_cash
            prev_costs = 0.0

        eq_net = float(row["equity_net_inr"])
        costs_cum = float(row["total_costs_cum_inr"])
        eq_gross = eq_net + costs_cum
        daily_net = eq_net - prev_net
        daily_costs = costs_cum - prev_costs
        daily_gross = eq_gross - prev_gross
        opt_mtm = float(row["option_mtm_inr"])
        open_cnt = int(row["open_positions_count"])
        margin_util = 100.0 * opt_mtm / max(eq_net, 1.0) if open_cnt > 0 else 0.0

        rows.append(
            {
                "trade_date": row["trade_date"],
                "underlying_spot": row.get("underlying_spot"),
                "cash_inr": float(row["cash_inr"]),
                "option_mtm_inr": opt_mtm,
                "equity_net_inr": eq_net,
                "equity_gross_inr": eq_gross,
                "daily_option_gross_pnl_inr": daily_gross,
                "daily_hedge_gross_pnl_inr": 0.0,
                "daily_gross_pnl_inr": daily_gross,
                "daily_explicit_charges_inr": daily_costs,
                "daily_slippage_inr": 0.0,
                "daily_total_costs_inr": daily_costs,
                "daily_net_pnl_inr": daily_net,
                "has_open_position": open_cnt > 0,
                "open_position_id": row.get("primary_open_symbol"),
                "net_delta_lots": float(row.get("net_portfolio_delta_units") or 0.0),
                "portfolio_theta_per_day_inr": float(row.get("portfolio_theta_per_day_inr") or 0.0),
                "portfolio_vega_inr": float(row.get("portfolio_vega_inr") or 0.0),
                # Long-only premium paid is fully funded by cash (no short SPAN requirement).
                "required_span_inr": 0.0,
                "required_exposure_inr": 0.0,
                "total_required_margin_inr": opt_mtm if open_cnt > 0 else 0.0,
                "margin_utilization_pct": margin_util,
                "margin_approved": True,
            }
        )
        prev_net = eq_net
        prev_gross = eq_gross
        prev_costs = costs_cum

    return pl.DataFrame(rows, schema=DASHBOARD_EQUITY_SCHEMA)


def _compute_metrics_row(
    *,
    scope: str,
    starting_capital: float,
    eq_arr: np.ndarray[Any, np.dtype[np.float64]],
    daily_pnl_arr: np.ndarray[Any, np.dtype[np.float64]],
    active_days: int,
    closed_pnls: list[float],
    total_charges: float,
) -> dict[str, Any]:
    n_days = int(eq_arr.size)
    ending_eq = float(eq_arr[-1]) if n_days > 0 else starting_capital
    tot_pnl = ending_eq - starting_capital
    tot_ret_pct = 100.0 * tot_pnl / max(starting_capital, 1e-9)

    cagr = 0.0
    if n_days > 0 and ending_eq > 0.0 and starting_capital > 0.0:
        cagr = ((ending_eq / starting_capital) ** (_TRADING_DAYS_PER_YEAR / float(n_days)) - 1.0)
        cagr *= 100.0

    if n_days > 1:
        prev = np.roll(eq_arr, 1)
        prev[0] = starting_capital
        valid = prev > 0.0
        rets = np.zeros_like(daily_pnl_arr)
        rets[valid] = daily_pnl_arr[valid] / prev[valid]
        std_r = float(np.std(rets, ddof=1))
        mean_r = float(np.mean(rets))
        sharpe = (math.sqrt(_TRADING_DAYS_PER_YEAR) * mean_r / std_r) if std_r > 1e-12 else 0.0
        ann_vol = std_r * math.sqrt(_TRADING_DAYS_PER_YEAR) * 100.0
        down = rets[rets < 0.0]
        d_std = float(np.std(down, ddof=1)) if down.size > 1 else 0.0
        sortino = (math.sqrt(_TRADING_DAYS_PER_YEAR) * mean_r / d_std) if d_std > 1e-12 else 0.0
    else:
        sharpe = 0.0
        ann_vol = 0.0
        sortino = 0.0

    max_dd = 0.0
    max_dd_dur = 0
    if n_days > 0:
        run_max = np.maximum.accumulate(np.maximum(eq_arr, starting_capital))
        dd_pct = 100.0 * (1.0 - eq_arr / run_max)
        max_dd = float(np.max(dd_pct))
        curr_dur = 0
        for val in dd_pct:
            if val > 1e-9:
                curr_dur += 1
                max_dd_dur = max(max_dd_dur, curr_dur)
            else:
                curr_dur = 0

    calmar = (cagr / max_dd) if max_dd > 1e-9 else 0.0
    n_trades = len(closed_pnls)
    wins = [p for p in closed_pnls if p > 0.0]
    losses = [p for p in closed_pnls if p <= 0.0]
    gross_win = float(sum(wins))
    gross_loss = float(abs(sum(losses)))
    pf = (gross_win / gross_loss) if gross_loss > 0.0 else (99.0 if gross_win > 0.0 else 0.0)
    win_rate = (100.0 * float(len(wins)) / float(n_trades)) if n_trades > 0 else 0.0
    avg_win = (gross_win / float(len(wins))) if wins else 0.0
    avg_loss = (-gross_loss / float(len(losses))) if losses else 0.0
    expectancy = (float(sum(closed_pnls)) / float(n_trades)) if n_trades > 0 else 0.0
    tim = (100.0 * float(active_days) / float(n_days)) if n_days > 0 else 0.0
    charges_out = 0.0 if scope == "GROSS" else float(total_charges)

    return {
        "scope": scope,
        "num_trading_days": n_days,
        "starting_capital_inr": float(starting_capital),
        "ending_equity_inr": ending_eq,
        "total_pnl_inr": tot_pnl,
        "total_return_pct": tot_ret_pct,
        "cagr_pct": cagr,
        "annualized_vol_pct": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd,
        "max_drawdown_duration_days": max_dd_dur,
        "calmar_ratio": calmar,
        "num_trades": n_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": win_rate,
        "profit_factor": pf,
        "avg_win_inr": avg_win,
        "avg_loss_inr": avg_loss,
        "expectancy_inr": expectancy,
        "time_in_market_pct": tim,
        "total_explicit_charges_inr": charges_out,
        "total_slippage_inr": 0.0,
        "total_costs_with_slippage_inr": charges_out,
    }


def export_dashboard_artifacts(
    state_dir: Path,
    *,
    output_dir: Path | None = None,
    starting_cash_inr: float = 100_000.0,
) -> DashboardExportPaths:
    """Write ``equity_curve.parquet``, ``trade_log.parquet``, ``metrics.parquet``, and metadata."""
    export_dir = state_dir if output_dir is None else output_dir
    snap_path = export_dir / "daily_eod_snapshots.parquet"
    trades_path = state_dir / "trades.parquet"
    eq_path = export_dir / "equity_curve.parquet"
    tl_path = export_dir / "trade_log.parquet"
    metrics_path = export_dir / "metrics.parquet"
    meta_path = export_dir / "run_metadata.json"

    snapshots_df = (
        pl.read_parquet(snap_path)
        if snap_path.exists()
        else pl.DataFrame(schema=DAILY_EOD_SNAPSHOT_SCHEMA)
    )
    trades_df = pl.read_parquet(trades_path) if trades_path.exists() else pl.DataFrame()

    eq_df = build_paper_equity_curve_frame(snapshots_df)
    tl_df = build_paper_trade_log_frame(trades_df)

    closed_df = tl_df.filter(pl.col("is_closed")) if not tl_df.is_empty() else tl_df
    closed_gross = (
        [float(x) for x in closed_df.get_column("gross_option_pnl_inr").to_list()]
        if not closed_df.is_empty()
        else []
    )
    closed_net = (
        [float(x) for x in closed_df.get_column("net_pnl_inr").to_list()]
        if not closed_df.is_empty()
        else []
    )

    eq_gross_arr = (
        eq_df.get_column("equity_gross_inr").to_numpy().astype(np.float64)
        if not eq_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )
    eq_net_arr = (
        eq_df.get_column("equity_net_inr").to_numpy().astype(np.float64)
        if not eq_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )
    pnl_gross_arr = (
        eq_df.get_column("daily_gross_pnl_inr").to_numpy().astype(np.float64)
        if not eq_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )
    pnl_net_arr = (
        eq_df.get_column("daily_net_pnl_inr").to_numpy().astype(np.float64)
        if not eq_df.is_empty()
        else np.empty(0, dtype=np.float64)
    )
    active_days = (
        int(eq_df.filter(pl.col("has_open_position")).height) if not eq_df.is_empty() else 0
    )
    total_charges = (
        float(eq_df.get_column("daily_total_costs_inr").sum() or 0.0)
        if not eq_df.is_empty()
        else 0.0
    )

    metrics_df = pl.DataFrame(
        [
            _compute_metrics_row(
                scope="GROSS",
                starting_capital=starting_cash_inr,
                eq_arr=eq_gross_arr,
                daily_pnl_arr=pnl_gross_arr,
                active_days=active_days,
                closed_pnls=closed_gross,
                total_charges=0.0,
            ),
            _compute_metrics_row(
                scope="NET",
                starting_capital=starting_cash_inr,
                eq_arr=eq_net_arr,
                daily_pnl_arr=pnl_net_arr,
                active_days=active_days,
                closed_pnls=closed_net,
                total_charges=total_charges,
            ),
        ],
        schema=DASHBOARD_METRICS_SCHEMA,
    )

    _atomic_write_parquet(eq_path, eq_df)
    _atomic_write_parquet(tl_path, tl_df)
    _atomic_write_parquet(metrics_path, metrics_df)
    if export_dir != state_dir and trades_path.exists():
        _atomic_write_parquet(export_dir / "trades.parquet", trades_df)

    cost_cfg = load_cost_config(warn_on_placeholder=False)
    any_placeholder = any(v.is_placeholder for v in cost_cfg.versions)
    metadata = {
        "is_synthetic": False,
        "is_placeholder_costs": any_placeholder,
        "sample_status": "FORWARD_PAPER",
        "in_sample_note": (
            "Live/replayed Kotak Neo long-only paper trading ledger "
            f"(Rs {starting_cash_inr:,.0f} virtual cash). Live L1 fills have "
            "entry_signal_date == entry_date."
        ),
    }
    _atomic_write_text(meta_path, json.dumps(metadata, indent=2))
    logger.info(
        "Exported dashboard artifacts to %s (days=%d, trade_rows=%d).",
        export_dir,
        eq_df.height,
        tl_df.height,
    )
    return DashboardExportPaths(
        snapshots_path=snap_path,
        equity_curve_path=eq_path,
        trade_log_path=tl_path,
        metrics_path=metrics_path,
        metadata_path=meta_path,
    )
