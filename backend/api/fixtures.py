"""Deterministic synthetic fixture generator for dashboard API and frontend tests.

Generated fixtures demonstrate UI/API mechanics only and are NOT evidence of edge.
Because ``*.parquet`` is git-ignored in this repository, regenerate locally anytime via:
    uv run --no-sync python -m dashboard_api.fixtures
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from core.contracts.paths import REPO_ROOT

logger = logging.getLogger(__name__)
DEFAULT_FIXTURES_ROOT = REPO_ROOT / "tests" / "fixtures"
_START_CAPITAL_INR = 2_500_000.0


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    curr = start
    while len(days) < count:
        if curr.weekday() < 5:
            days.append(curr)
        curr += timedelta(days=1)
    return days


def _build_full_run_artifacts(
    out_dir: Path,
    *,
    num_days: int,
    trade_specs: list[tuple[int, int, str, float]],
    is_paper: bool = False,
    seed: int = 42,
) -> None:
    """Write a complete, schema-exact set of fixture Parquet/JSON/MD artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    days = _trading_days(date(2024, 7, 1), num_days)

    # Synthetic NIFTY spot path
    daily_ret = rng.normal(0.0003, 0.009, size=num_days)
    spots = 24000.0 * np.cumprod(1.0 + daily_ret)
    spots = np.round(spots, 2)

    # Pre-assign active position windows from trade_specs: (sig_idx, exit_idx, exit_reason, net_pnl)
    pos_by_day: dict[int, tuple[str, str, int, int]] = {}
    trade_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    daily_pnl_override = np.zeros(num_days, dtype=np.float64)
    daily_theta = np.zeros(num_days, dtype=np.float64)
    daily_vega = np.zeros(num_days, dtype=np.float64)
    daily_opt_delta = np.zeros(num_days, dtype=np.float64)
    daily_opt_gamma = np.zeros(num_days, dtype=np.float64)
    daily_hedge_pnl = np.zeros(num_days, dtype=np.float64)
    daily_residual = np.zeros(num_days, dtype=np.float64)
    daily_explicit = np.zeros(num_days, dtype=np.float64)
    daily_slip = np.zeros(num_days, dtype=np.float64)
    exit_reason_by_day: dict[int, str] = {}
    signal_action_by_day: dict[int, str] = {}

    fill_counter = 1
    for t_idx, (sig_idx, exit_idx, exit_reason, target_gross_opt) in enumerate(
        trade_specs, start=1
    ):
        entry_idx = sig_idx + 1  # Strictly t+1 actual fill after day t signal
        pos_id = f"POS-{t_idx:04d}"
        signal_action_by_day[sig_idx] = "ENTER_SHORT_STRADDLE"
        exit_reason_by_day[exit_idx] = exit_reason
        holding = max(1, exit_idx - entry_idx + 1)

        hedge_pnl_total = float(round(rng.normal(250.0, 1200.0), 2))
        entry_explicit = 165.0
        exit_explicit = 145.0
        hedge_explicit = 52.0
        entry_slip = 60.0
        exit_slip = 55.0
        hedge_slip = 18.0
        total_explicit = entry_explicit + exit_explicit + hedge_explicit
        total_slip = entry_slip + exit_slip + hedge_slip
        total_costs = total_explicit + total_slip
        net_pnl = target_gross_opt + hedge_pnl_total - total_costs

        atm_strike = float(round(spots[entry_idx] / 50.0) * 50.0)
        lot_size = 75 if days[entry_idx] >= date(2024, 11, 20) else 50
        expiry_dt = days[min(num_days - 1, exit_idx + 5)]
        init_ref_credit = 320.0 * lot_size
        init_exec_credit = init_ref_credit - entry_slip

        trade_rows.append(
            {
                "position_id": pos_id,
                "structure_type": "SHORT_STRADDLE",
                "entry_signal_date": days[sig_idx],
                "entry_date": days[entry_idx],
                "exit_date": days[exit_idx],
                "exit_reason": exit_reason,
                "target_expiry": expiry_dt,
                "atm_strike": atm_strike,
                "lots": 1,
                "lot_size": lot_size,
                "initial_credit_ref_inr": init_ref_credit,
                "initial_credit_exec_inr": init_exec_credit,
                "gross_option_pnl_inr": target_gross_opt,
                "gross_hedge_pnl_inr": hedge_pnl_total,
                "explicit_charges_inr": total_explicit,
                "slippage_inr": total_slip,
                "total_costs_inr": total_costs,
                "net_pnl_inr": net_pnl,
                "holding_trading_days": holding,
                "hedge_rebalance_count": 1,
                "is_closed": True,
            }
        )

        # Spread daily PnL & Greek attribution across holding days (exact conservation)
        for d in range(entry_idx, exit_idx + 1):
            pos_by_day[d] = (pos_id, exit_reason, entry_idx, exit_idx)
            w = 1.0 / float(holding)
            daily_theta[d] = (target_gross_opt * 1.4) * w
            daily_vega[d] = (target_gross_opt * 0.2) * w
            daily_opt_delta[d] = (-target_gross_opt * 0.4) * w
            daily_opt_gamma[d] = (-target_gross_opt * 0.25) * w
            daily_hedge_pnl[d] = hedge_pnl_total * w
            daily_residual[d] = (target_gross_opt * 0.05) * w
            daily_pnl_override[d] = (target_gross_opt + hedge_pnl_total) * w
            if d == entry_idx:
                daily_explicit[d] += entry_explicit + hedge_explicit
                daily_slip[d] += entry_slip + hedge_slip
            if d == exit_idx:
                daily_explicit[d] += exit_explicit
                daily_slip[d] += exit_slip

        # Entry CE/PE fills + 1 futures hedge + exit CE/PE fills
        mid_hedge_idx = min(exit_idx, (entry_idx + exit_idx) // 2)
        hedge_sig_dt = days[max(0, mid_hedge_idx - 1)]
        hedge_fill_dt = days[mid_hedge_idx]
        hedge_px = float(spots[mid_hedge_idx])
        exit_sig_dt = days[max(0, exit_idx - 1)]
        fills_spec = [
            (
                "ENTRY_CE",
                f"NIFTY{atm_strike:.0f}CE",
                "OPTIDX",
                "SELL",
                days[sig_idx],
                days[entry_idx],
                165.0,
                164.6,
                82.5,
                30.0,
            ),
            (
                "ENTRY_PE",
                f"NIFTY{atm_strike:.0f}PE",
                "OPTIDX",
                "SELL",
                days[sig_idx],
                days[entry_idx],
                155.0,
                154.6,
                82.5,
                30.0,
            ),
            (
                "HEDGE_REBAL",
                "NIFTYFUT",
                "FUTIDX",
                "BUY",
                hedge_sig_dt,
                hedge_fill_dt,
                hedge_px,
                hedge_px + 0.24,
                52.0,
                18.0,
            ),
            (
                "EXIT_CE",
                f"NIFTY{atm_strike:.0f}CE",
                "OPTIDX",
                "BUY",
                exit_sig_dt,
                days[exit_idx],
                110.0,
                110.4,
                72.5,
                27.5,
            ),
            (
                "EXIT_PE",
                f"NIFTY{atm_strike:.0f}PE",
                "OPTIDX",
                "BUY",
                exit_sig_dt,
                days[exit_idx],
                105.0,
                105.4,
                72.5,
                27.5,
            ),
        ]
        for tag, sym, itype, side, s_dt, f_dt, ref_px, eff_px, exp_chg, slip_amt in fills_spec:
            brok = 20.0
            stt = round(exp_chg * 0.42, 2)
            exch = round(exp_chg * 0.20, 2)
            sebi = 0.50
            stamp = round(exp_chg * 0.05, 2) if side == "BUY" else 0.0
            gst = round(exp_chg - brok - stt - exch - sebi - stamp, 2)
            cost_rows.append(
                {
                    "fill_id": f"FILL-{fill_counter:05d}",
                    "position_id": pos_id,
                    "intent_id": f"INT-{fill_counter:05d}",
                    "signal_id": f"SIG-{fill_counter:05d}",
                    "leg_id": f"{pos_id}-{tag}",
                    "signal_date": s_dt,
                    "fill_date": f_dt,
                    "quote_date": f_dt,
                    "trade_tag": tag,
                    "contract_symbol": sym,
                    "instrument_type": itype,
                    "side": side,
                    "execution_channel": "MARKET_ORDER",
                    "quantity_lots": 1,
                    "lot_size": lot_size,
                    "quantity_units": lot_size,
                    "reference_price": ref_px,
                    "effective_fill_price": eff_px,
                    "turnover_inr": ref_px * lot_size,
                    "slippage_per_unit_inr": abs(eff_px - ref_px),
                    "slippage_inr": slip_amt,
                    "brokerage_inr": brok,
                    "stt_inr": stt,
                    "exchange_txn_inr": exch,
                    "sebi_turnover_inr": sebi,
                    "stamp_duty_inr": stamp,
                    "gst_inr": gst,
                    "total_charges_inr": exp_chg,
                    "total_cost_with_slippage_inr": exp_chg + slip_amt,
                    "cost_schedule_version": "v2-placeholder-fixture",
                    "is_placeholder_schedule": True,
                }
            )
            fill_counter += 1

    # Build equity curve rows
    eq_gross = _START_CAPITAL_INR
    eq_net = _START_CAPITAL_INR
    eq_rows: list[dict[str, Any]] = []
    daily_net_arr = np.zeros(num_days, dtype=np.float64)
    daily_gross_arr = np.zeros(num_days, dtype=np.float64)
    active_days = 0

    for d_idx, dt in enumerate(days):
        gross_d = float(daily_pnl_override[d_idx])
        exp_d = float(daily_explicit[d_idx])
        slip_d = float(daily_slip[d_idx])
        tot_c = exp_d + slip_d
        net_d = gross_d - tot_c
        eq_gross += gross_d
        eq_net += net_d
        daily_gross_arr[d_idx] = gross_d
        daily_net_arr[d_idx] = net_d
        pos_info = pos_by_day.get(d_idx)
        has_pos = pos_info is not None
        if has_pos:
            active_days += 1
        req_margin = 240_000.0 if has_pos else 0.0
        span_m = 200_000.0 if has_pos else 0.0
        expo_m = 40_000.0 if has_pos else 0.0
        ex_rsn = exit_reason_by_day.get(d_idx)
        eq_rows.append(
            {
                "trade_date": dt,
                "underlying_spot": float(spots[d_idx]),
                "cash_inr": eq_net,
                "option_mtm_inr": 0.0,
                "equity_net_inr": eq_net,
                "equity_gross_inr": eq_gross,
                "daily_option_gross_pnl_inr": gross_d - float(daily_hedge_pnl[d_idx]),
                "daily_hedge_gross_pnl_inr": float(daily_hedge_pnl[d_idx]),
                "daily_gross_pnl_inr": gross_d,
                "daily_explicit_charges_inr": exp_d,
                "daily_slippage_inr": slip_d,
                "daily_total_costs_inr": tot_c,
                "daily_net_pnl_inr": net_d,
                "theta_pnl_inr": float(daily_theta[d_idx]),
                "vega_pnl_inr": float(daily_vega[d_idx]),
                "option_delta_pnl_inr": float(daily_opt_delta[d_idx]),
                "option_gamma_pnl_inr": float(daily_opt_gamma[d_idx]),
                "hedged_delta_gamma_pnl_inr": (
                    float(daily_opt_delta[d_idx])
                    + float(daily_opt_gamma[d_idx])
                    + float(daily_hedge_pnl[d_idx])
                ),
                "residual_higher_order_pnl_inr": float(daily_residual[d_idx]),
                "has_open_position": has_pos,
                "open_position_id": pos_info[0] if pos_info is not None else None,
                "hedge_signed_lots": 1 if has_pos else 0,
                "net_delta_lots": float(rng.normal(0.0, 0.12)) if has_pos else 0.0,
                "portfolio_gamma_units": -0.002 if has_pos else 0.0,
                "portfolio_theta_per_day_inr": 1850.0 if has_pos else 0.0,
                "portfolio_vega_inr": -1200.0 if has_pos else 0.0,
                "required_span_inr": span_m,
                "required_exposure_inr": expo_m,
                "total_required_margin_inr": req_margin,
                "margin_utilization_pct": 100.0 * req_margin / max(eq_net, 1.0),
                "margin_approved": ex_rsn != "MARGIN_SHORTFALL",
                "signal_action": signal_action_by_day.get(d_idx),
                "entry_skip_reason": (
                    None
                    if (has_pos or d_idx in signal_action_by_day)
                    else "IV_RANK_BELOW_THRESHOLD"
                ),
                "exit_reason": ex_rsn,
            }
        )

    pl.DataFrame(eq_rows).write_parquet(out_dir / "equity_curve.parquet")

    trade_schema = {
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
    pl.DataFrame(trade_rows, schema=trade_schema).write_parquet(out_dir / "trade_log.parquet")

    cost_schema = {
        "fill_id": pl.String(),
        "position_id": pl.String(),
        "intent_id": pl.String(),
        "signal_id": pl.String(),
        "leg_id": pl.String(),
        "signal_date": pl.Date(),
        "fill_date": pl.Date(),
        "quote_date": pl.Date(),
        "trade_tag": pl.String(),
        "contract_symbol": pl.String(),
        "instrument_type": pl.String(),
        "side": pl.String(),
        "execution_channel": pl.String(),
        "quantity_lots": pl.Int32(),
        "lot_size": pl.Int32(),
        "quantity_units": pl.Int64(),
        "reference_price": pl.Float64(),
        "effective_fill_price": pl.Float64(),
        "turnover_inr": pl.Float64(),
        "slippage_per_unit_inr": pl.Float64(),
        "slippage_inr": pl.Float64(),
        "brokerage_inr": pl.Float64(),
        "stt_inr": pl.Float64(),
        "exchange_txn_inr": pl.Float64(),
        "sebi_turnover_inr": pl.Float64(),
        "stamp_duty_inr": pl.Float64(),
        "gst_inr": pl.Float64(),
        "total_charges_inr": pl.Float64(),
        "total_cost_with_slippage_inr": pl.Float64(),
        "cost_schedule_version": pl.String(),
        "is_placeholder_schedule": pl.Boolean(),
    }
    pl.DataFrame(cost_rows, schema=cost_schema).write_parquet(out_dir / "cost_breakdown.parquet")

    # Metrics (GROSS and NET)
    def _build_metric_row(
        scope: str,
        daily_arr: np.ndarray[Any, np.dtype[np.float64]],
    ) -> dict[str, Any]:
        eq_arr = _START_CAPITAL_INR + np.cumsum(daily_arr)
        prev = np.roll(eq_arr, 1)
        prev[0] = _START_CAPITAL_INR
        rets = daily_arr / prev
        std_r = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
        sharpe = (np.sqrt(252.0) * float(np.mean(rets)) / std_r) if std_r > 1e-12 else 0.0
        down = rets[rets < 0.0]
        d_std = float(np.std(down, ddof=1)) if down.size > 1 else 0.0
        sortino = (np.sqrt(252.0) * float(np.mean(rets)) / d_std) if d_std > 1e-12 else 0.0
        running_max = np.maximum.accumulate(eq_arr)
        dd_pct = float(np.max(100.0 * (1.0 - eq_arr / running_max)))
        tot_pnl = float(np.sum(daily_arr))
        trade_pnls = [
            (
                (t["gross_option_pnl_inr"] + t["gross_hedge_pnl_inr"])
                if scope == "GROSS"
                else t["net_pnl_inr"]
            )
            for t in trade_rows
        ]
        wins = [p for p in trade_pnls if p > 0]
        losses = [p for p in trade_pnls if p <= 0]
        n_t = len(trade_rows)
        gross_win = float(sum(wins))
        gross_loss = float(abs(sum(losses)))
        pf = (gross_win / gross_loss) if gross_loss > 0.0 else (99.0 if gross_win > 0 else 0.0)
        cagr = ((eq_arr[-1] / _START_CAPITAL_INR) ** (252.0 / float(num_days)) - 1.0) * 100.0
        return {
            "scope": scope,
            "num_trading_days": num_days,
            "starting_capital_inr": _START_CAPITAL_INR,
            "ending_equity_inr": float(eq_arr[-1]),
            "total_pnl_inr": tot_pnl,
            "total_return_pct": 100.0 * tot_pnl / _START_CAPITAL_INR,
            "cagr_pct": float(cagr),
            "annualized_vol_pct": float(std_r * np.sqrt(252.0) * 100.0),
            "sharpe_ratio": float(sharpe),
            "excess_sharpe_ratio": float(sharpe * 0.85),
            "excess_cagr_pct": float(cagr * 0.9),
            "excess_risk_free_rate_annual": 0.065,
            "collateralized_total_return_pct": 100.0 * tot_pnl / _START_CAPITAL_INR + 4.5,
            "collateralized_cagr_pct": float(cagr + 6.5),
            "return_on_avg_active_margin_pct": 100.0 * tot_pnl / 240_000.0,
            "ann_return_on_avg_active_margin_pct": 100.0 * tot_pnl / 240_000.0,
            "ann_return_on_avg_margin_pct": 100.0 * tot_pnl / 240_000.0,
            "sortino_ratio": float(sortino),
            "max_drawdown_pct": dd_pct,
            "max_drawdown_duration_days": 20 if dd_pct > 0 else 0,
            "calmar_ratio": (float(cagr) / dd_pct) if dd_pct > 1e-9 else 0.0,
            "num_trades": n_t,
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate_pct": (100.0 * len(wins) / float(n_t)) if n_t > 0 else 0.0,
            "profit_factor": pf,
            "avg_win_inr": (gross_win / float(len(wins))) if wins else 0.0,
            "avg_loss_inr": (-gross_loss / float(len(losses))) if losses else 0.0,
            "expectancy_inr": (tot_pnl / float(n_t)) if n_t > 0 else 0.0,
            "time_in_market_pct": 100.0 * float(active_days) / float(num_days),
            "avg_margin_utilization_pct": 9.6 * float(active_days) / float(num_days),
            "avg_active_margin_utilization_pct": 9.6 if active_days > 0 else 0.0,
            "max_margin_utilization_pct": 10.5 if active_days > 0 else 0.0,
            "total_explicit_charges_inr": (
                0.0 if scope == "GROSS" else float(np.sum(daily_explicit))
            ),
            "total_slippage_inr": 0.0 if scope == "GROSS" else float(np.sum(daily_slip)),
            "total_costs_with_slippage_inr": (
                0.0 if scope == "GROSS" else float(np.sum(daily_explicit + daily_slip))
            ),
        }

    pl.DataFrame(
        [_build_metric_row("GROSS", daily_gross_arr), _build_metric_row("NET", daily_net_arr)]
    ).write_parquet(out_dir / "metrics.parquet")

    # Rejected orders (2 sample rejections when trades exist)
    rej_rows = (
        [
            {
                "trade_date": days[min(num_days - 1, 25)],
                "intent_id": "REJ-0001",
                "signal_id": "SIG-R001",
                "purpose": "ENTRY_SHORT_STRADDLE",
                "required_span_inr": 2_200_000.0,
                "required_exposure_inr": 450_000.0,
                "total_required_margin_inr": 2_650_000.0,
                "available_margin_inr": 2_450_000.0,
                "utilization_ratio": 1.08,
                "rejection_reason": "MARGIN_LIMIT_BREACH",
            }
        ]
        if trade_rows
        else []
    )
    rej_schema = {
        "trade_date": pl.Date(),
        "intent_id": pl.String(),
        "signal_id": pl.String(),
        "purpose": pl.String(),
        "required_span_inr": pl.Float64(),
        "required_exposure_inr": pl.Float64(),
        "total_required_margin_inr": pl.Float64(),
        "available_margin_inr": pl.Float64(),
        "utilization_ratio": pl.Float64(),
        "rejection_reason": pl.String(),
    }
    pl.DataFrame(rej_rows, schema=rej_schema).write_parquet(out_dir / "rejected_orders.parquet")

    # Stress scenarios & cost sensitivity
    stress_rows = [
        {
            "scenario_name": "gap_down_10pct",
            "portfolio_capital_inr": _START_CAPITAL_INR,
            "spot_before": 24500.0,
            "spot_after": 22050.0,
            "iv_before": 0.16,
            "iv_after": 0.30,
            "spread_multiplier": 3.0,
            "mtm_pnl_inr": -165_000.0,
            "liquidation_charges_inr": 450.0,
            "liquidation_slippage_inr": 1_800.0,
            "total_shock_pnl_inr": -167_250.0,
            "loss_pct_of_capital": 6.69,
            "post_shock_required_margin_inr": 520_000.0,
            "post_shock_margin_approved": True,
        },
        {
            "scenario_name": "vol_spike_plus_10v",
            "portfolio_capital_inr": _START_CAPITAL_INR,
            "spot_before": 24500.0,
            "spot_after": 24500.0,
            "iv_before": 0.16,
            "iv_after": 0.26,
            "spread_multiplier": 2.0,
            "mtm_pnl_inr": -48_000.0,
            "liquidation_charges_inr": 320.0,
            "liquidation_slippage_inr": 900.0,
            "total_shock_pnl_inr": -49_220.0,
            "loss_pct_of_capital": 1.97,
            "post_shock_required_margin_inr": 380_000.0,
            "post_shock_margin_approved": True,
        },
    ]
    pl.DataFrame(stress_rows).write_parquet(out_dir / "stress_scenarios.parquet")

    gross_sum = float(np.sum(daily_gross_arr))
    cost_sum = float(np.sum(daily_explicit + daily_slip))
    cs_rows = [
        {
            "cost_multiplier": mult,
            "gross_total_pnl_inr": gross_sum,
            "explicit_charges_inr": float(np.sum(daily_explicit)) * mult,
            "slippage_inr": float(np.sum(daily_slip)) * mult,
            "total_costs_inr": cost_sum * mult,
            "net_total_pnl_inr": gross_sum - cost_sum * mult,
            "net_return_pct": 100.0 * (gross_sum - cost_sum * mult) / _START_CAPITAL_INR,
            "net_sharpe": 0.45 - 0.08 * mult,
            "net_max_drawdown_pct": 1.2 + 0.25 * mult,
            "num_trades": len(trade_rows),
        }
        for mult in (1.0, 1.5, 2.0)
    ]
    pl.DataFrame(cs_rows).write_parquet(out_dir / "cost_sensitivity.parquet")

    # In-sample parameter grid (12 cells)
    grid_rows = []
    for ivr in (40.0, 60.0, 70.0):
        for ivrv in (0.01, 0.03):
            for stop_m in (1.5, 2.0):
                sr = 0.25 + (ivr - 40.0) * 0.005 + ivrv * 2.0 - (stop_m - 1.5) * 0.1
                grid_rows.append(
                    {
                        "iv_rank_threshold": ivr,
                        "iv_rv_threshold": ivrv,
                        "stop_loss_multiple": stop_m,
                        "num_trades": max(0, int(len(trade_rows) * (1.2 - ivr / 100.0))),
                        "gross_total_pnl_inr": gross_sum * 1.1,
                        "net_total_pnl_inr": (gross_sum - cost_sum) * (0.8 + sr * 0.2),
                        "net_return_pct": 1.5 + sr,
                        "net_sharpe": round(sr, 4),
                        "net_max_drawdown_pct": round(1.8 - sr * 0.2, 4),
                        "win_rate_pct": 62.5,
                        "profit_factor": 1.45,
                        "is_best_cell": (ivr == 70.0 and ivrv == 0.03 and stop_m == 1.5),
                    }
                )
    pl.DataFrame(grid_rows).write_parquet(out_dir / "is_param_grid.parquet")

    # Daily features, forecasts, raw predictions, walk-forward metrics, quality report
    atm_iv = np.clip(0.16 + rng.normal(0.0, 0.02, size=num_days), 0.09, 0.40)
    cm_iv = atm_iv + 0.005
    rv_5d = np.clip(atm_iv - 0.015 + rng.normal(0.0, 0.01, size=num_days), 0.06, 0.40)
    rv_21d = np.clip(atm_iv - 0.010 + rng.normal(0.0, 0.008, size=num_days), 0.07, 0.38)
    rv_63d = np.clip(atm_iv - 0.008 + rng.normal(0.0, 0.006, size=num_days), 0.08, 0.35)
    regimes = ["LONG_BUILDUP", "SHORT_BUILDUP", "LONG_UNWINDING", "SHORT_COVERING"]
    feat_rows = [
        {
            "trade_date": dt,
            "underlying_spot": float(spots[i]),
            "atm_iv": float(atm_iv[i]),
            "cm_30d_atm_iv": float(cm_iv[i]),
            "iv_rank": float(np.clip(50.0 + rng.normal(0.0, 22.0), 0.0, 100.0)),
            "iv_percentile": float(np.clip(52.0 + rng.normal(0.0, 20.0), 0.0, 100.0)),
            "rv_5d": float(rv_5d[i]),
            "rv_21d": float(rv_21d[i]),
            "rv_63d": float(rv_63d[i]),
            "iv_rv_spread": float(atm_iv[i] - rv_21d[i]),
            "cm_30d_skew_25d": float(0.03 + rng.normal(0.0, 0.008)),
            "target_skew_25d": float(0.035 + rng.normal(0.0, 0.01)),
            "term_slope": float(cm_iv[i] - atm_iv[i]),
            "near_fut_basis_pct": float(0.002 + rng.normal(0.0, 0.001)),
            "pcr_oi": float(np.clip(1.0 + rng.normal(0.0, 0.18), 0.4, 2.0)),
            "fut_oi_buildup_regime": regimes[i % len(regimes)],
            "india_vix": float(atm_iv[i] * 100.0 + rng.normal(0.5, 0.8)),
            "forward_source": "FUTIDX" if i % 10 != 0 else "PCP_IMPLIED",
        }
        for i, dt in enumerate(days)
    ]
    pl.DataFrame(feat_rows).write_parquet(out_dir / "daily_features.parquet")

    fc_rows = []
    raw_pred_rows = []
    for i, dt in enumerate(days):
        if i < 20:
            continue
        fold_id = (i - 20) // 40 + 1
        pred_v = float(rv_21d[i] + rng.normal(0.0, 0.006))
        true_v = float(rv_21d[i])
        fc_rows.append({"date": dt, "rv_forecast": pred_v, "fold_id": fold_id})
        raw_pred_rows.append(
            {
                "date": dt,
                "fold_id": fold_id,
                "model_name": "har_rv",
                "y_true": true_v,
                "y_pred": pred_v,
            }
        )
    pl.DataFrame(
        fc_rows,
        schema={"date": pl.Date(), "rv_forecast": pl.Float64(), "fold_id": pl.Int32()},
    ).write_parquet(out_dir / "oos_rv_forecasts.parquet")
    pl.DataFrame(
        raw_pred_rows,
        schema={
            "date": pl.Date(),
            "fold_id": pl.Int32(),
            "model_name": pl.String(),
            "y_true": pl.Float64(),
            "y_pred": pl.Float64(),
        },
    ).write_parquet(out_dir / "raw_oos_predictions.parquet")

    wf_rows = [
        {
            "scope": "AGGREGATE",
            "fold_id": 0,
            "model_name": "har_rv",
            "n_obs": len(fc_rows),
            "rmse": 0.0061,
            "qlike": 0.0124,
            "mz_alpha": 0.01,
            "mz_beta": 0.94,
            "mz_r2": 0.62,
            "mz_wald_stat": 1.15,
            "mz_wald_pvalue": 0.56,
        },
        {
            "scope": "AGGREGATE",
            "fold_id": 0,
            "model_name": "ewma_rv",
            "n_obs": len(fc_rows),
            "rmse": 0.0079,
            "qlike": 0.0158,
            "mz_alpha": 0.03,
            "mz_beta": 0.78,
            "mz_r2": 0.51,
            "mz_wald_stat": 5.42,
            "mz_wald_pvalue": 0.06,
        },
        {
            "scope": "AGGREGATE",
            "fold_id": 0,
            "model_name": "naive_last_rv",
            "n_obs": len(fc_rows),
            "rmse": 0.0085,
            "qlike": 0.0172,
            "mz_alpha": 0.04,
            "mz_beta": 0.71,
            "mz_r2": 0.44,
            "mz_wald_stat": 8.91,
            "mz_wald_pvalue": 0.01,
        },
    ]
    pl.DataFrame(wf_rows).write_parquet(out_dir / "walk_forward_metrics.parquet")

    q_rows = [
        {
            "trade_date": dt,
            "total_rows": 420,
            "valid_rows": 415 if i % 17 != 0 else 390,
            "opt_rows": 417,
            "fut_rows": 3,
            "duplicate_contract_rows": 0,
            "zero_settle_rows": 0,
            "stale_settle_rows": 2 if i % 10 == 0 else 0,
            "zero_volume_option_rows": 45,
            "negative_price_rows": 0,
            "zero_price_rows": 0,
            "ohlc_violation_rows": 0,
            "settle_close_anomaly_rows": 1 if i % 25 == 0 else 0,
            "oi_jump_outlier_rows": 0,
            "parity_violation_rows": 2 if i % 30 == 0 else 0,
            "parity_flagged": (i % 30 == 0),
            "iv_active_opt_count": 370,
            "iv_solver_failures": 5 if i % 17 != 0 else 30,
            "iv_solver_failure_rate": (5.0 / 370.0) if i % 17 != 0 else (30.0 / 370.0),
            "quality_gate_passed": (i % 17 != 0),
        }
        for i, dt in enumerate(days)
    ]
    pl.DataFrame(q_rows).write_parquet(out_dir / "daily_quality_report.parquet")

    meta = {
        "is_synthetic": True,
        "is_placeholder_costs": True,
        "sample_status": "SYNTHETIC_PAPER_FIXTURE" if is_paper else "SYNTHETIC_FIXTURE",
        "in_sample_note": "Synthetic fixture data demonstrates pipeline/UI mechanics only.",
        "holdout_start": "2025-02-01" if not is_paper else None,
        "holdout_end": "2025-03-31" if not is_paper else None,
        "label_horizon_days": 21,
        "purge_days": 21,
        "embargo_days": 21,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "summary_report.md").write_text(
        "# Synthetic Fixture Report\n\n"
        "> **SYNTHETIC DATA - NOT EVIDENCE OF EDGE**\n\n"
        f"- Trading days: `{num_days}`\n"
        f"- Closed trades: `{len(trade_rows)}`\n",
        encoding="utf-8",
    )


def _build_missing_optional_fixture(out_dir: Path) -> None:
    """Minimal required-columns-only fixture omitting optional columns and sidecar files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    days = _trading_days(date(2025, 1, 1), 30)
    eq_rows = [
        {
            "trade_date": dt,
            "underlying_spot": 24500.0 + float(i * 10),
            "cash_inr": _START_CAPITAL_INR + float(i * 50),
            "equity_net_inr": _START_CAPITAL_INR + float(i * 50),
            "equity_gross_inr": _START_CAPITAL_INR + float(i * 60),
            "daily_gross_pnl_inr": 60.0,
            "daily_total_costs_inr": 10.0,
            "daily_net_pnl_inr": 50.0,
            "has_open_position": 5 <= i <= 12,
        }
        for i, dt in enumerate(days)
    ]
    pl.DataFrame(eq_rows).write_parquet(out_dir / "equity_curve.parquet")

    pl.DataFrame(
        [
            {
                "position_id": "MIN-0001",
                "structure_type": "SHORT_STRADDLE",
                "entry_signal_date": days[4],
                "entry_date": days[5],
                "exit_date": days[12],
                "exit_reason": "PROFIT_TARGET",
                "net_pnl_inr": 1500.0,
                "is_closed": True,
            }
        ]
    ).write_parquet(out_dir / "trade_log.parquet")

    pl.DataFrame(
        [
            {
                "scope": "NET",
                "num_trading_days": 30,
                "starting_capital_inr": _START_CAPITAL_INR,
                "ending_equity_inr": _START_CAPITAL_INR + 1500.0,
                "total_pnl_inr": 1500.0,
                "total_return_pct": 0.06,
                "cagr_pct": 0.5,
                "sharpe_ratio": 1.1,
                "sortino_ratio": 1.4,
                "max_drawdown_pct": 0.1,
                "num_trades": 1,
                "win_rate_pct": 100.0,
                "profit_factor": 99.0,
                "time_in_market_pct": 26.7,
            }
        ]
    ).write_parquet(out_dir / "metrics.parquet")

    (out_dir / "run_metadata.json").write_text(
        json.dumps({"is_synthetic": True, "is_placeholder_costs": False}, indent=2),
        encoding="utf-8",
    )


def generate_all_fixtures(root_dir: Path = DEFAULT_FIXTURES_ROOT) -> dict[str, Path]:
    """Generate all 5 deterministic dashboard fixtures under ``root_dir``."""
    paths = {
        "standard_run": root_dir / "standard_run",
        "empty_trades_run": root_dir / "empty_trades_run",
        "single_trade_run": root_dir / "single_trade_run",
        "missing_optional_run": root_dir / "missing_optional_run",
        "paper_run": root_dir / "paper_run",
    }
    _build_full_run_artifacts(
        paths["standard_run"],
        num_days=180,
        trade_specs=[
            (10, 22, "PROFIT_TARGET", 12_500.0),
            (35, 48, "STOP_LOSS", -18_200.0),
            (70, 84, "EXIT_DTE", 6_400.0),
            (105, 118, "MARGIN_SHORTFALL", -4_300.0),
            (145, 160, "EXPIRY", 9_100.0),
        ],
        seed=42,
    )
    _build_full_run_artifacts(
        paths["empty_trades_run"],
        num_days=120,
        trade_specs=[],
        seed=43,
    )
    _build_full_run_artifacts(
        paths["single_trade_run"],
        num_days=120,
        trade_specs=[(15, 28, "PROFIT_TARGET", 8_400.0)],
        seed=44,
    )
    _build_missing_optional_fixture(paths["missing_optional_run"])
    _build_full_run_artifacts(
        paths["paper_run"],
        num_days=90,
        trade_specs=[(12, 24, "PROFIT_TARGET", 5_200.0)],
        is_paper=True,
        seed=45,
    )
    logger.info("Generated %d dashboard fixtures under %s.", len(paths), root_dir)
    return paths


def main() -> int:
    """CLI entrypoint to generate deterministic local dashboard fixtures."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    generate_all_fixtures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
