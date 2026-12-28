"""Unit tests for Stage 2 intraday_v2 features, verified costs, labels, and look-ahead."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.data_processing.intraday_v2_dataset import (
    LABEL_STOP,
    LABEL_TARGET,
    LABEL_TIMEOUT,
    DatasetBuilderConfig,
    _simulate_fixed_exit_label,
    build_intraday_v2_dataset,
    compute_overlap_weights,
    compute_round_trip_option_costs,
    load_intraday_cost_schedules,
    resolve_intraday_cost_schedule,
)
from ml.data_processing.intraday_v2_features import (
    BASELINE_FEATURE_NAMES,
    CANDIDATE_FEATURE_NAMES,
    compute_intraday_v2_features_at,
    trading_days_between,
)
from ml.data_processing.market_calendar import load_holidays


def _make_minimal_v2_ticks(
    trade_date: date, *, spike_after: datetime | None = None
) -> pl.DataFrame:
    """Create valid 68-column Kotak schema=v2 synthetic ticks spanning 09:15..10:30 IST."""
    rows: list[dict[str, Any]] = []
    start = datetime.combine(trade_date, datetime.min.time()) + timedelta(hours=9, minutes=15)
    expiry = date(2026, 12, 29)
    seq = 0
    for m in range(76):  # 09:15..10:30 (76 minutes)
        ts = start + timedelta(minutes=m)
        is_fut = spike_after is not None and ts > spike_after
        spot_px = 25000.0 + m * 2.0 + (500.0 if is_fut else 0.0)
        fut_px = spot_px + 40.0
        common = {
            "schema_version": "v2",
            "pricing_model_version": "black76_v1",
            "risk_free_rate": 0.065,
            "received_at_ist": ts,
            "received_epoch_ms": int(ts.timestamp() * 1000),
            "exchange_time_ist": ts,
            "has_exchange_time": True,
            "is_stale": False,
            "trade_date": trade_date,
            "lot_size": 75,
            "avg_trade_price": 0.0,
            "total_buy_qty": 1000,
            "total_sell_qty": 800,
            "spot_at_tick": spot_px,
            "forward_price": fut_px,
            "basis_pts": 40.0,
            "india_vix_at_tick": 13.0,
            "greeks_status": "OK",
        }
        # Spot
        seq += 1
        rows.append(
            {
                **common,
                "instrument_kind": "SPOT",
                "trading_symbol": "NIFTY",
                "expiry_date": None,
                "strike_price": None,
                "option_type": None,
                "moneyness_pts": 0.0,
                "ltp": spot_px,
                "bid": 0.0,
                "ask": 0.0,
                "spread_pts": 0.0,
                "full_spread_bps": 0.0,
                "book_pressure": 0.0,
                "volume": 0,
                "open_interest": 0,
                "iv": None,
                "delta": None,
                "gamma": None,
                "vega": None,
                "theta_per_day": None,
                "sequence_no": seq,
                **{f"bid_p{i}": 0.0 for i in range(1, 6)},
                **{f"bid_q{i}": 0 for i in range(1, 6)},
                **{f"ask_p{i}": 0.0 for i in range(1, 6)},
                **{f"ask_q{i}": 0 for i in range(1, 6)},
            }
        )
        # Future
        seq += 1
        rows.append(
            {
                **common,
                "instrument_kind": "FUTURE",
                "trading_symbol": "NIFTY26DECFUT",
                "expiry_date": expiry,
                "strike_price": None,
                "option_type": "XX",
                "moneyness_pts": 0.0,
                "ltp": fut_px,
                "bid": fut_px - 1.0,
                "ask": fut_px + 1.0,
                "spread_pts": 2.0,
                "full_spread_bps": 0.8,
                "book_pressure": 0.1,
                "volume": 1000 * (m + 1),
                "open_interest": 100000,
                "iv": None,
                "delta": None,
                "gamma": None,
                "vega": None,
                "theta_per_day": None,
                "sequence_no": seq,
                **{f"bid_p{i}": fut_px - i for i in range(1, 6)},
                **{f"bid_q{i}": 100 for i in range(1, 6)},
                **{f"ask_p{i}": fut_px + i for i in range(1, 6)},
                **{f"ask_q{i}": 100 for i in range(1, 6)},
            }
        )
        # ATM CE (rises to trigger +30% target) & ATM PE (falls to trigger -12% stop)
        ce_bid = 100.0 + m * 2.0 + (50.0 if is_fut else 0.0)
        pe_bid = max(10.0, 100.0 - m * 1.5 - (30.0 if is_fut else 0.0))
        for ot, bp_val, opt_bid, opt_ask in (
            ("CE", 0.2, ce_bid, ce_bid + 1.0),
            ("PE", -0.3, pe_bid, pe_bid + 1.0),
        ):
            seq += 1
            rows.append(
                {
                    **common,
                    "instrument_kind": "OPTION",
                    "trading_symbol": f"NIFTY26DEC25050{ot}",
                    "expiry_date": expiry,
                    "strike_price": 25050.0,
                    "option_type": ot,
                    "moneyness_pts": 0.0,
                    "ltp": 0.5 * (opt_bid + opt_ask),
                    "bid": opt_bid,
                    "ask": opt_ask,
                    "spread_pts": opt_ask - opt_bid,
                    "full_spread_bps": 100.0 * (opt_ask - opt_bid) / opt_bid,
                    "book_pressure": bp_val,
                    "volume": 500 * (m + 1),
                    "open_interest": 50000,
                    "iv": 0.12,
                    "delta": 0.5 if ot == "CE" else -0.5,
                    "gamma": 0.001,
                    "vega": 10.0,
                    "theta_per_day": -8.0,
                    "sequence_no": seq,
                    **{f"bid_p{i}": opt_bid - 0.05 * (i - 1) for i in range(1, 6)},
                    **{f"bid_q{i}": 75 * (2 if ot == "CE" else 1) for i in range(1, 6)},
                    **{f"ask_p{i}": opt_ask + 0.05 * (i - 1) for i in range(1, 6)},
                    **{f"ask_q{i}": 75 * (1 if ot == "CE" else 2) for i in range(1, 6)},
                }
            )
    return pl.DataFrame(rows)


def test_verified_cost_schedule_math_base_and_stress() -> None:
    schedules = load_intraday_cost_schedules()
    sched = resolve_intraday_cost_schedule(schedules, date(2026, 12, 24))
    assert sched.version == "v4-verified-2026-nse-ttl-ipft"
    assert sched.is_placeholder is False
    assert math.isclose(sched.exchange_txn_premium_rate, 0.0003553, rel_tol=1e-12)
    assert math.isclose(sched.stt_sell_premium_rate, 0.0015, rel_tol=1e-12)

    costs = compute_round_trip_option_costs(
        entry_ask=100.0, exit_bid=120.0, lot_size=75, schedule=sched
    )
    buy_val = 7500.0
    sell_val = 9000.0
    tot_val = 16500.0
    expected_txn = tot_val * 0.0003553
    expected_sebi = tot_val * 0.000001
    expected_stamp = buy_val * 0.00003
    expected_stt = sell_val * 0.0015
    expected_base = expected_txn + expected_sebi + expected_stamp + expected_stt + 0.18 * (
        expected_txn + expected_sebi
    )
    expected_stress = expected_base + 40.0 * 1.18
    assert math.isclose(costs["costs_base_inr"], expected_base, rel_tol=1e-12)
    assert math.isclose(costs["costs_stress_inr"], expected_stress, rel_tol=1e-12)


def test_trading_days_to_expiry_skips_verified_christmas_holiday() -> None:
    holidays = load_holidays()
    # 2026-12-24 (Thu) -> 2026-12-29 (Tue): skip Dec 25 (Fri Christmas), 26 (Sat), 27 (Sun)
    # Remaining trading days: Dec 28 (Mon), Dec 29 (Tue) = 2 trading days!
    assert trading_days_between(date(2026, 12, 24), date(2026, 12, 29), holidays=holidays) == 2


def test_fixed_exit_labels_target_stop_timeout_and_latency() -> None:
    cfg = DatasetBuilderConfig(
        target_pct=0.30,
        stop_pct=0.12,
        max_hold_minutes=30,
        entry_latency_ms=250,
        exit_latency_ms=250,
    )
    t0 = datetime(2026, 12, 24, 10, 0, 0)
    dec_ns = int(np.datetime64(t0, "ns").astype("int64"))
    cutoff_ns = int(np.datetime64(t0 + timedelta(minutes=60), "ns").astype("int64"))

    def _ns(dt: datetime) -> int:
        return int(np.datetime64(dt, "ns").astype("int64"))

    # TARGET hit (+30% from entry ask 100.0 => bid >= 130.0), with latency-shifted exit fill.
    ts_target = np.array(
        [
            _ns(t0 + timedelta(milliseconds=100)),  # too early (< 250ms latency)
            _ns(t0 + timedelta(milliseconds=300)),  # entry fill ask = 100.0
            _ns(t0 + timedelta(seconds=60)),  # trigger bid = 131.0 (+31%)
            _ns(t0 + timedelta(seconds=60, milliseconds=300)),  # exit fill bid = 128.0
        ]
    )
    res_t, _ = _simulate_fixed_exit_label(
        opt_ts_ns=ts_target,
        opt_bid=np.array([99.0, 99.0, 131.0, 128.0]),
        opt_ask=np.array([50.0, 100.0, 132.0, 129.0]),
        decision_ns=dec_ns,
        cutoff_ns=cutoff_ns,
        cfg=cfg,
    )
    assert res_t is not None
    assert res_t["label"] == LABEL_TARGET
    assert res_t["exit_reason"] == "TARGET"
    assert res_t["entry_ask"] == 100.0
    assert res_t["exit_bid"] == 128.0  # latency-shifted fill!

    # STOP hit (-12% from entry ask 100.0 => bid <= 88.0)
    res_s, _ = _simulate_fixed_exit_label(
        opt_ts_ns=ts_target,
        opt_bid=np.array([99.0, 99.0, 87.5, 86.0]),
        opt_ask=np.array([50.0, 100.0, 89.0, 87.0]),
        decision_ns=dec_ns,
        cutoff_ns=cutoff_ns,
        cfg=cfg,
    )
    assert res_s is not None and res_s["label"] == LABEL_STOP and res_s["exit_bid"] == 86.0

    # TIMEOUT after 30 minutes
    ts_to = np.array([_ns(t0 + timedelta(seconds=1)), _ns(t0 + timedelta(minutes=29))])
    res_to, _ = _simulate_fixed_exit_label(
        opt_ts_ns=ts_to,
        opt_bid=np.array([99.0, 105.0]),
        opt_ask=np.array([100.0, 106.0]),
        decision_ns=dec_ns,
        cutoff_ns=cutoff_ns,
        cfg=cfg,
    )
    assert res_to is not None and res_to["label"] == LABEL_TIMEOUT and res_to["exit_bid"] == 105.0


def test_overlap_weights_penalize_concurrency() -> None:
    d = date(2026, 12, 24)
    # Two overlapping trades + one isolated trade on the same contract.
    entry_ns = np.array([0, 10, 100], dtype="int64")
    exit_ns = np.array([20, 30, 120], dtype="int64")
    weights, n_eff = compute_overlap_weights(entry_ns, exit_ns, [(d, "A"), (d, "A"), (d, "A")])
    assert math.isclose(float(np.mean(weights)), 1.0, rel_tol=1e-12)
    assert weights[2] > weights[0]
    assert 1.0 < n_eff < 3.0


def test_intraday_v2_features_strict_no_lookahead() -> None:
    td = date(2026, 12, 24)
    dec_dt = datetime(2026, 12, 24, 10, 0, 0)
    base = _make_minimal_v2_ticks(td, spike_after=None)
    pert = _make_minimal_v2_ticks(td, spike_after=dec_dt)
    holidays = load_holidays()

    def _run_on(df: pl.DataFrame) -> dict[str, Any]:
        spot = df.filter(pl.col("instrument_kind") == "SPOT").sort("received_at_ist")
        fut = df.filter(pl.col("instrument_kind") == "FUTURE").sort("received_at_ist")
        opt = df.filter(pl.col("trading_symbol") == "NIFTY26DEC25050CE").sort("received_at_ist")
        opt_causal = opt.filter(pl.col("received_at_ist") <= dec_dt)
        latest = opt_causal.tail(1).to_dicts()[0]
        return compute_intraday_v2_features_at(
            decision_time_ist=dec_dt,
            trade_date=td,
            expiry_date=date(2026, 12, 29),
            spot_ts_ns=spot["received_at_ist"].cast(pl.Datetime("ns")).to_numpy().astype("int64"),
            spot_ltp=spot["ltp"].to_numpy().astype(np.float64),
            fut_ts_ns=fut["received_at_ist"].cast(pl.Datetime("ns")).to_numpy().astype("int64"),
            fut_ltp=fut["ltp"].to_numpy().astype(np.float64),
            fut_vol=fut["volume"].to_numpy().astype(np.float64),
            opt_window_df=opt,  # intentionally pass future rows too; function must ignore them!
            opt_latest_row=latest,
            holidays=holidays,
        )

    f_base = _run_on(base)
    f_pert = _run_on(pert)
    for feat in (*BASELINE_FEATURE_NAMES, *CANDIDATE_FEATURE_NAMES):
        assert f_base[feat] == f_pert[feat], f"Look-ahead leak in {feat}!"
    assert f_base["trading_days_to_expiry"] == 2
    assert f_base["india_vix_level"] == 13.0
    assert f_base["basis_pts"] == 40.0
    assert f_base["spread_bps"] is not None and f_base["spread_bps"] > 0.0


def test_late_session_start_nulls_opening_momentum() -> None:
    td = date(2026, 12, 24)
    late_start = datetime(2026, 12, 24, 12, 53, 0)
    dec_dt = datetime(2026, 12, 24, 13, 45, 0)
    spot_ts = np.array(
        [
            int(np.datetime64(late_start, "ns").astype("int64")),
            int(np.datetime64(dec_dt, "ns").astype("int64")),
        ]
    )
    feats = compute_intraday_v2_features_at(
        decision_time_ist=dec_dt,
        trade_date=td,
        expiry_date=date(2026, 12, 29),
        spot_ts_ns=spot_ts,
        spot_ltp=np.array([25000.0, 25100.0]),
        fut_ts_ns=np.empty(0, dtype="int64"),
        fut_ltp=np.empty(0, dtype=np.float64),
        fut_vol=np.empty(0, dtype=np.float64),
        opt_window_df=pl.DataFrame({"received_at_ist": pl.Series([], dtype=pl.Datetime("us"))}),
        opt_latest_row=None,
        holidays=load_holidays(),
    )
    assert feats["opening_momentum_30m"] is None
    assert feats["opening_momentum_30m_reason"] == "late_session_start"


def test_require_quality_pass_skips_failed_day(tmp_path: Path) -> None:
    td = date(2026, 12, 24)
    day_dir = tmp_path / "date=2026-12-24"
    day_dir.mkdir()
    ticks_path = day_dir / "ticks_v2.parquet"
    _make_minimal_v2_ticks(td).write_parquet(ticks_path)
    (day_dir / "quality_report.json").write_text('{"status": "FAIL"}', encoding="utf-8")
    try:
        build_intraday_v2_dataset(
            ticks_paths=[ticks_path],
            output_dir=tmp_path / "out",
            cfg=DatasetBuilderConfig(require_quality_pass=True),
        )
        raise AssertionError("Expected ValueError when all days fail QA")
    except ValueError as exc:
        assert "No valid decision rows" in str(exc)


def test_end_to_end_dataset_builder_ce_pe_and_dual_brokerage(tmp_path: Path) -> None:
    td = date(2026, 12, 24)
    ticks_path = tmp_path / "ticks_v2.parquet"
    _make_minimal_v2_ticks(td).write_parquet(ticks_path)
    out_dir = tmp_path / "ds"
    ds_path, manifest = build_intraday_v2_dataset(
        ticks_paths=[ticks_path],
        output_dir=out_dir,
        cfg=DatasetBuilderConfig(
            decision_interval_sec=300,
            strike_band_pts=50.0,
            max_entry_wait_sec=90.0,
        ),
    )
    assert ds_path.exists()
    df = pl.read_parquet(ds_path)
    assert set(df["option_type"].to_list()) == {"CE", "PE"}
    assert manifest["cost_schedule_versions"] == ["v4-verified-2026-nse-ttl-ipft"]
    # Stress (Rs 20/order * 2 * 1.18 = 47.20) must exceed base (Rs 0) exactly.
    diff = (df["costs_stress_inr"] - df["costs_base_inr"]).to_numpy()
    assert np.allclose(diff, 47.20, rtol=1e-9)
    # Check CE and PE carry distinct contract-specific book_pressure values.
    ce_bp = df.filter(pl.col("option_type") == "CE")["book_pressure"][0]
    pe_bp = df.filter(pl.col("option_type") == "PE")["book_pressure"][0]
    assert ce_bp != pe_bp
    # Check naive IST timestamps did not shift by +05:30!
    first_entry = df["entry_time_ist"].min()
    assert isinstance(first_entry, datetime)
    assert first_entry.hour == 9


def test_missing_exit_quote_fallback_prevents_lookahead_drop() -> None:
    import numpy as np

    from ml.data_processing.intraday_v2_dataset import (
        DatasetBuilderConfig,
        _simulate_fixed_exit_label,
    )

    base = datetime(2026, 12, 24, 10, 0, 0)
    dec_ns = int(np.datetime64(base, "ns").astype("int64"))
    cutoff_ns = int(np.datetime64(datetime(2026, 12, 24, 15, 10, 0), "ns").astype("int64"))
    # Entry tick exists at +1s, then NO future ticks arrive before cutoff!
    ts = np.array([int(np.datetime64(base + timedelta(seconds=1), "ns").astype("int64"))])
    bid = np.array([100.0])
    ask = np.array([100.5])

    res_fb, reason_fb = _simulate_fixed_exit_label(
        opt_ts_ns=ts,
        opt_bid=bid,
        opt_ask=ask,
        decision_ns=dec_ns,
        cutoff_ns=cutoff_ns,
        cfg=DatasetBuilderConfig(missing_exit_policy="fallback_worst_case"),
        is_expiry_day=False,
    )
    assert res_fb is not None and reason_fb is None
    assert res_fb["exit_quote_source"] == "WORST_CASE_ZERO"
    assert res_fb["exit_bid"] == 0.0

    # On expiry day, fallback uses intrinsic value cleanly.
    res_exp, _ = _simulate_fixed_exit_label(
        opt_ts_ns=ts,
        opt_bid=bid,
        opt_ask=ask,
        decision_ns=dec_ns,
        cutoff_ns=cutoff_ns,
        cfg=DatasetBuilderConfig(missing_exit_policy="fallback_worst_case"),
        is_expiry_day=True,
        option_type="CE",
        strike_price=25500.0,
        spot_at_cutoff=25580.0,
    )
    assert res_exp is not None
    assert res_exp["exit_quote_source"] == "EXPIRY_INTRINSIC_FALLBACK"
    assert res_exp["exit_bid"] == 80.0

    # Legacy opt-in "drop" policy explicitly reports missing_exit_quote reason.
    res_drop, reason_drop = _simulate_fixed_exit_label(
        opt_ts_ns=ts,
        opt_bid=bid,
        opt_ask=ask,
        decision_ns=dec_ns,
        cutoff_ns=cutoff_ns,
        cfg=DatasetBuilderConfig(missing_exit_policy="drop"),
    )
    assert res_drop is None and reason_drop == "missing_exit_quote_no_future_ticks"
