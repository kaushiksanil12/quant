"""Unit tests for standalone ml/collector v2 (zero network, zero secrets)."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

EC2_DIR = Path(__file__).resolve().parent.parent
if str(EC2_DIR) not in sys.path:
    sys.path.insert(0, str(EC2_DIR))

import collect  # noqa: E402
import quality_report  # noqa: E402
import recompute_iv_black76  # noqa: E402


def test_audited_schema_and_v2_path_separation(tmp_path: Path) -> None:
    required_cols = {
        "schema_version",
        "pricing_model_version",
        "risk_free_rate",
        "received_at_ist",
        "received_at_ms",
        "received_epoch_ms",
        "exchange_time_ist",
        "has_exchange_time",
        "quote_age_ms",
        "is_stale",
        "instrument_kind",
        "trading_symbol",
        "expiry_date",
        "strike_price",
        "option_type",
        "ltp",
        "volume",
        "open_interest",
        "spot_at_tick",
        "forward_price",
        "india_vix_at_tick",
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
    missing = required_cols - set(collect.TICK_SCHEMA.keys())
    assert not missing, f"Missing schema columns: {sorted(missing)}"

    day = date(2026, 12, 23)
    v2_dir = collect.v2_day_dir(tmp_path, day)
    assert "schema=v2" in str(v2_dir)
    assert str(collect.backfill_parquet_path(tmp_path, day)) != str(v2_dir / "ticks_v2.parquet")


def test_standalone_and_read_only_guard() -> None:
    for fname in ("collect.py", "quality_report.py", "recompute_iv_black76.py"):
        src = (EC2_DIR / fname).read_text(encoding="utf-8")
        for forbidden in (
            "from backend",
            "import backend",
            "from core",
            "import core",
            "from ml",
            "import ml",
            "from adapters_kotak",
            "import adapters_kotak",
            "from paper_runner",
            "import paper_runner",
            "from dashboard_api",
            "place_order",
            "modify_order",
            "cancel_order",
        ):
            assert forbidden not in src, f"{fname} contains forbidden ref: {forbidden}"


def test_dated_market_hours_cas_2() -> None:
    mh = collect.load_market_hours(EC2_DIR / "market_hours.yaml")
    pre = collect.resolve_market_hours(mh, date(2026, 12, 4))
    assert pre.non_expiring_close_ist == "15:30"
    assert pre.collector_stop_ist == "15:35"

    post = collect.resolve_market_hours(mh, date(2026, 12, 7))
    assert post.open_ist == "09:15"
    assert post.non_expiring_close_ist == "15:45"
    assert post.expiring_index_close_ist == "15:30"
    assert post.collector_stop_ist == "15:47"

    exp_today = collect.contract_expiry_close_ist(date(2026, 12, 29), date(2026, 12, 29), post)
    exp_later = collect.contract_expiry_close_ist(date(2027, 1, 5), date(2026, 12, 29), post)
    assert (exp_today.hour, exp_today.minute) == (15, 30)
    assert (exp_later.hour, exp_later.minute) == (15, 45)


def test_sticky_selection_two_nearest_expiries_no_dte_filter() -> None:
    today = date(2026, 12, 23)
    # Two expiries far beyond 3 DTE (6 DTE and 13 DTE) must STILL be collected
    e1, e2, e3 = date(2026, 12, 29), date(2027, 1, 5), date(2027, 1, 12)
    contracts = [
        collect.Contract("nse_fo", "f1", "NIFTYFUT", "XX", e1, 0.0, 65, 0.05),
        collect.Contract("nse_fo", "c_atm", "NIFTY_E1_ATM_CE", "CE", e1, 25050.0, 65, 0.05),
        collect.Contract("nse_fo", "c_prem", "NIFTY_E2_PREM_CE", "CE", e2, 25800.0, 65, 0.05),
        collect.Contract("nse_fo", "c_skip", "NIFTY_E2_HIGH_CE", "CE", e2, 24000.0, 65, 0.05),
        collect.Contract("nse_fo", "c_e3", "NIFTY_E3_CE", "CE", e3, 25000.0, 65, 0.05),
    ]
    prices = {"c_atm": 180.0, "c_prem": 35.0, "c_skip": 950.0, "c_e3": 35.0}
    existing: dict[str, collect.Contract] = {
        "c_old": collect.Contract("nse_fo", "c_old", "NIFTY_OLD_CE", "CE", e1, 26500.0, 65, 0.05)
    }
    added = collect.select_sticky_universe(
        contracts,
        existing_map=existing,
        spot=25000.0,
        today_ist=today,
        option_prices=prices,
        num_expiries=2,
        premium_min_inr=10.0,
        premium_max_inr=80.0,
        atm_band_points=100.0,
        max_subscriptions=10,
    )
    toks = {c.instrument_token for c in added}
    assert toks == {"f1", "c_atm", "c_prem"}
    assert "c_e3" not in toks and "c_skip" not in toks
    # Sticky check: existing contract stays untouched
    assert "c_old" in existing


def test_black76_reasons_and_offline_recompute(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 12, 0, 0)
    exp_close = datetime(2026, 12, 29, 15, 30, 0)
    # Valid deep-ITM put solved via forward price (F > S)
    px_pe, *_ = collect._black76_price_and_greeks(25420.0, 25850.0, 6.0 / 365.0, 0.065, 0.125, "PE")
    res_ok = collect.compute_option_iv_and_greeks(
        market_price=px_pe,
        spot=25370.0,
        strike=25850.0,
        expiry_close_ist=exp_close,
        now_ist=now,
        opt_type="PE",
        forward_price=25420.0,
    )
    assert res_ok[7] == "OK" and res_ok[0] is not None and 0.10 < res_ok[0] < 0.16

    res_below = collect.compute_option_iv_and_greeks(
        market_price=1.0,
        spot=25370.0,
        strike=25850.0,
        expiry_close_ist=exp_close,
        now_ist=now,
        opt_type="PE",
        forward_price=25420.0,
    )
    assert res_below[0] is None and res_below[7] == "below_intrinsic"

    res_bad_px = collect.compute_option_iv_and_greeks(
        market_price=0.0,
        spot=25370.0,
        strike=25400.0,
        expiry_close_ist=exp_close,
        now_ist=now,
        opt_type="CE",
    )
    assert res_bad_px[0] is None and res_bad_px[7] == "invalid_market_price"

    # Recompute legacy file without modifying original
    legacy_path = tmp_path / "ticks.parquet"
    pl.DataFrame(
        [
            {
                "received_at_ist": now,
                "trade_date": date(2026, 12, 23),
                "instrument_kind": "FUTURE",
                "expiry_date": date(2026, 12, 29),
                "strike_price": None,
                "option_type": None,
                "ltp": 25420.0,
                "bid": 25418.0,
                "ask": 25422.0,
                "spot_at_tick": 25370.0,
                "iv": None,
                "sequence_no": 1,
            },
            {
                "received_at_ist": now + timedelta(seconds=1),
                "trade_date": date(2026, 12, 23),
                "instrument_kind": "OPTION",
                "expiry_date": date(2026, 12, 29),
                "strike_price": 25850.0,
                "option_type": "PE",
                "ltp": px_pe,
                "bid": px_pe - 0.2,
                "ask": px_pe + 0.2,
                "spot_at_tick": 25370.0,
                "iv": None,
                "sequence_no": 2,
            },
        ]
    ).write_parquet(legacy_path)
    orig_bytes = legacy_path.read_bytes()
    out_path = recompute_iv_black76.recompute_file(legacy_path)
    assert legacy_path.read_bytes() == orig_bytes
    rec_df = pl.read_parquet(out_path)
    opt_row = rec_df.filter(pl.col("instrument_kind") == "OPTION").to_dicts()[0]
    assert opt_row["greeks_status"] == "OK"
    assert opt_row["pricing_model_version"] == "black76_v1.0"
    assert opt_row["iv"] is not None


def test_stale_quote_flag() -> None:
    now = datetime(2026, 12, 23, 10, 0, 10)
    age, stale = collect.evaluate_quote_staleness(
        received_at_ist=now,
        exchange_time_ist=now - timedelta(seconds=1),
        has_exchange_time=True,
        stale_after_ms=5000,
        is_option_or_future=True,
        bid=50.0,
        ask=50.2,
    )
    assert age == 1000 and stale is False

    _, stale_old = collect.evaluate_quote_staleness(
        received_at_ist=now,
        exchange_time_ist=now - timedelta(seconds=8),
        has_exchange_time=True,
        stale_after_ms=5000,
        is_option_or_future=True,
        bid=50.0,
        ask=50.2,
    )
    assert stale_old is True

    _, stale_crossed = collect.evaluate_quote_staleness(
        received_at_ist=now,
        exchange_time_ist=now,
        has_exchange_time=True,
        stale_after_ms=5000,
        is_option_or_future=True,
        bid=51.0,
        ask=50.0,
    )
    assert stale_crossed is True


def test_reconnect_resubscribe_and_gap_log(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    class FakeWs:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        async def __aenter__(self) -> FakeWs:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def subscribe_index(self, tokens: list[Any]) -> None:
            return None

        async def subscribe_depth(self, tokens: list[Any]) -> None:
            calls.append([t.instrument_token for t in tokens])

        def __aiter__(self) -> FakeWs:
            self._done = False
            return self

        async def __anext__(self) -> Any:
            if self.idx == 0:
                raise ConnectionError("simulated_drop")
            collect._STOP_REQUESTED = True
            raise StopAsyncIteration

    class FakeClient:
        def __init__(self) -> None:
            self.count = 0

        def create_websocket(self, **_kw: Any) -> FakeWs:
            ws = FakeWs(self.count)
            self.count += 1
            return ws

    c1 = collect.Contract("nse_fo", "t1", "NIFTY_T1", "CE", date(2026, 12, 29), 25000.0, 65, 0.05)
    c2 = collect.Contract("nse_fo", "t2", "NIFTY_T2", "PE", date(2026, 12, 29), 25000.0, 65, 0.05)
    mh = collect.resolve_market_hours(
        collect.load_market_hours(EC2_DIR / "market_hours.yaml"), date(2026, 12, 23)
    )
    collect._STOP_REQUESTED = False

    async def fake_sleep(_s: float) -> None:
        return None

    asyncio.run(
        collect._stream_with_supervisor(
            FakeClient(),
            all_contracts=[c1, c2],
            contracts_map={"t1": c1, "t2": c2},
            today_ist=date(2026, 12, 23),
            schedule=mh,
            initial_spot=25000.0,
            day_dir=tmp_path,
            parts_dir=tmp_path / "parts",
            stop_at=datetime.now(tz=collect.IST) + timedelta(minutes=5),
            flush_interval=5.0,
            summary_interval=60.0,
            price_recheck_interval=120.0,
            band_shift_pts=100.0,
            num_expiries=2,
            premium_min_inr=10.0,
            premium_max_inr=80.0,
            atm_band_points=100.0,
            max_subscriptions=100,
            risk_free_rate=0.065,
            pricing_model_version="black76_v1.0",
            schema_version="v2",
            stale_after_ms=5000,
            silence_gap_seconds=10.0,
            alert_no_ticks_seconds=30.0,
            reconnect_delay=0.01,
            reconnect_max_delay=0.05,
            reconnect_max_attempts=5,
            webhook_url=None,
            log=logging.getLogger("test_reconnect"),
            sleep_fn=fake_sleep,
        )
    )
    collect._STOP_REQUESTED = False
    # Resubscribed ALL sticky contracts on both connect and reconnect
    assert len(calls) == 2
    assert set(calls[0]) == {"t1", "t2"}
    assert set(calls[1]) == {"t1", "t2"}
    gaps = (tmp_path / "gaps.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(gaps) == 1
    assert "ws_disconnect:ConnectionError" in json.loads(gaps[0])["reason"]


def test_quality_report_pass_and_fail(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 10, 0, 0)
    row: dict[str, Any] = {k: None for k in collect.TICK_SCHEMA}
    row.update(
        {
            "schema_version": "v2",
            "pricing_model_version": "black76_v1.0",
            "risk_free_rate": 0.065,
            "received_at_ist": now,
            "received_at_ms": now,
            "received_epoch_ms": int(now.timestamp() * 1000),
            "exchange_time_ist": now,
            "has_exchange_time": True,
            "quote_age_ms": 100,
            "is_stale": False,
            "trade_date": date(2026, 12, 23),
            "instrument_kind": "OPTION",
            "exchange_segment": "nse_fo",
            "instrument_token": "t1",
            "trading_symbol": "NIFTY26DEC25000CE",
            "expiry_date": date(2026, 12, 29),
            "strike_price": 25000.0,
            "option_type": "CE",
            "lot_size": 65,
            "ltp": 100.0,
            "bid": 99.9,
            "ask": 100.1,
            "spread_pts": 0.2,
            "full_spread_bps": 20.0,
            "moneyness_pts": 0.0,
            "iv": 0.12,
            "greeks_status": "OK",
            "sequence_no": 1,
        }
    )
    collect.flush_chunk([row], tmp_path / "parts")
    collect.compact_day(tmp_path)

    ok_rep = quality_report.generate_quality_report(
        tmp_path, expected_symbols=["NIFTY26DEC25000CE"]
    )
    assert ok_rep["status"] == "PASS"

    fail_rep = quality_report.generate_quality_report(
        tmp_path, expected_symbols=["NIFTY26DEC25000CE", "NIFTY26DEC25050PE"]
    )
    assert fail_rep["status"] == "FAIL"
    assert any("missing_expected_symbols" in r for r in fail_rep["reasons"])


def test_quality_report_flags_spot_spikes_and_ignores_post_1530(tmp_path: Path) -> None:
    def _mk_row(ts: datetime, kind: str, ltp: float) -> dict[str, Any]:
        row: dict[str, Any] = {k: None for k in collect.TICK_SCHEMA}
        row.update(
            {
                "schema_version": "v2",
                "pricing_model_version": "black76_v1.0",
                "risk_free_rate": 0.065,
                "received_at_ist": ts,
                "received_at_ms": ts,
                "received_epoch_ms": int(ts.timestamp() * 1000),
                "exchange_time_ist": ts,
                "has_exchange_time": True,
                "quote_age_ms": 5,
                "is_stale": False,
                "trade_date": ts.date(),
                "instrument_kind": kind,
                "exchange_segment": "nse_cm" if kind == "SPOT" else "nse_fo",
                "trading_symbol": "Nifty 50-IN" if kind == "SPOT" else "NIFTY26DEC25000CE",
                "ltp": ltp,
                "spot_at_tick": 25000.0,
                "forward_price": 25040.0,
                "india_vix_at_tick": 13.0,
                "greeks_status": "not_option",
            }
        )
        if kind == "OPTION":
            row.update(
                {
                    "expiry_date": date(2026, 12, 29),
                    "strike_price": 25000.0,
                    "option_type": "CE",
                    "lot_size": 65,
                    "bid": 119.9,
                    "ask": 120.1,
                    "bid_p1": 119.9,
                    "bid_q1": 100,
                    "ask_p1": 120.1,
                    "ask_q1": 100,
                    "spread_pts": 0.2,
                    "full_spread_bps": 16.67,
                    "volume": 1000,
                    "open_interest": 10000,
                    "iv": 0.12,
                    "delta": 0.5,
                    "gamma": 0.001,
                    "vega": 10.0,
                    "theta_per_day": -11.0,
                    "greeks_status": "OK",
                }
            )
        return row

    base_rows: list[dict[str, Any]] = []
    cur = datetime(2026, 12, 31, 9, 15, 0)
    market_end = datetime(2026, 12, 31, 15, 45, 0)
    spot_cutoff = datetime(2026, 12, 31, 15, 30, 0)
    while cur < market_end:
        if cur < spot_cutoff:
            base_rows.append(_mk_row(cur, "SPOT", 25000.0))
        base_rows.append(_mk_row(cur, "OPTION", 120.0))
        cur += timedelta(seconds=30)

    # 4 genuine NSE CM post-close settlement ticks at 15:31 jumping +450 pts -> ignored cleanly
    post_close = [
        _mk_row(datetime(2026, 12, 31, 15, 31, i), "SPOT", 25450.0 + i) for i in range(4)
    ]

    day_post = tmp_path / "post_1530_only"
    day_post.mkdir()
    pl.DataFrame([*base_rows, *post_close], schema=collect.TICK_SCHEMA).write_parquet(
        day_post / "ticks_v2.parquet"
    )
    rep_post = quality_report.generate_quality_report(day_post)
    assert rep_post["status"] == "PASS", rep_post["reasons"]
    assert rep_post["spot_spike_count"] == 0
    assert rep_post["post_1530_spot_rows"] == 4

    # Add 2 unconfirmed <15:30 flash ticks at 10:00:01-02 -> FAIL with PRICE_SPIKE
    flash_spikes = [
        _mk_row(datetime(2026, 12, 31, 10, 0, 1), "SPOT", 25320.0),
        _mk_row(datetime(2026, 12, 31, 10, 0, 2), "SPOT", 25325.0),
    ]
    day_spike = tmp_path / "pre_1530_spike"
    day_spike.mkdir()
    spiky_rows = sorted(
        [*base_rows, *post_close, *flash_spikes],
        key=lambda r: r["received_at_ist"],
    )
    pl.DataFrame(spiky_rows, schema=collect.TICK_SCHEMA).write_parquet(
        day_spike / "ticks_v2.parquet"
    )
    rep_spike = quality_report.generate_quality_report(day_spike)
    assert rep_spike["status"] == "FAIL"
    assert rep_spike["spot_spike_count"] == 2
    assert rep_spike["post_1530_spot_rows"] == 4
    assert any(r == "PRICE_SPIKE:spot_unconfirmed_jumps=2" for r in rep_spike["reasons"])

    # Dense 20-tick pre-jump buffer + confirmed +1.6% jump must reset window (0 false spikes).
    pre_t0 = datetime(2026, 12, 31, 9, 59, 50)
    post_t0 = datetime(2026, 12, 31, 10, 0, 1)
    dense_jump_ticks = [
        _mk_row(pre_t0 + timedelta(milliseconds=500 * i), "SPOT", 25000.0)
        for i in range(20)
    ] + [
        _mk_row(post_t0 + timedelta(milliseconds=500 * i), "SPOT", 25400.0)
        for i in range(8)
    ]
    day_dense = tmp_path / "dense_confirmed_jump"
    day_dense.mkdir()
    dense_rows = sorted(
        [*base_rows, *dense_jump_ticks],
        key=lambda r: r["received_at_ist"],
    )
    pl.DataFrame(dense_rows, schema=collect.TICK_SCHEMA).write_parquet(
        day_dense / "ticks_v2.parquet"
    )
    rep_dense = quality_report.generate_quality_report(day_dense)
    assert rep_dense["status"] == "PASS", rep_dense["reasons"]
    assert rep_dense["spot_spike_count"] == 0




def test_compact_day_merges_restarts_and_deletes_verified_parts(tmp_path: Path) -> None:
    now = datetime(2026, 12, 23, 10, 0, 0)
    r1: dict[str, Any] = {k: None for k in collect.TICK_SCHEMA}
    r1.update(
        {
            "schema_version": "v2",
            "pricing_model_version": "black76_v1.0",
            "risk_free_rate": 0.065,
            "received_at_ist": now,
            "received_at_ms": now,
            "received_epoch_ms": int(now.timestamp() * 1000),
            "exchange_time_ist": now,
            "has_exchange_time": True,
            "quote_age_ms": 100,
            "is_stale": False,
            "trade_date": date(2026, 12, 23),
            "instrument_kind": "OPTION",
            "exchange_segment": "nse_fo",
            "instrument_token": "t1",
            "trading_symbol": "NIFTY26DEC25000CE",
            "expiry_date": date(2026, 12, 29),
            "strike_price": 25000.0,
            "option_type": "CE",
            "lot_size": 65,
            "ltp": 100.0,
            "bid": 99.9,
            "ask": 100.1,
            "spread_pts": 0.2,
            "full_spread_bps": 20.0,
            "moneyness_pts": 0.0,
            "iv": 0.12,
            "greeks_status": "OK",
            "sequence_no": 1,
        }
    )
    parts_dir = tmp_path / "parts"
    collect.flush_chunk([r1], parts_dir)
    collect.compact_day(tmp_path, delete_parts_after_verify=True)
    assert not parts_dir.exists()
    assert pl.read_parquet(tmp_path / "ticks_v2.parquet").height == 1

    # Simulated mid-day restart: new part flushed after previous compaction must merge, not drop.
    r2 = dict(r1, sequence_no=2, received_epoch_ms=int(now.timestamp() * 1000) + 1000)
    collect.flush_chunk([r2], parts_dir)
    collect.compact_day(tmp_path, delete_parts_after_verify=True)
    assert not parts_dir.exists()
    merged = pl.read_parquet(tmp_path / "ticks_v2.parquet")
    assert merged.height == 2
    assert sorted(merged["sequence_no"].to_list()) == [1, 2]


def test_quality_report_clips_dec24_gaps_and_filters_market_hours(tmp_path: Path) -> None:
    day_dir = tmp_path / "date=2026-12-24"
    day_dir.mkdir(parents=True, exist_ok=True)

    def _mk_row(
        ts: datetime, *, bid: float, ask: float, is_stale: bool, seq: int
    ) -> dict[str, Any]:
        r: dict[str, Any] = {k: None for k in collect.TICK_SCHEMA}
        r.update(
            {
                "schema_version": "v2",
                "pricing_model_version": "black76_v1.0",
                "risk_free_rate": 0.065,
                "received_at_ist": ts,
                "received_at_ms": ts,
                "received_epoch_ms": int(ts.timestamp() * 1000),
                "exchange_time_ist": ts,
                "has_exchange_time": True,
                "quote_age_ms": 100,
                "is_stale": is_stale,
                "trade_date": date(2026, 12, 24),
                "instrument_kind": "OPTION",
                "exchange_segment": "nse_fo",
                "instrument_token": "t1",
                "trading_symbol": "NIFTY26DEC25500CE",
                "expiry_date": date(2026, 12, 29),
                "strike_price": 25500.0,
                "option_type": "CE",
                "lot_size": 65,
                "ltp": 100.0,
                "bid": bid,
                "ask": ask,
                "spread_pts": round(ask - bid, 4) if ask >= bid > 0 else 0.0,
                "full_spread_bps": 20.0 if ask >= bid > 0 else None,
                "moneyness_pts": 0.0,
                "iv": 0.11,
                "greeks_status": "OK",
                "sequence_no": seq,
            }
        )
        return r

    rows = [
        # Pre-open bad/stale row (must be ignored by market-hours metrics!)
        _mk_row(datetime(2026, 12, 24, 9, 12, 0), bid=0.0, ask=0.0, is_stale=True, seq=1),
        # Valid in-market row
        _mk_row(datetime(2026, 12, 24, 10, 0, 0), bid=99.9, ask=100.1, is_stale=False, seq=2),
        # Post-close bad/stale row (must be ignored!)
        _mk_row(datetime(2026, 12, 24, 15, 47, 0), bid=0.0, ask=0.0, is_stale=True, seq=3),
    ]
    collect.flush_chunk(rows, day_dir / "parts")
    collect.compact_day(day_dir)

    # Exact two gaps from 2026-12-24 capture
    gaps_path = day_dir / "gaps.jsonl"
    gaps_text = "\n".join(
        [
            json.dumps(
                {
                    "gap_start_ist": "2026-12-24T09:10:14.042382",
                    "gap_end_ist": "2026-12-24T09:15:00.058621",
                    "duration_ms": 286016,
                    "reason": "tick_silence",
                }
            ),
            json.dumps(
                {
                    "gap_start_ist": "2026-12-24T15:45:00.953209",
                    "gap_end_ist": "2026-12-24T15:49:05.431165",
                    "duration_ms": 244478,
                    "reason": "tick_silence",
                }
            ),
        ]
    )
    gaps_path.write_text(gaps_text + "\n", encoding="utf-8")
    raw_gaps_before = gaps_path.read_bytes()

    rep = quality_report.generate_quality_report(day_dir, expected_symbols=["NIFTY26DEC25500CE"])
    assert rep["status"] == "PASS"
    assert rep["raw_total_rows"] == 3
    assert rep["total_rows"] == 1
    assert rep["zero_bid_quotes"] == 0
    assert rep["zero_ask_quotes"] == 0
    assert rep["stale_count"] == 0
    assert rep["raw_gap_count"] == 2
    assert rep["gap_count"] == 1
    assert rep["total_gap_seconds"] == 0.059
    assert rep["clipped_gaps"][0]["gap_start_ist"] == "2026-12-24T09:15:00"
    assert rep["clipped_gaps"][0]["gap_end_ist"] == "2026-12-24T09:15:00.058621"
    # Raw gaps file untouched
    assert gaps_path.read_bytes() == raw_gaps_before
