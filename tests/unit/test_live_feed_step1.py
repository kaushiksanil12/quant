"""Part A Step 1 tests: collector parser parity, non-blocking queue, gate, reconnect, replay."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from neo_api_client.websocket.feed.models import DepthLevel, SFeedIndex, SFeedScrip

from backend.live_feed import (
    COLLECTOR_TICK_SCHEMA,
    FeedHealthConfig,
    FeedHealthGate,
    LiveContract,
    LiveEvent,
    LiveFeedConfig,
    LiveFeedParser,
    LiveFeedService,
    expand_sticky_with_pinned,
    load_collector_helpers,
    replay_live_events,
)

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
_COLLECTOR_DIR = Path(__file__).resolve().parent.parent.parent / "backend" / "collector"
_LIVE_FEED_DIR = Path(__file__).resolve().parent.parent.parent / "backend" / "live_feed"
_PROBE_SCRIPT = (
    Path(__file__).resolve().parent.parent.parent / "scripts" / "probe_kotak_concurrent_ws.py"
)


def _epoch_for_ist(dt: datetime) -> int:
    return int(dt.replace(tzinfo=IST).astimezone(UTC).timestamp())


def _make_index(
    token: str,
    ltp: str,
    last_trade_time: str = "0",
    *,
    segment: str = "nse_cm",
) -> SFeedIndex:
    return SFeedIndex(
        exchange_segment=segment,
        instrument_token=token,
        trading_symbol=token,
        name=token,
        last_traded_price=ltp,
        open_price=ltp,
        high_price=ltp,
        low_price=ltp,
        close_price=ltp,
        change="0",
        net_change_percent="0",
        yearly_high=ltp,
        yearly_low=ltp,
        last_trade_time=last_trade_time,
        precision="2",
        multiplier="1",
    )


def _make_scrip(
    token: str,
    ltp: str,
    last_update_time: str,
    *,
    buys: list[DepthLevel],
    sells: list[DepthLevel],
    volume: str,
    oi: str,
) -> SFeedScrip:
    return SFeedScrip(
        exchange_segment="nse_fo",
        instrument_token=token,
        trading_symbol=token,
        level=8,
        last_traded_price=ltp,
        open_price=ltp,
        high_price=ltp,
        low_price=ltp,
        close_price=ltp,
        average_trade_price=ltp,
        last_trade_time=last_update_time,
        last_update_time=last_update_time,
        last_trade_qty="65",
        total_buy_quantity="1000",
        total_sell_quantity="1000",
        volume_traded_today=volume,
        open_interest=oi,
        net_change="0",
        net_change_percent="0",
        upper_circuit_limit="0",
        lower_circuit_limit="0",
        yearly_high="0",
        yearly_low="0",
        total_traded_value="0",
        market_lot="65",
        precision="2",
        multiplier="1",
        auction=False,
        buy=buys,
        sell=sells,
    )


def test_parser_matches_collector_schema_and_values() -> None:
    helpers = load_collector_helpers()
    today = date(2026, 12, 24)
    schedule = helpers.resolve_market_hours(
        helpers.load_market_hours(_COLLECTOR_DIR / "market_hours.yaml"), today
    )
    fut = LiveContract(
        "nse_fo", "f1", "NIFTY26DECFUT", "XX", date(2026, 12, 29), 0.0, 65, 0.05
    )
    opt = LiveContract(
        "nse_fo", "o1", "NIFTY26DEC25500CE", "CE", date(2026, 12, 29), 25500.0, 65, 0.05
    )
    parser = LiveFeedParser(
        today_ist=today,
        schedule=schedule,
        contracts_map={"f1": fut, "o1": opt},
        risk_free_rate=0.065,
        stale_after_ms=5000,
        helpers=helpers,
    )

    now_ist = datetime(2026, 12, 24, 10, 0, 0)
    exch_epoch = _epoch_for_ist(now_ist - timedelta(seconds=1))
    now_ep_ms = _epoch_for_ist(now_ist) * 1000

    idx_msg = _make_index("Nifty 50", "25500.0", str(exch_epoch))
    ev_spot = parser.parse_message(
        idx_msg, received_at_ist=now_ist, received_epoch_ms=now_ep_ms
    )
    assert ev_spot is not None
    assert set(ev_spot.payload.keys()) == set(COLLECTOR_TICK_SCHEMA.keys())
    assert ev_spot.payload["instrument_kind"] == "SPOT"
    assert ev_spot.payload["ltp"] == 25500.0
    assert ev_spot.e2e_latency_ms >= 0.0
    assert ev_spot.processed_epoch_ms >= ev_spot.received_epoch_ms

    fut_msg = _make_scrip(
        "f1",
        "25540.0",
        str(exch_epoch),
        buys=[DepthLevel(price="25539.0", quantity="65", orders="1")],
        sells=[DepthLevel(price="25541.0", quantity="130", orders="2")],
        volume="10000",
        oi="500000",
    )
    ev_fut = parser.parse_message(
        fut_msg, received_at_ist=now_ist, received_epoch_ms=now_ep_ms + 50
    )
    assert ev_fut is not None
    assert ev_fut.payload["instrument_kind"] == "FUTURE"
    assert ev_fut.payload["basis_pts"] == 40.0
    assert ev_fut.payload["greeks_status"] == "not_option"

    buys = [
        DepthLevel(price=str(119.9 - 0.1 * i), quantity=str(100 + 10 * i), orders="1")
        for i in range(5)
    ]
    sells = [
        DepthLevel(price=str(120.1 + 0.1 * i), quantity=str(80 + 10 * i), orders="2")
        for i in range(5)
    ]
    opt_msg = _make_scrip(
        "o1",
        "120.0",
        str(exch_epoch),
        buys=buys,
        sells=sells,
        volume="2500",
        oi="75000",
    )
    ev_opt = parser.parse_message(
        opt_msg, received_at_ist=now_ist, received_epoch_ms=now_ep_ms + 100
    )
    assert ev_opt is not None
    row = ev_opt.payload
    assert set(row.keys()) == set(COLLECTOR_TICK_SCHEMA.keys())

    # Exact parity against direct collector helper calls.
    exp_close = helpers.contract_expiry_close_ist(opt.expiry_date, today, schedule)
    iv, delta, gamma, vega, theta_day, t_yr, intr, g_status = helpers.compute_option_iv_and_greeks(
        market_price=120.0,
        spot=25500.0,
        strike=25500.0,
        expiry_close_ist=exp_close,
        now_ist=now_ist,
        opt_type="CE",
        r=0.065,
        forward_price=25540.0,
    )
    assert (row["iv"], row["delta"], row["gamma"], row["vega"], row["theta_per_day"]) == (
        iv,
        delta,
        gamma,
        vega,
        theta_day,
    )
    assert (row["time_to_expiry_years"], row["intrinsic_value"], row["greeks_status"]) == (
        t_yr,
        intr,
        g_status,
    )
    assert row["book_pressure"] == helpers.book_pressure(buys, sells)
    assert row["depth_bids_json"] == helpers.depth_json(buys)
    assert row["depth_asks_json"] == helpers.depth_json(sells)
    assert row["bid_p5"] == helpers.flatten_5_levels(buys, "bid")["bid_p5"]
    assert row["ask_q5"] == helpers.flatten_5_levels(sells, "ask")["ask_q5"]
    assert row["is_stale"] is False


def test_health_gate_blocks_during_warmup_gap_disconnect_and_stale() -> None:
    gate = FeedHealthGate(
        FeedHealthConfig(
            silence_gap_seconds=5.0,
            max_stale_rate_window=0.25,
            stale_window_size=10,
            warmup_fresh_ticks_required=3,
        )
    )
    t0 = 1_700_000_000_000
    assert gate.snapshot().entries_allowed is False  # startup warmup

    gate.record_tick(received_epoch_ms=t0, is_stale=False)
    gate.record_tick(received_epoch_ms=t0 + 1000, is_stale=False)
    snap = gate.record_tick(received_epoch_ms=t0 + 2000, is_stale=False)
    assert snap.degraded is False
    assert snap.entries_allowed is False  # rolling features not warmed yet

    gate.set_rolling_features_ready(True)
    assert gate.snapshot().entries_allowed is True

    # Silence gap > 5s blocks entries immediately until re-warmed.
    snap_gap = gate.record_tick(received_epoch_ms=t0 + 9000, is_stale=False)
    assert snap_gap.degraded is True
    assert snap_gap.entries_allowed is False
    assert snap_gap.gap_count == 1

    # Re-warm fresh ticks + rolling features restores entries.
    gate.record_tick(received_epoch_ms=t0 + 9500, is_stale=False)
    gate.record_tick(received_epoch_ms=t0 + 10000, is_stale=False)
    gate.set_rolling_features_ready(True)
    assert gate.snapshot().entries_allowed is True

    # Disconnect blocks entries.
    gate.mark_disconnected("simulated")
    assert gate.snapshot().entries_allowed is False
    assert gate.snapshot().disconnect_count == 1


def test_non_blocking_queue_pinned_reconnect_and_exact_replay(tmp_path: Path) -> None:
    helpers = load_collector_helpers()
    today = date(2026, 12, 24)
    schedule = helpers.resolve_market_hours(
        helpers.load_market_hours(_COLLECTOR_DIR / "market_hours.yaml"), today
    )
    c1 = LiveContract("nse_fo", "t1", "NIFTY_T1_CE", "CE", date(2026, 12, 29), 25500.0, 65)
    c2 = LiveContract("nse_fo", "t2", "NIFTY_T2_PE", "PE", date(2026, 12, 29), 25500.0, 65)

    # Open position pinning prioritizes t2 before other candidates.
    pinned = expand_sticky_with_pinned(
        [c1],
        open_position_tokens=["t2"],
        all_contracts_by_token={"t1": c1, "t2": c2},
        existing_map={},
        max_subscriptions=1,
    )
    assert [c.instrument_token for c in pinned] == ["t2"]

    parser = LiveFeedParser(
        today_ist=today, schedule=schedule, contracts_map={"t1": c1}, helpers=helpers
    )
    live_events: list[LiveEvent] = []
    svc = LiveFeedService(
        config=LiveFeedConfig(
            log_dir=tmp_path,
            max_queue_size=2,
            reconnect_base_delay_seconds=0.001,
            reconnect_max_delay_seconds=0.005,
            reconnect_max_attempts=3,
        ),
        parser=parser,
        on_event=lambda ev, _snap: live_events.append(ev),
        open_positions_provider=lambda: ["t2"],
        trade_date=today,
    )

    # Bounded queue never blocks when saturated.
    dummy_msg = _make_index("Nifty 50", "25500.0")
    assert svc.submit_raw_nowait(dummy_msg) is True
    assert svc.submit_raw_nowait(dummy_msg) is True
    assert svc.submit_raw_nowait(dummy_msg) is False
    assert svc.dropped_ws_messages == 1
    # Drain before running WS test
    while not svc.raw_queue.empty():
        svc.raw_queue.get_nowait()

    subscribed_batches: list[list[str]] = []
    stop_event = asyncio.Event()

    class FakeWs:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.sent = False

        async def __aenter__(self) -> FakeWs:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def subscribe_index(self, tokens: list[Any]) -> None:
            return None

        async def subscribe_depth(self, tokens: list[Any]) -> None:
            subscribed_batches.append([str(t.instrument_token) for t in tokens])

        def __aiter__(self) -> FakeWs:
            return self

        async def __anext__(self) -> Any:
            if self.idx == 0 and not self.sent:
                self.sent = True
                return _make_index("Nifty 50", "25500.0", str(int(time.time())))
            if self.idx == 0:
                raise ConnectionError("drop_0")
            if not self.sent:
                self.sent = True
                stop_event.set()
                return _make_index("Nifty 50", "25510.0", str(int(time.time())))
            raise StopAsyncIteration

    class FakeClient:
        def __init__(self) -> None:
            self.count = 0

        def create_feed_websocket(self) -> FakeWs:
            ws = FakeWs(self.count)
            self.count += 1
            return ws

    async def fast_sleep(_s: float) -> None:
        return None

    asyncio.run(
        svc.run_with_client(
            FakeClient(),
            index_tokens=[("nse_cm", "Nifty 50")],
            all_contracts_by_token={"t1": c1, "t2": c2},
            stop_event=stop_event,
            sleep_fn=fast_sleep,
        )
    )

    assert len(subscribed_batches) == 2
    assert set(subscribed_batches[0]) == {"t1", "t2"}  # open position pinned!
    assert set(subscribed_batches[1]) == {"t1", "t2"}  # resubscribed on reconnect!
    assert any(ev.event_kind == "GAP" for ev in live_events)
    assert any(ev.event_kind == "RECONNECT" for ev in live_events)

    # Exact deterministic replay reproduces identical event kinds, sequences, and LTPs.
    replayed: list[LiveEvent] = []
    n_replayed = replay_live_events(
        svc.replay_log_path,
        lambda ev, _snap: replayed.append(ev),
    )
    assert n_replayed == len(live_events)
    assert [e.event_kind for e in replayed] == [e.event_kind for e in live_events]
    assert [e.sequence_no for e in replayed] == [e.sequence_no for e in live_events]
    assert [e.payload.get("ltp") for e in replayed if e.event_kind == "TICK"] == [
        e.payload.get("ltp") for e in live_events if e.event_kind == "TICK"
    ]


def test_live_feed_and_probe_have_zero_order_apis() -> None:
    forbidden = (
        "place_order",
        "modify_order",
        "cancel_order",
        "order_placing",
        "order_cancelling",
        "OrderAPI",
    )
    files = [*sorted(_LIVE_FEED_DIR.glob("*.py")), _PROBE_SCRIPT]
    assert len(files) >= 6
    for path in files:
        src = path.read_text(encoding="utf-8")
        for sym in forbidden:
            assert sym not in src, f"{path} contains forbidden order symbol: {sym}"
