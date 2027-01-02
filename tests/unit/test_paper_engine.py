"""Unit tests for single-position restart-safe PaperOrderEngine (Part A, Step 2)."""

from __future__ import annotations

import ast
from datetime import date, datetime
from pathlib import Path

from backend.paper.paper_engine import (
    PAPER_STRATEGY_PRESETS,
    EntryCandidate,
    OptionQuoteTick,
    PaperEngineConfig,
    PaperOrderEngine,
    build_preset_engine_config,
    resolve_strategy_preset,
    score_strategy_preset,
    select_best_candidate_per_scan,
    simulate_sequential_paper_trades,
)

TD = date(2026, 12, 24)
EXP = date(2026, 12, 29)


def _cand(
    hh: int,
    mm: int,
    sym: str = "NIFTY26DEC25500CE",
    opt_type: str = "CE",
    *,
    bid: float = 100.0,
    ask: float = 100.3,
    ev: float = 120.0,
    is_stale: bool = False,
) -> EntryCandidate:
    return EntryCandidate(
        timestamp_ist=datetime(2026, 12, 24, hh, mm, 0),
        trade_date=TD,
        trading_symbol=sym,
        option_type="CE" if opt_type == "CE" else "PE",
        expiry_date=EXP,
        strike_price=25500.0,
        lot_size=65,
        bid=bid,
        ask=ask,
        expected_ev_base_inr=ev,
        is_stale=is_stale,
    )


def _tick(
    hh: int,
    mm: int,
    ss: int = 0,
    sym: str = "NIFTY26DEC25500CE",
    *,
    bid: float = 100.0,
    ask: float = 100.3,
    is_stale: bool = False,
) -> OptionQuoteTick:
    return OptionQuoteTick(
        timestamp_ist=datetime(2026, 12, 24, hh, mm, ss),
        trading_symbol=sym,
        bid=bid,
        ask=ask,
        is_stale=is_stale,
    )


def test_confirmation_bars_and_single_position_lock(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(
        state_dir=tmp_path,
        confirmation_bars=2,
        max_spread_bps=50.0,
        post_exit_cooldown_sec=120,
    )
    eng = PaperOrderEngine(cfg)

    # First positive bar awaits confirmation (no entry on single spike).
    r1 = eng.evaluate_entry(_cand(9, 45), datetime(2026, 12, 24, 9, 45))
    assert r1["action"] == "SKIP"
    assert r1["reason"] == "awaiting_confirmation:1/2"
    assert not eng.has_open_position

    # Symbol switch resets streak to 1.
    r_sw = eng.evaluate_entry(
        _cand(9, 46, sym="NIFTY26DEC25500PE", opt_type="PE"),
        datetime(2026, 12, 24, 9, 46),
    )
    assert r_sw["reason"] == "awaiting_confirmation:1/2"

    # Second consecutive bar on same symbol opens the position.
    r2 = eng.evaluate_entry(
        _cand(9, 47, sym="NIFTY26DEC25500PE", opt_type="PE", bid=100.0, ask=100.4),
        datetime(2026, 12, 24, 9, 47),
    )
    assert r2["action"] == "ENTER"
    assert eng.has_open_position

    # Single-position lock blocks any second entry while open.
    r3 = eng.evaluate_entry(_cand(9, 48, sym="NIFTY26DEC25500CE"), datetime(2026, 12, 24, 9, 48))
    assert r3["action"] == "HOLD"
    assert r3["reason"] == "position_already_open"

    # Target hit (+30% on bid vs entry ask 100.4 -> 130.52).
    closed = eng.on_quote_tick(_tick(9, 55, sym="NIFTY26DEC25500PE", bid=131.0, ask=131.5))
    assert closed is not None
    assert closed["exit_reason"] == "TARGET"
    assert closed["net_pnl_base_inr"] > closed["net_pnl_stress_inr"]
    assert abs((closed["costs_stress_inr"] - closed["costs_base_inr"]) - 47.20) < 0.05
    assert not eng.has_open_position

    # Post-exit cooldown blocks immediate re-entry.
    rc = eng.evaluate_entry(_cand(9, 56), datetime(2026, 12, 24, 9, 56))
    assert rc["action"] == "SKIP"
    assert rc["reason"] == "cooldown_active"


def test_spread_gate_and_stop_cooldown(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(
        state_dir=tmp_path,
        confirmation_bars=1,
        max_spread_bps=40.0,
        post_stop_cooldown_sec=300,
    )
    eng = PaperOrderEngine(cfg)

    # Wide spread (~198 bps) rejected.
    r_wide = eng.evaluate_entry(_cand(10, 0, bid=100.0, ask=102.0), datetime(2026, 12, 24, 10, 0))
    assert r_wide["action"] == "SKIP"
    assert r_wide["reason"].startswith("spread_too_wide:")

    # Clean quote enters.
    assert (
        eng.evaluate_entry(_cand(10, 1, bid=100.0, ask=100.2), datetime(2026, 12, 24, 10, 1))[
            "action"
        ]
        == "ENTER"
    )
    # -12% stop hit (100.2 * 0.88 = 88.176).
    closed = eng.on_quote_tick(_tick(10, 5, bid=88.0, ask=88.3))
    assert closed is not None and closed["exit_reason"] == "STOP"

    # 5-minute post-stop cooldown blocks at 10:09, allows at 10:10.
    assert (
        eng.evaluate_entry(_cand(10, 9), datetime(2026, 12, 24, 10, 9))["reason"]
        == "cooldown_active"
    )
    assert (
        eng.evaluate_entry(_cand(10, 10), datetime(2026, 12, 24, 10, 10))["action"] == "ENTER"
    )


def test_degraded_feed_marks_and_exits_on_first_valid_bid_after_recovery(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(state_dir=tmp_path, confirmation_bars=1)
    eng = PaperOrderEngine(cfg)
    assert eng.evaluate_entry(_cand(11, 0, bid=100.0, ask=100.2), datetime(2026, 12, 24, 11, 0))[
        "action"
    ] == "ENTER"

    # Feed lost while holding -> mark degraded, reject new entries.
    eng.mark_feed_lost(datetime(2026, 12, 24, 11, 2, 0), reason="ws_disconnect")
    assert eng.state.open_position is not None
    assert eng.state.open_position["degraded_feed"] is True

    # Recover at 11:04:10 -> stale tick ignored, first valid bid exits with delay logged.
    eng.mark_feed_recovered(datetime(2026, 12, 24, 11, 4, 10))
    assert eng.on_quote_tick(_tick(11, 4, 11, bid=99.0, is_stale=True)) is None

    closed = eng.on_quote_tick(_tick(11, 4, 15, bid=98.5, ask=98.9))
    assert closed is not None
    assert closed["exit_reason"] == "DEGRADED_FEED_RECOVERY"
    assert closed["degraded_feed"] is True
    assert closed["recovery_exit_delay_ms"] == 135_000.0


def test_restart_preserves_open_position_and_daily_limits(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(
        state_dir=tmp_path,
        confirmation_bars=1,
        daily_max_trades=1,
        post_exit_cooldown_sec=0,
    )
    eng1 = PaperOrderEngine(cfg)
    assert eng1.evaluate_entry(_cand(12, 0, bid=100.0, ask=100.2), datetime(2026, 12, 24, 12, 0))[
        "action"
    ] == "ENTER"

    # Simulated restart creates a brand new instance pointing to same state_dir.
    eng2 = PaperOrderEngine(cfg)
    assert eng2.has_open_position
    assert eng2.state.daily_trade_count == 1

    # Timeout exit at 12:30 (30m hold).
    closed = eng2.on_quote_tick(_tick(12, 30, bid=102.0, ask=102.3))
    assert closed is not None and closed["exit_reason"] == "TIMEOUT"

    # Another restart on the SAME day must still enforce daily_max_trades=1.
    eng3 = PaperOrderEngine(cfg)
    assert eng3.state.daily_trade_count == 1
    r_lim = eng3.evaluate_entry(_cand(12, 35), datetime(2026, 12, 24, 12, 35))
    assert r_lim["action"] == "SKIP"
    assert r_lim["reason"] == "daily_max_trades_reached"


def test_session_cutoff_exit_and_sequential_replay(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(
        state_dir=tmp_path,
        confirmation_bars=2,
        session_exit_cutoff_ist="15:10",
        last_entry_cutoff_ist="15:05",
    )
    cands = [_cand(15, 0, bid=100.0, ask=100.2), _cand(15, 1, bid=100.0, ask=100.2)]
    ticks = [_tick(15, 10, 0, bid=104.0, ask=104.4)]
    trades = simulate_sequential_paper_trades(candidates=cands, ticks=ticks, config=cfg)
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "SESSION_CUTOFF"


def test_paper_engine_has_zero_order_placement_apis() -> None:
    src_path = (
        Path(__file__).resolve().parent.parent.parent / "backend" / "paper" / "paper_engine.py"
    )
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    forbidden = {"place_order", "modify_order", "cancel_order"}
    found = [
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in forbidden
    ]
    assert not found, f"Forbidden broker order calls found: {found}"
    assert not any(tok in text for tok in forbidden)


def test_feed_heartbeat_watchdog_and_timeout_exit(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(
        state_dir=tmp_path,
        confirmation_bars=1,
        feed_silence_timeout_sec=15.0,
        max_degraded_hold_sec=90.0,
    )
    eng = PaperOrderEngine(cfg)
    assert eng.evaluate_entry(_cand(10, 0, bid=100.0, ask=100.3), datetime(2026, 12, 24, 10, 0))[
        "action"
    ] == "ENTER"
    assert eng.on_quote_tick(_tick(10, 0, 5, bid=100.2, ask=100.5)) is None

    # 10s silence: still healthy.
    assert eng.check_feed_heartbeat(datetime(2026, 12, 24, 10, 0, 15)) is None
    assert eng.state.feed_healthy is True

    # 20s silence (>15s): auto-marks feed lost & position degraded, blocks new entries.
    assert eng.check_feed_heartbeat(datetime(2026, 12, 24, 10, 0, 25)) is None
    assert eng.state.feed_healthy is False
    assert eng.state.open_position is not None
    assert eng.state.open_position["degraded_feed"] is True

    # Silence persists >= 90s -> forces safety exit at last valid bid (100.2) and halts.
    closed = eng.check_feed_heartbeat(datetime(2026, 12, 24, 10, 2, 0))
    assert closed is not None
    assert closed["exit_reason"] == "DEGRADED_TIMEOUT_EXIT"
    assert closed["exit_bid"] == 100.2
    assert closed["exit_quote_source"] == "LAST_VALID_BID_ON_SHUTDOWN"
    assert eng.state.safe_shutdown is True
    assert not eng.has_open_position

    # Subsequent entries stay blocked until explicit operator reset.
    r_blk = eng.evaluate_entry(_cand(10, 5), datetime(2026, 12, 24, 10, 5))
    assert r_blk["action"] == "SKIP" and r_blk["reason"] == "safe_shutdown_active"


def test_shutdown_and_startup_crash_recovery(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(state_dir=tmp_path, confirmation_bars=1)
    eng1 = PaperOrderEngine(cfg)
    assert eng1.evaluate_entry(_cand(14, 0, bid=100.0, ask=100.2), datetime(2026, 12, 24, 14, 0))[
        "action"
    ] == "ENTER"
    assert eng1.on_quote_tick(_tick(14, 1, 0, bid=101.5, ask=101.8)) is None

    # Simulate backend restart during same session -> marks position degraded.
    eng2 = PaperOrderEngine(cfg)
    assert eng2.recover_on_startup(datetime(2026, 12, 24, 14, 2, 0)) is None
    assert eng2.state.open_position is not None
    assert eng2.state.open_position["degraded_feed"] is True
    assert eng2.state.feed_healthy is False

    # Explicit backend error / shutdown flattens at last valid bid (101.5) and halts.
    closed = eng2.shutdown_and_flatten(
        datetime(2026, 12, 24, 14, 2, 5),
        reason="backend_fatal_error",
        exit_reason="BACKEND_ERROR_EXIT",
    )
    assert closed is not None
    assert closed["exit_reason"] == "BACKEND_ERROR_EXIT"
    assert closed["exit_bid"] == 101.5
    assert eng2.state.safe_shutdown is True

    # Operator reset re-enables clean operation after fixing issue.
    eng2.reset_safe_shutdown(datetime(2026, 12, 24, 14, 10, 0))
    assert eng2.state.safe_shutdown is False

    # Startup recovery past 15:10 IST flattens immediately.
    eng2.mark_feed_recovered(datetime(2026, 12, 24, 14, 10, 0))
    assert eng2.evaluate_entry(_cand(14, 12, bid=90.0, ask=90.3), datetime(2026, 12, 24, 14, 12))[
        "action"
    ] == "ENTER"
    eng3 = PaperOrderEngine(cfg)
    late_closed = eng3.recover_on_startup(datetime(2026, 12, 24, 15, 20, 0))
    assert late_closed is not None
    assert late_closed["exit_reason"] == "SAFETY_SHUTDOWN"
    assert late_closed["exit_quote_source"] == "WORST_CASE_ZERO_ON_SHUTDOWN"


def test_entry_window_blocks_pre_0945_and_post_1440(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(state_dir=tmp_path, confirmation_bars=1)
    eng = PaperOrderEngine(cfg)

    r_early = eng.evaluate_entry(_cand(9, 30), datetime(2026, 12, 24, 9, 30))
    assert r_early["action"] == "SKIP"
    assert r_early["reason"] == "before_first_entry_time"

    r_late = eng.evaluate_entry(_cand(14, 40), datetime(2026, 12, 24, 14, 40))
    assert r_late["action"] == "SKIP"
    assert r_late["reason"] == "past_last_entry_cutoff"

    r_ok = eng.evaluate_entry(_cand(9, 45), datetime(2026, 12, 24, 9, 45))
    assert r_ok["action"] == "ENTER"


def test_dual_ce_pe_same_bar_picks_best_ev_and_confirms(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(state_dir=tmp_path, confirmation_bars=2)
    cands = [
        _cand(10, 0, sym="NIFTY26DEC25500CE", opt_type="CE", ev=100.0),
        _cand(10, 0, sym="NIFTY26DEC25500PE", opt_type="PE", ev=250.0),
        _cand(10, 1, sym="NIFTY26DEC25500CE", opt_type="CE", ev=90.0),
        _cand(10, 1, sym="NIFTY26DEC25500PE", opt_type="PE", ev=220.0),
    ]
    selected = select_best_candidate_per_scan(cands)
    assert len(selected) == 2
    assert all(c.option_type == "PE" for c in selected)

    eng = PaperOrderEngine(cfg)
    r1 = eng.evaluate_scan(cands[:2], datetime(2026, 12, 24, 10, 0))
    assert r1["reason"] == "awaiting_confirmation:1/2"
    r2 = eng.evaluate_scan(cands[2:], datetime(2026, 12, 24, 10, 1))
    assert r2["action"] == "ENTER"
    assert r2["position"]["option_type"] == "PE"

    # Sequential replay handles raw interleaved CE+PE candidates without deadlocking.
    replay_dir = tmp_path / "replay"
    ticks = [_tick(10, 10, 0, sym="NIFTY26DEC25500PE", bid=135.0, ask=135.5)]
    trades = simulate_sequential_paper_trades(
        candidates=cands,
        ticks=ticks,
        config=PaperEngineConfig(state_dir=replay_dir, confirmation_bars=2),
    )
    assert len(trades) == 1
    assert trades[0]["option_type"] == "PE"
    assert trades[0]["exit_reason"] == "TARGET"


def test_dynamic_trailing_exit_tracks_current_lot_value_and_persists(tmp_path: Path) -> None:
    cfg = PaperEngineConfig(
        state_dir=tmp_path,
        exit_mode="dynamic_trailing",
        confirmation_bars=1,
        stop_pct=0.12,
        trailing_activate_pct=0.25,
        trailing_drawdown_pct=0.06,
        trailing_min_lock_pct=0.16,
        trailing_cap_target_pct=None,
    )
    eng = PaperOrderEngine(cfg)
    assert eng.evaluate_entry(_cand(10, 0, bid=99.8, ask=100.0), datetime(2026, 12, 24, 10, 0))[
        "action"
    ] == "ENTER"

    # Below arm threshold (+15%): initial -12% stop (88.0) stays unchanged, lot value tracked.
    assert eng.on_quote_tick(_tick(10, 2, 0, bid=115.0, ask=115.4)) is None
    pos = eng.state.open_position
    assert pos is not None
    assert pos["peak_bid"] == 115.0
    assert pos["peak_lot_value_inr"] == 115.0 * 65
    assert pos["dynamic_stop_bid"] == 88.0

    # Above +30% (140.0): uncapped runner does NOT cap at +30%; arms trail at 140 * 0.94 = 131.6.
    assert eng.on_quote_tick(_tick(10, 5, 0, bid=140.0, ask=140.5)) is None
    assert eng.state.open_position is not None
    assert eng.state.open_position["peak_bid"] == 140.0
    assert abs(eng.state.open_position["dynamic_stop_bid"] - 131.6) < 1e-6

    # Restart before exit: recovered engine keeps peak_bid=140 and dynamic_stop_bid=131.6!
    eng_restarted = PaperOrderEngine(cfg)
    assert eng_restarted.state.open_position is not None
    assert eng_restarted.state.open_position["peak_bid"] == 140.0
    assert abs(eng_restarted.state.open_position["dynamic_stop_bid"] - 131.6) < 1e-6

    # Pullback above stop holds (133.0 > 131.6); cross <= 131.6 triggers TRAILING_STOP > +30%!
    assert eng_restarted.on_quote_tick(_tick(10, 6, 0, bid=133.0, ask=133.4)) is None
    closed = eng_restarted.on_quote_tick(_tick(10, 7, 0, bid=131.5, ask=132.0))
    assert closed is not None
    assert closed["exit_reason"] == "TRAILING_STOP"
    assert closed["exit_bid"] == 131.5
    assert closed["peak_bid"] == 140.0
    assert closed["peak_lot_value_inr"] == 140.0 * 65
    assert closed["net_pnl_base_inr"] > 0.0


def test_api_flow_exit_ce_pe_turn_flip_ofi_neg_2m_and_presets(tmp_path: Path) -> None:
    """API flow exits enforce -12% floor, restart safety, and held-symbol scan lookup."""
    assert "rule_c" in PAPER_STRATEGY_PRESETS
    assert "rule_c_1" in PAPER_STRATEGY_PRESETS
    assert "rule_b_1" in PAPER_STRATEGY_PRESETS
    cfg_c1 = build_preset_engine_config("rule_c_1", state_dir=tmp_path / "preset_c1")
    assert cfg_c1.stop_pct == 0.12
    assert cfg_c1.api_flow_exit_mode == "ce_pe_or_ofi_flip"

    # 1. ce_pe_or_ofi_flip (rule_c_1): restart-safe arming on PE when bp < 0 & CE turnover > PE.
    eng = PaperOrderEngine(
        PaperEngineConfig(
            state_dir=tmp_path / "s1",
            confirmation_bars=1,
            stop_pct=0.12,
            api_flow_exit_mode="ce_pe_or_ofi_flip",
        )
    )
    pe_enter = EntryCandidate(
        timestamp_ist=datetime(2026, 12, 24, 10, 0),
        trade_date=TD,
        trading_symbol="NIFTY26DEC25500PE",
        option_type="PE",
        expiry_date=EXP,
        strike_price=25500.0,
        lot_size=65,
        bid=99.8,
        ask=100.0,
        expected_ev_base_inr=100.0,
        book_pressure=0.2,
        ofi_purity=0.15,
        ce_minus_pe_turnover_imb=-0.3,
    )
    assert eng.evaluate_entry(pe_enter, pe_enter.timestamp_ist)["action"] == "ENTER"

    # bp < 0 alone does NOT flip if PE turnover still leads (-0.25 -> favourable for PE)
    r_hold = eng.update_open_position_flow(
        scan_time_ist=datetime(2026, 12, 24, 10, 1),
        trading_symbol="NIFTY26DEC25500PE",
        book_pressure=-0.05,
        ofi_purity=0.05,
        ce_minus_pe_turnover_imb=-0.25,
    )
    assert r_hold["armed"] is False

    # bp < 0 AND CE turnover > PE (+0.15) arms API_CE_PE_TURN_FLIP immediately.
    r_arm = eng.update_open_position_flow(
        scan_time_ist=datetime(2026, 12, 24, 10, 2),
        trading_symbol="NIFTY26DEC25500PE",
        book_pressure=-0.08,
        ofi_purity=0.01,
        ce_minus_pe_turnover_imb=0.15,
    )
    assert r_arm == {"armed": True, "reason": "API_CE_PE_TURN_FLIP"}

    # Restart preserves armed pending_api_exit_reason; next valid bid closes cleanly above -12%.
    eng_restarted = PaperOrderEngine(
        PaperEngineConfig(
            state_dir=tmp_path / "s1",
            confirmation_bars=1,
            stop_pct=0.12,
            api_flow_exit_mode="ce_pe_or_ofi_flip",
        )
    )
    closed = eng_restarted.on_quote_tick(
        _tick(10, 2, 1, sym="NIFTY26DEC25500PE", bid=97.0, ask=97.3)
    )
    assert closed is not None
    assert closed["exit_reason"] == "API_CE_PE_TURN_FLIP"
    assert closed["exit_bid"] == 97.0

    # 2. Sequential replay tests ofi_neg_2m (streak resets on positive scan) & -12% hard stop.
    cands = [
        EntryCandidate(
            timestamp_ist=datetime(2026, 12, 24, 10, 5),
            trade_date=TD,
            trading_symbol="NIFTY26DEC25500CE",
            option_type="CE",
            expiry_date=EXP,
            strike_price=25500.0,
            lot_size=65,
            bid=99.8,
            ask=100.0,
            expected_ev_base_inr=120.0,
            book_pressure=0.2,
            ofi_purity=0.15,
            ce_minus_pe_turnover_imb=0.3,
        ),
        # Held CE scan has ev=-1.0 AND peer PE has higher ev=-0.5 -> still delivers CE flow!
        EntryCandidate(
            timestamp_ist=datetime(2026, 12, 24, 10, 6),
            trade_date=TD,
            trading_symbol="NIFTY26DEC25500PE",
            option_type="PE",
            expiry_date=EXP,
            strike_price=25500.0,
            lot_size=65,
            bid=99.8,
            ask=100.0,
            expected_ev_base_inr=-0.5,
        ),
        EntryCandidate(
            timestamp_ist=datetime(2026, 12, 24, 10, 6),
            trade_date=TD,
            trading_symbol="NIFTY26DEC25500CE",
            option_type="CE",
            expiry_date=EXP,
            strike_price=25500.0,
            lot_size=65,
            bid=99.0,
            ask=99.3,
            expected_ev_base_inr=-1.0,
            book_pressure=0.05,
            ofi_purity=-0.05,
            ce_minus_pe_turnover_imb=0.2,
        ),
        # Scan at 10:07 has positive ofi_purity -> resets streak back to 0!
        EntryCandidate(
            timestamp_ist=datetime(2026, 12, 24, 10, 7),
            trade_date=TD,
            trading_symbol="NIFTY26DEC25500CE",
            option_type="CE",
            expiry_date=EXP,
            strike_price=25500.0,
            lot_size=65,
            bid=99.5,
            ask=99.8,
            expected_ev_base_inr=-1.0,
            book_pressure=0.05,
            ofi_purity=0.01,
            ce_minus_pe_turnover_imb=0.2,
        ),
        # Scans at 10:08 and 10:09 trigger 2 consecutive reversed OFI checks -> API_OFI_NEG_2M
        EntryCandidate(
            timestamp_ist=datetime(2026, 12, 24, 10, 8),
            trade_date=TD,
            trading_symbol="NIFTY26DEC25500CE",
            option_type="CE",
            expiry_date=EXP,
            strike_price=25500.0,
            lot_size=65,
            bid=98.0,
            ask=98.3,
            expected_ev_base_inr=-1.0,
            book_pressure=0.05,
            ofi_purity=-0.03,
            ce_minus_pe_turnover_imb=0.2,
        ),
        EntryCandidate(
            timestamp_ist=datetime(2026, 12, 24, 10, 9),
            trade_date=TD,
            trading_symbol="NIFTY26DEC25500CE",
            option_type="CE",
            expiry_date=EXP,
            strike_price=25500.0,
            lot_size=65,
            bid=96.5,
            ask=96.8,
            expected_ev_base_inr=-1.0,
            book_pressure=0.05,
            ofi_purity=-0.04,
            ce_minus_pe_turnover_imb=0.2,
        ),
    ]
    ticks = [
        _tick(10, 6, 30, bid=99.0, ask=99.3),
        _tick(10, 7, 30, bid=99.5, ask=99.8),
        _tick(10, 8, 30, bid=98.0, ask=98.3),
        _tick(10, 9, 1, bid=96.2, ask=96.5),
    ]
    trades = simulate_sequential_paper_trades(
        candidates=cands,
        ticks=ticks,
        config=PaperEngineConfig(
            state_dir=tmp_path / "s2",
            confirmation_bars=1,
            stop_pct=0.12,
            api_flow_exit_mode="ce_pe_or_ofi_flip",
        ),
    )
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "API_OFI_NEG_2M"
    assert trades[0]["exit_bid"] == 96.2

    # 3. Hard -12% catastrophe floor still fires if price hits -12% before flow triggers.
    hard_trades = simulate_sequential_paper_trades(
        candidates=cands[:1],
        ticks=[_tick(10, 5, 30, bid=87.9, ask=88.2)],
        config=PaperEngineConfig(
            state_dir=tmp_path / "s3",
            confirmation_bars=1,
            stop_pct=0.12,
            api_flow_exit_mode="ce_pe_or_ofi_flip",
        ),
    )
    assert len(hard_trades) == 1
    assert hard_trades[0]["exit_reason"] == "STOP"

    # 4. rule_c_4 / rule_c_conv aliases & rule_c_5 conviction scoring parity
    p_c4 = resolve_strategy_preset("rule_c_4")
    p_alias = resolve_strategy_preset("rule_c_conv")
    assert p_c4 == p_alias
    assert p_c4.min_oi_vol_conviction == 0.01
    assert p_c4.stop_pct == 0.12
    assert PAPER_STRATEGY_PRESETS["rule_c_5"].api_flow_exit_mode == "ce_pe_turn_flip"
    cfg_conv = build_preset_engine_config("rule_c_conv", state_dir=tmp_path / "conv")
    assert cfg_conv.stop_pct == 0.12 and cfg_conv.api_flow_exit_mode == "none"

    churn_row = {
        "option_type": "PE",
        "spot_return_15m": -0.0020,
        "ofi_purity": 0.08,
        "book_pressure": 0.12,
        "decay_30m_exact_frac": 0.02,
        "oi_vol_conviction": 0.005,
        "vol_oi_turnover_5m": 0.40,
        "ce_minus_pe_turnover_imb": -0.20,
    }
    assert score_strategy_preset("rule_c", churn_row) > 0.0
    assert score_strategy_preset("rule_c_4", churn_row) == -1.0
    assert score_strategy_preset("rule_c_conv", churn_row) == -1.0
    assert score_strategy_preset("rule_c_5", dict(churn_row, oi_vol_conviction=0.02)) > 0.0




