"""Unit tests for the strictly paper-mode intraday sequential NIFTY options stack."""

from __future__ import annotations

import numpy as np

from backend.paper.intraday import (
    DepthLevel,
    EvGateConfig,
    IntradayPaperStateMachine,
    PaperState,
    TripleBarrierConfig,
    annualize_rv,
    compute_book_pressure,
    compute_deflated_sharpe_ratio,
    compute_dual_round_trip_cost,
    compute_order_flow_imbalance,
    compute_session_time_bucket,
    evaluate_ev_gate,
    evaluate_vol_cheapness_gate,
    fit_har_rv_h1,
    fit_l2_logreg,
    fit_platt_scaling,
    iter_purged_walk_forward_splits,
    label_triple_barrier,
    predict_calibrated_proba,
    predict_har_rv_h1_ann,
    realized_variance_from_5m_prices,
    should_enable_hmm_addon,
    walk_l8_book,
)


def test_dual_cost_80_option_benchmark() -> None:
    res = compute_dual_round_trip_cost(buy_price=80.0, sell_price=80.0, qty=65, spread_pts=0.25)
    assert abs(res.api_zero_brokerage.statutory_and_brokerage_inr - 12.88) < 0.05
    assert abs(res.api_zero_brokerage.spread_inr - 16.25) < 0.01
    assert abs(res.api_zero_brokerage.total_inr - 29.13) < 0.05
    assert abs(res.stress_20_brokerage.brokerage_inr - 40.0) < 1e-6
    assert abs(res.stress_20_brokerage.total_inr - 76.33) < 0.05


def test_l8_book_walk_pressure_and_ofi() -> None:
    asks = [DepthLevel(80.25, 40), DepthLevel(80.50, 100)]
    bids = [DepthLevel(80.00, 100), DepthLevel(79.75, 100)]
    fill = walk_l8_book(asks, target_qty=65, opposing_levels=bids)
    assert fill.filled_qty == 65
    assert fill.unfilled_qty == 0
    expected_vwap = (40 * 80.25 + 25 * 80.50) / 65
    assert abs(fill.vwap_price - expected_vwap) < 1e-3
    assert compute_book_pressure(bids, asks) > 0.0

    prev_asks = [DepthLevel(80.25, 60), DepthLevel(80.50, 100)]
    prev_bids = [DepthLevel(80.00, 80), DepthLevel(79.75, 100)]
    assert compute_order_flow_imbalance(prev_bids, prev_asks, bids, asks, levels=2) == 40.0


def test_har_rv_h1_and_vol_gate() -> None:
    prices = [25000.0 * (1.0 + 0.001 * ((-1) ** i)) for i in range(40)]
    rv = realized_variance_from_5m_prices(prices)
    assert rv > 0.0
    assert annualize_rv(rv) > 0.0

    daily_rvs = [0.0001 + 0.00001 * (i % 5) for i in range(40)]
    params = fit_har_rv_h1(daily_rvs)
    pred = predict_har_rv_h1_ann(params, daily_rvs[-22:])
    assert pred > 0.0

    assert evaluate_vol_cheapness_gate(0.20, 0.16).allow_entry is True
    assert evaluate_vol_cheapness_gate(0.14, 0.16).allow_entry is False


def test_triple_barrier_cv_and_platt_logreg() -> None:
    cfg = TripleBarrierConfig(take_profit_pct=0.30, stop_loss_pct=0.15, max_hold_bars=4)
    labels = label_triple_barrier([100.0, 110.0, 132.0, 90.0, 70.0, 70.0], cfg)
    assert labels[0] == 1  # TP hit first
    assert labels[2] == -1  # SL hit first

    assert compute_session_time_bucket(9 * 60 + 15) == 0.0
    assert compute_session_time_bucket(15 * 60 + 40) == 1.0

    sessions = np.repeat(np.arange(12), 5)
    splits = list(
        iter_purged_walk_forward_splits(sessions.tolist(), n_splits=3, min_train_sessions=5)
    )
    assert len(splits) >= 1
    for s in splits:
        assert max(sessions[s.train_indices]) + 1 < min(sessions[s.test_indices])

    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 7))
    y = (x[:, 0] + x[:, 1] > 0).astype(np.float64)
    model = fit_l2_logreg(x[:60], y[:60])
    cal = fit_platt_scaling(model, x[60:], y[60:])
    probs = predict_calibrated_proba(cal, x[60:])
    assert probs.shape == (20,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_ev_gate_2x_spread_and_state_machine() -> None:
    ok = evaluate_ev_gate(
        p_tp=0.45,
        p_sl=0.35,
        p_to=0.20,
        entry_price=80.0,
        theta_30m_inr=12.0,
        observed_spread_pts=0.25,
    )
    assert ok.fire_trade is True
    assert ok.expected_net_pnl_2x_spread_inr > 0.0

    bad = evaluate_ev_gate(
        p_tp=0.20,
        p_sl=0.50,
        p_to=0.30,
        entry_price=80.0,
        theta_30m_inr=15.0,
        observed_spread_pts=0.25,
    )
    assert bad.fire_trade is False

    sm = IntradayPaperStateMachine(EvGateConfig())
    assert sm.can_enter(9 * 60 + 20, 80.0, 80.25)[0] is False  # before 09:30
    assert sm.can_enter(10 * 60, 145.0, 145.25)[0] is False  # above ₹140 cap
    assert sm.can_enter(10 * 60, 80.0, 80.75)[0] is False  # spread > 0.50
    assert sm.can_enter(10 * 60, 80.0, 80.25)[0] is True

    pos = sm.enter_long("NIFTY26D2225200CE", ask_fill=80.25, ts_epoch=1000.0)
    assert sm.state == PaperState.OPEN_LONG
    assert (
        sm.check_exit(
            bid_price=pos.take_profit_price + 0.5, ts_epoch=1200.0, minute_of_day_ist=600
        )
        == "take_profit"
    )
    assert (
        sm.check_exit(bid_price=80.0, ts_epoch=1000.0 + 1800.0, minute_of_day_ist=600)
        == "time_stop"
    )
    assert (
        sm.check_exit(bid_price=80.0, ts_epoch=1100.0, minute_of_day_ist=15 * 60 + 10)
        == "hard_exit_1510"
    )

    sm.close_position(bid_fill=70.0)
    assert sm.trades_today == 1
    assert PaperState(sm.state) == PaperState.CLOSED_DAY  # loss > ₹500 kill-switch triggered


def test_dsr_and_hmm_gate() -> None:
    report = compute_deflated_sharpe_ratio(
        observed_sharpe=0.25, n_obs=120, n_trials=20, sharpe_std_across_trials=0.10
    )
    assert 0.0 <= report.dsr <= 1.0
    assert should_enable_hmm_addon(15.0) is True
    assert should_enable_hmm_addon(-5.0) is False
