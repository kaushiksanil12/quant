"""Unit tests for HAR-TCJ threshold bipower decomposition and walk-forward benchmark."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from ml.training.har_tcj import (
    _decompose_day_returns,
    benchmark_har_tcj_vs_har_rv,
    build_daily_tcj_from_1min,
)


def test_decompose_day_returns_isolates_spike_and_preserves_identity() -> None:
    rng = np.random.default_rng(7)
    smooth = rng.normal(0.0, 0.001, size=75)
    rv_s, _bv_s, cont_s, tj_s = _decompose_day_returns(smooth, z_threshold=3.0)
    assert math.isclose(cont_s + tj_s, rv_s, rel_tol=1e-12, abs_tol=1e-15)
    assert tj_s / rv_s < 0.15

    spiky = smooth.copy()
    spiky[30] = 0.025  # 25-sigma discrete jump
    rv_j, bv_j, cont_j, tj_j = _decompose_day_returns(spiky, z_threshold=3.0)
    assert math.isclose(cont_j + tj_j, rv_j, rel_tol=1e-12, abs_tol=1e-15)
    assert tj_j > 0.5 * (0.025**2)
    assert bv_j < rv_j


def test_build_daily_tcj_and_benchmark_runs_cleanly() -> None:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    px = 20000.0
    cur = date(2024, 1, 1)
    kept = 0
    while kept < 340:
        if cur.weekday() < 5:
            vol = 0.0005 if (kept % 20) < 12 else 0.0012
            t0 = datetime.combine(cur, datetime.min.time()) + timedelta(hours=9, minutes=15)
            for m in range(220):
                shock = float(rng.normal(0.0, vol))
                if kept % 15 == 0 and m == 100:
                    shock += 0.012
                px_open = px
                px_close = px * math.exp(shock)
                rows.append(
                    {
                        "trade_date": cur,
                        "timestamp_ist": t0 + timedelta(minutes=m),
                        "open": px_open,
                        "high": max(px_open, px_close) * 1.0002,
                        "low": min(px_open, px_close) * 0.9998,
                        "close": px_close,
                    }
                )
                px = px_close
            kept += 1
        cur += timedelta(days=1)

    daily = build_daily_tcj_from_1min(pl.DataFrame(rows), min_1m_bars=200)
    assert daily.height == 340
    # Exact telescoping: continuous_total_5m + jump_5m == rv_total_5m
    diff = (daily["continuous_total_5m"] + daily["jump_5m"] - daily["rv_total_5m"]).to_numpy()
    assert np.allclose(diff, 0.0, atol=1e-12)

    res = benchmark_har_tcj_vs_har_rv(
        daily, initial_train_days=273, test_window_days=21, step_days=21
    )
    assert res.n_folds >= 2
    assert res.jump_day_count > 0
    assert set(res.models.keys()) == {
        "yesterday_rv",
        "avg_22d_rv",
        "har_rv_5m_log",
        "har_tcj_5m_log",
    }
