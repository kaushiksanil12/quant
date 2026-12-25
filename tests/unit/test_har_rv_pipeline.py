"""Unit tests for Stage 1 HAR-RV pipeline (RV math, overnight, look-ahead, reproducibility)."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ml.training.evaluate import compute_bias, compute_mae, compute_qlike_variance
from ml.training.har_rv import build_har_features_pure
from ml.training.intraday_rv import build_daily_rv_from_1min
from ml.training.train_har_rv import HarRvStage1Config, run_stage1_har_rv
from ml.training.walk_forward import detect_future_feature_leakage


def _make_synthetic_1min(
    n_days: int = 120,
    bars_per_day: int = 30,
    *,
    include_pre_open: bool = True,
    seed: int = 7,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    px = 20000.0
    cur_d = date(2024, 1, 1)
    days_written = 0
    while days_written < n_days:
        if cur_d.weekday() >= 5:
            cur_d += timedelta(days=1)
            continue
        if include_pre_open:
            rows.append(
                {
                    "timestamp_ist": datetime.combine(cur_d, datetime.min.time())
                    + timedelta(hours=9, minutes=5),
                    "trade_date": cur_d,
                    "open": px * 1.05,  # wild pre-open spike that MUST be dropped
                    "close": px * 1.05,
                }
            )
        # Small overnight jump
        px *= math.exp(float(rng.normal(0.0, 0.003)))
        start_dt = datetime.combine(cur_d, datetime.min.time()) + timedelta(hours=9, minutes=15)
        for m in range(bars_per_day):
            o_px = px
            c_px = o_px * math.exp(float(rng.normal(0.0, 0.001)))
            rows.append(
                {
                    "timestamp_ist": start_dt + timedelta(minutes=m),
                    "trade_date": cur_d,
                    "open": o_px,
                    "close": c_px,
                }
            )
            px = c_px
        days_written += 1
        cur_d += timedelta(days=1)
    return pl.DataFrame(rows)


def test_build_daily_rv_drops_pre_open_and_separates_overnight() -> None:
    df = _make_synthetic_1min(n_days=5, bars_per_day=30, include_pre_open=True, seed=1)
    res = build_daily_rv_from_1min(df, min_1m_bars=20)
    assert res.pre_open_rows_dropped == 5
    assert res.daily_table.height == 4  # day 1 lacks prev_session_close
    for row in res.daily_table.to_dicts():
        assert row["rv_total_1m"] >= row["rv_intraday_1m"]
        assert math.isclose(
            row["rv_total_1m"],
            row["rv_intraday_1m"] + row["rv_overnight"],
            rel_tol=1e-12,
        )
        assert math.isclose(
            row["rv_total_5m"],
            row["rv_intraday_5m"] + row["rv_overnight"],
            rel_tol=1e-12,
        )
        # Check exact overnight return identity ln(O_t / C_{t-1})
        expected_r_on = math.log(row["session_open"] / row["prev_session_close"])
        assert math.isclose(row["r_overnight"], expected_r_on, rel_tol=1e-12)


def test_build_daily_rv_drops_partial_sessions() -> None:
    df = _make_synthetic_1min(n_days=4, bars_per_day=30, include_pre_open=False, seed=2)
    # Add a 10-bar Muhurat-like day that must be dropped when min_1m_bars=20.
    muhurat = date(2024, 1, 10)
    extra = pl.DataFrame(
        [
            {
                "timestamp_ist": datetime(2024, 1, 10, 9, 15) + timedelta(minutes=m),
                "trade_date": muhurat,
                "open": 20000.0,
                "close": 20010.0,
            }
            for m in range(10)
        ]
    )
    res = build_daily_rv_from_1min(pl.concat([df, extra]), min_1m_bars=20)
    assert len(res.dropped_sessions) == 1
    assert res.dropped_sessions[0]["trade_date"] == "2024-01-10"
    assert res.dropped_sessions[0]["n_1m_bars"] == 10
    assert res.dropped_sessions[0]["reason"] == "low_bar_count"
    assert muhurat not in res.daily_table.get_column("trade_date").to_list()


def test_har_features_no_lookahead() -> None:
    df = _make_synthetic_1min(n_days=45, bars_per_day=20, include_pre_open=False, seed=3)
    daily = build_daily_rv_from_1min(df, min_1m_bars=15).daily_table.select(
        "trade_date", "rv_total_1m"
    )

    def _feat_fn(sub: pl.DataFrame) -> np.ndarray:
        return build_har_features_pure(
            sub.get_column("rv_total_1m").to_numpy(), weekly_lag=5, monthly_lag=22
        )

    detect_future_feature_leakage(
        daily, _feat_fn, cutoff_idx=30, feature_names=("rv_d", "rv_w", "rv_m")
    )


def test_metrics_mae_bias_qlike_exact() -> None:
    yt = np.array([1.0, 2.0, 4.0])
    yp = np.array([1.5, 2.0, 3.0])
    assert math.isclose(compute_mae(yt, yp), (0.5 + 0.0 + 1.0) / 3.0, rel_tol=1e-12)
    assert math.isclose(compute_bias(yt, yp), (0.5 + 0.0 - 1.0) / 3.0, rel_tol=1e-12)
    assert math.isclose(compute_qlike_variance(yt, yt), 0.0, abs_tol=1e-12)


def test_stage1_reproducible_byte_for_byte(tmp_path: Path) -> None:
    df = _make_synthetic_1min(n_days=140, bars_per_day=20, include_pre_open=True, seed=9)
    candles_path = tmp_path / "nifty50_1min.parquet"
    df.write_parquet(candles_path)

    cfg = HarRvStage1Config(
        initial_train_days=60,
        test_window_days=15,
        step_days=15,
        min_1m_bars=15,
    )
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    res_a = run_stage1_har_rv(
        candles_1m_path=candles_path, models_root=out_a, cfg=cfg, reproduce_command="test"
    )
    res_b = run_stage1_har_rv(
        candles_1m_path=candles_path, models_root=out_b, cfg=cfg, reproduce_command="test"
    )

    for variant in ("1m", "5m"):
        dir_a = Path(res_a[variant]["bundle_dir"])
        dir_b = Path(res_b[variant]["bundle_dir"])
        assert dir_a.name == dir_b.name  # identical model_id
        for fname in ("model.json", "manifest.json", "config.json", "metrics.json"):
            assert (dir_a / fname).read_bytes() == (dir_b / fname).read_bytes()
