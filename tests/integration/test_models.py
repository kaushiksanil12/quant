"""Tests for EOD OHLC RV estimators, HAR-RV, baselines, purged walk-forward, and leak checks."""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from contracts.market_data import SyntheticDataWarning
from contracts.models import StrategyConfig
from data_loading.synthetic import SyntheticNiftyGenerator
from models import (
    OOS_FORECAST_POLARS_SCHEMA,
    DataLeakageError,
    HarRvConfig,
    NaiveLastRvModel,
    PurgedWalkForwardConfig,
    RvEstimatorKind,
    WalkForwardFold,
    build_forward_rv_target_pure,
    build_har_features_pure,
    compute_ohlc_rv_series,
    compute_qlike,
    compute_rmse,
    daily_close_to_close_rv,
    daily_garman_klass_rv,
    daily_parkinson_rv,
    detect_future_feature_leakage,
    detect_target_leakage_in_features,
    extract_near_futures_ohlc,
    fit_har_rv_fold,
    generate_purged_walk_forward_folds,
    mincer_zarnowitz_regression,
    predict_har_rv_fold,
    read_oos_forecasts_parquet,
    run_purged_walk_forward_rv,
    verify_fold_no_leakage,
)
from pipelines.synthetic_rv_pipeline import run_synthetic_rv_pipeline


def test_ohlc_rv_estimators_analytical_and_rollover_safe() -> None:
    opens = np.array([100.0, 102.0, 101.0])
    highs = np.array([104.0, 105.0, 103.0])
    lows = np.array([98.0, 100.0, 99.0])
    closes = np.array([102.0, 101.0, 102.5])

    cc = daily_close_to_close_rv(closes, trading_days_per_year=252)
    assert np.isnan(cc[0])
    assert cc[1] == pytest.approx(abs(math.log(101.0 / 102.0)) * math.sqrt(252.0))

    pk = daily_parkinson_rv(highs, lows, trading_days_per_year=252)
    expected_pk0 = math.sqrt(252.0 * (math.log(104.0 / 98.0) ** 2) / (4.0 * math.log(2.0)))
    assert pk[0] == pytest.approx(expected_pk0)

    gk = daily_garman_klass_rv(opens, highs, lows, closes, trading_days_per_year=252)
    expected_gk0_var = 0.5 * (math.log(104.0 / 98.0) ** 2) - (2.0 * math.log(2.0) - 1.0) * (
        math.log(102.0 / 100.0) ** 2
    )
    assert gk[0] == pytest.approx(math.sqrt(252.0 * expected_gk0_var))

    series = compute_ohlc_rv_series(
        opens, highs, lows, closes, window_days=2, trading_days_per_year=252
    )
    assert np.isnan(series.parkinson_rolling[0])
    assert series.parkinson_rolling[1] == pytest.approx(
        math.sqrt(0.5 * (pk[0] ** 2 + pk[1] ** 2))
    )

    # Invalid bar (low > close) returns NaN
    bad_gk = daily_garman_klass_rv([100.0], [105.0], [103.0], [102.0])
    assert np.isnan(bad_gk[0])


def test_purge_and_embargo_no_label_overlap() -> None:
    n = 420
    dates = [date(2023, 1, 2) + timedelta(days=i) for i in range(n)]
    wf_cfg = PurgedWalkForwardConfig(
        train_window_days=180,
        test_window_days=42,
        step_days=21,
        horizon_days=21,
        purge_days=21,
        embargo_days=21,
    )
    folds = generate_purged_walk_forward_folds(n, wf_cfg, dates=dates)
    assert len(folds) >= 5

    h = wf_cfg.horizon_days
    for fold in folds:
        test_start = int(np.min(fold.test_indices))
        test_end = int(np.max(fold.test_indices))
        max_train = int(np.max(fold.train_indices))

        # No training sample's forward label window [i + 1, i + h] may touch [test_start, test_end]
        for train_i in fold.train_indices:
            lbl_start = int(train_i) + 1
            lbl_end = int(train_i) + h
            assert lbl_end < test_start
            assert lbl_start < test_start

        assert len(fold.purged_indices) == 21
        assert int(np.min(fold.purged_indices)) == max_train + 1
        assert int(np.max(fold.purged_indices)) == test_start - 1
        assert len(fold.embargo_indices) <= 21
        if len(fold.embargo_indices) > 0:
            assert int(np.min(fold.embargo_indices)) == test_end + 1

    # Violating purge (< horizon) or embargo (!= horizon) raises DataLeakageError
    with pytest.raises(DataLeakageError, match="purge_days"):
        PurgedWalkForwardConfig(
            train_window_days=180, test_window_days=42, step_days=21, horizon_days=21, purge_days=20
        )
    with pytest.raises(DataLeakageError, match="embargo_days"):
        PurgedWalkForwardConfig(
            train_window_days=180,
            test_window_days=42,
            step_days=21,
            horizon_days=21,
            purge_days=21,
            embargo_days=10,
        )

    # Unpurged fold explicitly rejected by verify_fold_no_leakage
    leaky_fold = WalkForwardFold(
        fold_id=0,
        train_indices=np.arange(0, 200, dtype=np.int64),
        purged_indices=np.arange(200, 205, dtype=np.int64),
        test_indices=np.arange(205, 240, dtype=np.int64),
        embargo_indices=np.arange(240, 261, dtype=np.int64),
    )
    with pytest.raises(DataLeakageError, match="label window"):
        verify_fold_no_leakage(leaky_fold, horizon_days=21)


def test_deliberate_leak_injection_detected() -> None:
    rng = np.random.default_rng(7)
    n = 300
    rv = np.clip(0.14 + 0.03 * np.sin(np.linspace(0, 12, n)) + rng.normal(0.0, 0.01, n), 0.05, 0.5)
    raw_df = pl.DataFrame(
        {
            "date": [date(2023, 1, 2) + timedelta(days=i) for i in range(n)],
            "daily_rv": rv,
        }
    )

    # 1) Causal builder passes check
    def causal_builder(df: pl.DataFrame) -> npt.NDArray[np.float64]:
        return build_har_features_pure(df.get_column("daily_rv").to_numpy())

    detect_future_feature_leakage(
        raw_df, causal_builder, cutoff_idx=180, feature_names=("rv_d", "rv_w", "rv_m")
    )

    # 2) Deliberate future lead feature (shift(-1)) is caught immediately
    def leaked_lead_builder(df: pl.DataFrame) -> npt.NDArray[np.float64]:
        x = build_har_features_pure(df.get_column("daily_rv").to_numpy())
        lead = df.get_column("daily_rv").shift(-1).to_numpy()
        return np.column_stack([x, lead])

    with pytest.raises(DataLeakageError, match="leaked_lead"):
        detect_future_feature_leakage(
            raw_df,
            leaked_lead_builder,
            cutoff_idx=180,
            feature_names=("rv_d", "rv_w", "rv_m", "leaked_lead"),
        )

    # 3) Deliberate global scaler fit across train+test is caught immediately
    def leaked_global_scaler_builder(df: pl.DataFrame) -> npt.NDArray[np.float64]:
        arr = df.get_column("daily_rv").to_numpy()
        scaled = (arr - np.mean(arr)) / np.std(arr)
        return np.asarray(scaled[:, np.newaxis], dtype=np.float64)

    with pytest.raises(DataLeakageError, match="global_scaled_rv"):
        detect_future_feature_leakage(
            raw_df,
            leaked_global_scaler_builder,
            cutoff_idx=180,
            feature_names=("global_scaled_rv",),
        )

    # 4) Precomputed feature matrix leaking forward label y_all is caught by target leak guard
    y_all = build_forward_rv_target_pure(rv, horizon_days=21)
    x_causal = build_har_features_pure(rv)
    x_with_target = np.column_stack([x_causal, y_all])
    train_idx = np.arange(25, 220, dtype=np.int64)
    with pytest.raises(DataLeakageError, match="Target leakage detected"):
        detect_target_leakage_in_features(
            x_with_target,
            y_all,
            train_idx,
            feature_names=("rv_d", "rv_w", "rv_m", "future_target_copy"),
        )


def test_forecasts_for_day_t_unchanged_when_future_rows_removed(
    default_strategy_config: StrategyConfig,
) -> None:
    gen = SyntheticNiftyGenerator(default_strategy_config, start_date=date(2023, 1, 2))
    chain_full = gen.generate(emit_warning=False)

    fut_ohlc_full = extract_near_futures_ohlc(chain_full)
    dates_full = fut_ohlc_full.get_column("trade_date").to_list()
    rv_full = daily_garman_klass_rv(
        fut_ohlc_full.get_column("open").to_numpy(),
        fut_ohlc_full.get_column("high").to_numpy(),
        fut_ohlc_full.get_column("low").to_numpy(),
        fut_ohlc_full.get_column("close").to_numpy(),
        trading_days_per_year=default_strategy_config.pricing.trading_days_per_year,
    )

    cutoff_idx = 310
    cutoff_date = dates_full[cutoff_idx]

    # Truncated chain with all rows > cutoff_date removed
    chain_trunc = chain_full.filter(pl.col("trade_date") <= cutoff_date)
    fut_ohlc_trunc = extract_near_futures_ohlc(chain_trunc)
    dates_trunc = fut_ohlc_trunc.get_column("trade_date").to_list()
    rv_trunc = daily_garman_klass_rv(
        fut_ohlc_trunc.get_column("open").to_numpy(),
        fut_ohlc_trunc.get_column("high").to_numpy(),
        fut_ohlc_trunc.get_column("low").to_numpy(),
        fut_ohlc_trunc.get_column("close").to_numpy(),
        trading_days_per_year=default_strategy_config.pricing.trading_days_per_year,
    )

    wf_cfg = PurgedWalkForwardConfig.from_strategy_config(default_strategy_config, horizon_days=21)
    har_cfg = HarRvConfig(horizon_days=21)

    res_full = run_purged_walk_forward_rv(
        dates_full, rv_full, wf_cfg, har_config=har_cfg, allow_partial_final_test=True
    )
    res_trunc = run_purged_walk_forward_rv(
        dates_trunc, rv_trunc, wf_cfg, har_config=har_cfg, allow_partial_final_test=True
    )

    full_oos_sub = res_full.oos_forecast_table.filter(pl.col("date") <= cutoff_date)
    assert full_oos_sub.height > 0
    assert_frame_equal(full_oos_sub, res_trunc.oos_forecast_table)

    raw_full_sub = res_full.raw_oos_predictions.filter(pl.col("date") <= cutoff_date).drop("y_true")
    raw_trunc_sub = res_trunc.raw_oos_predictions.drop("y_true")
    assert_frame_equal(raw_full_sub, raw_trunc_sub)


def test_har_rv_fitting_baselines_and_evaluation_metrics() -> None:
    rng = np.random.default_rng(99)
    n = 400
    # Synthetic persistent AR/HAR volatility process
    rv = np.empty(n, dtype=np.float64)
    rv[0] = 0.16
    for t in range(1, n):
        rv[t] = max(0.05, 0.02 + 0.85 * rv[t - 1] + rng.normal(0.0, 0.012))

    har_cfg = HarRvConfig(weekly_lag=5, monthly_lag=21, horizon_days=10)
    x_all = build_har_features_pure(rv, weekly_lag=5, monthly_lag=21)
    y_all = build_forward_rv_target_pure(rv, horizon_days=10)

    train_idx = np.arange(25, 260, dtype=np.int64)
    test_idx = np.arange(270, 380, dtype=np.int64)
    model = fit_har_rv_fold(x_all[train_idx], y_all[train_idx], config=har_cfg)
    preds = predict_har_rv_fold(model, x_all[test_idx])
    y_test = y_all[test_idx]

    rmse_har = compute_rmse(y_test, preds)
    qlike_har = compute_qlike(y_test, preds)
    naive_preds = NaiveLastRvModel(feature_col_index=0).predict(x_all[test_idx])
    rmse_naive = compute_rmse(y_test, naive_preds)

    assert rmse_har < rmse_naive
    assert qlike_har >= 0.0
    assert compute_qlike(y_test, y_test) == pytest.approx(0.0, abs=1e-12)
    # QLIKE penalizes under-prediction more heavily than symmetric over-prediction
    assert compute_qlike(np.array([0.20]), np.array([0.15])) > compute_qlike(
        np.array([0.20]), np.array([0.25])
    )

    mz_good = mincer_zarnowitz_regression(y_test, preds, hac_max_lags=9)
    assert mz_good.r2 > 0.15
    assert 0.3 < mz_good.beta < 1.7
    assert mz_good.wald_pvalue > 0.05

    # Exact linear Mincer-Zarnowitz check on calibrated signal
    x_cal = np.linspace(0.10, 0.30, 80)
    y_cal = x_cal + rng.normal(0.0, 0.003, size=80)
    mz_cal = mincer_zarnowitz_regression(y_cal, x_cal, hac_max_lags=0)
    assert mz_cal.r2 > 0.95
    assert mz_cal.alpha == pytest.approx(0.0, abs=0.01)
    assert mz_cal.beta == pytest.approx(1.0, abs=0.05)

    # Biased forecast rejected strongly by Mincer-Zarnowitz joint Wald test
    mz_bad = mincer_zarnowitz_regression(y_test, preds * 2.0 + 0.15, hac_max_lags=9)
    assert mz_bad.wald_pvalue < 1e-4


def test_run_synthetic_rv_pipeline_emits_warning_logs_folds_and_writes_parquet(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    out_pq = tmp_path / "oos_forecasts.parquet"
    with caplog.at_level(logging.INFO), pytest.warns(
        SyntheticDataWarning, match="NOT evidence of edge"
    ):
        res = run_synthetic_rv_pipeline(
            horizon_days=21,
            estimator=RvEstimatorKind.GARMAN_KLASS,
            output_parquet=out_pq,
        )

    assert any("Fold 0 |" in rec.message for rec in caplog.records)
    assert any("AGGREGATE | model=har_rv" in rec.message for rec in caplog.records)

    assert out_pq.exists()
    read_back = read_oos_forecasts_parquet(out_pq)
    assert read_back.schema == OOS_FORECAST_POLARS_SCHEMA
    assert read_back.equals(res.oos_forecast_table)
    assert read_back.get_column("date").is_unique().all()

    agg = res.metrics_table.filter(pl.col("scope") == "AGGREGATE")
    assert set(agg.get_column("model_name").to_list()) == {"ewma_rv", "har_rv", "naive_last_rv"}
    assert len(res.folds) >= 6


def test_model_service_aliases_and_real_rv_pipeline_on_parquet_cache(
    tmp_path: Path,
    default_strategy_config: StrategyConfig,
) -> None:
    from models.config import load_model_config
    from models.evaluate import build_oos_forecast_table
    from models.service import ForecastModelService
    from pipelines.real_rv_pipeline import run_real_rv_pipeline

    gen = SyntheticNiftyGenerator(default_strategy_config, start_date=date(2023, 1, 2))
    chain_df = gen.generate(emit_warning=False)

    # Export to Hive-partitioned Parquet mimicking BhavcopyLoader._parquet_cache
    bhav_dir = tmp_path / "fo"
    cache_dir = bhav_dir / "_parquet_cache"
    for yr in (2023, 2024):
        sub = chain_df.filter(pl.col("trade_date").dt.year() == yr)
        if sub.height > 0:
            part_dir = cache_dir / f"year={yr}"
            part_dir.mkdir(parents=True, exist_ok=True)
            sub.write_parquet(part_dir / "data.parquet")

    # Verify ForecastModelService config defaults & baseline alias extraction
    svc = ForecastModelService()
    mcfg = load_model_config()
    assert mcfg.expanding_window is True
    assert mcfg.fit_in_log_space is True

    dates, daily_rv = svc.compute_daily_rv_from_chain(chain_df)
    ewma_eval = svc.evaluate_walk_forward(dates=dates, daily_rv=daily_rv, primary_model="ewma")
    assert ewma_eval.oos_forecast_table.height > 0
    naive_tbl = build_oos_forecast_table(ewma_eval.raw_oos_predictions, model_name="naive")
    assert naive_tbl.height > 0

    out_dir = tmp_path / "models_out"
    res = run_real_rv_pipeline(
        bhavcopy_dir=bhav_dir,
        spot_csv_path=None,
        cache_dir=cache_dir,
        output_dir=out_dir,
    )
    assert res.truncation_check_passed is True
    assert res.oos_forecasts_path is not None and res.oos_forecasts_path.exists()
    assert res.report_path is not None and res.report_path.exists()
    read_back = read_oos_forecasts_parquet(res.oos_forecasts_path)
    assert read_back.schema == OOS_FORECAST_POLARS_SCHEMA
    assert read_back.height > 0
    assert len(res.benchmark_summary) == 8
