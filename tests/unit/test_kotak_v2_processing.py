"""Unit tests for Silver-layer Kotak Neo schema=v2 processing."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from ml.data_processing import (
    KotakV2SchemaError,
    build_daily_session_rv_and_atm_iv,
    build_option_5m_features,
    build_spot_5m_bars,
    process_kotak_v2_day,
    validate_kotak_v2_schema,
)


def _base_row(ts: datetime, kind: str, sym: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "schema_version": "v2",
        "pricing_model_version": "black76_v1.0",
        "risk_free_rate": 0.065,
        "received_at_ist": ts,
        "received_epoch_ms": int(ts.timestamp() * 1000),
        "exchange_time_ist": ts,
        "has_exchange_time": True,
        "is_stale": False,
        "trade_date": ts.date(),
        "instrument_kind": kind,
        "trading_symbol": sym,
        "expiry_date": None if kind in {"SPOT", "VIX"} else date(2026, 12, 29),
        "strike_price": None if kind != "OPTION" else 25500.0,
        "option_type": None if kind != "OPTION" else "CE",
        "lot_size": None if kind in {"SPOT", "VIX"} else 65,
        "ltp": 25500.0 if kind == "SPOT" else 100.0,
        "avg_trade_price": 100.0,
        "total_buy_qty": 1000,
        "total_sell_qty": 900,
        "spot_at_tick": 25500.0,
        "forward_price": 25540.0,
        "basis_pts": 40.0,
        "india_vix_at_tick": 13.0,
        "moneyness_pts": None if kind != "OPTION" else 0.0,
        "bid": 0.0 if kind == "SPOT" else 99.8,
        "ask": 0.0 if kind == "SPOT" else 100.2,
        "spread_pts": 0.0 if kind == "SPOT" else 0.4,
        "full_spread_bps": None if kind == "SPOT" else 40.0,
        "book_pressure": 0.0 if kind == "SPOT" else 0.1,
        "volume": 0 if kind == "SPOT" else 1000,
        "open_interest": 0 if kind == "SPOT" else 50000,
        "iv": None if kind != "OPTION" else 0.11,
        "delta": None if kind != "OPTION" else 0.50,
        "gamma": None if kind != "OPTION" else 0.001,
        "vega": None if kind != "OPTION" else 10.0,
        "theta_per_day": None if kind != "OPTION" else -11.0,
        "greeks_status": "not_option" if kind != "OPTION" else "OK",
    }
    for i in range(1, 6):
        row[f"bid_p{i}"] = 0.0 if kind == "SPOT" else 100.0 - 0.2 * i
        row[f"bid_q{i}"] = 0 if kind == "SPOT" else 100 * i
        row[f"ask_p{i}"] = 0.0 if kind == "SPOT" else 100.0 + 0.2 * i
        row[f"ask_q{i}"] = 0 if kind == "SPOT" else 100 * i
    row.update(overrides)
    return row


def _write_sample_v2(path: Path) -> Path:
    t0 = datetime(2026, 12, 23, 9, 15, 0)
    rows = [
        _base_row(t0, "SPOT", "Nifty 50", ltp=25500.0),
        _base_row(t0 + timedelta(minutes=2), "SPOT", "Nifty 50", ltp=25510.0),
        _base_row(t0 + timedelta(minutes=3), "SPOT", "Nifty 50", ltp=99999.0, is_stale=True),
        _base_row(t0 + timedelta(minutes=5), "SPOT", "Nifty 50", ltp=25525.0),
        _base_row(t0 + timedelta(minutes=10), "SPOT", "Nifty 50", ltp=25505.0),
        _base_row(t0 + timedelta(minutes=15), "SPOT", "Nifty 50", ltp=25550.0),
        _base_row(
            t0,
            "OPTION",
            "NIFTY26DEC25500CE",
            volume=1000,
            open_interest=50000,
            bid_q1=100,
            ask_q1=100,
        ),
        _base_row(
            t0 + timedelta(minutes=1),
            "OPTION",
            "NIFTY26DEC25500CE",
            bid=100.2,
            ask=100.6,
            spread_pts=0.4,
            volume=1650,
            open_interest=51300,
            bid_q1=165,  # +65 bid size
            ask_q1=80,   # -20 ask size => positive OFI (+85)
        ),
        _base_row(
            t0 + timedelta(minutes=2),
            "OPTION",
            "NIFTY26DEC25500CE",
            is_stale=True,
            volume=99999,
        ),
    ]
    pl.DataFrame(rows).write_parquet(path)
    return path


def test_validate_rejects_legacy_or_wrong_version(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.parquet"
    pl.DataFrame(
        {"ltp": [100.0], "received_at_ist": [datetime(2026, 12, 23, 10, 0)]}
    ).write_parquet(legacy)
    with pytest.raises(KotakV2SchemaError, match="missing required"):
        validate_kotak_v2_schema(legacy)

    bad_ver = tmp_path / "bad_ver.parquet"
    pl.DataFrame(
        [_base_row(datetime(2026, 12, 23, 9, 15), "SPOT", "Nifty 50", schema_version="v1")]
    ).write_parquet(bad_ver)
    with pytest.raises(KotakV2SchemaError, match="unexpected values"):
        validate_kotak_v2_schema(bad_ver)


def test_kotak_v2_end_to_end_silver_pipeline(tmp_path: Path) -> None:
    src = _write_sample_v2(tmp_path / "ticks_v2.parquet")
    out_dir = tmp_path / "silver"

    spot = build_spot_5m_bars(src)
    assert spot.height == 4
    assert spot["spot_high"].max() == 25550.0  # stale 99999 excluded
    assert spot["session_time_bucket"][0] == 0.0
    assert spot["spot_return_15m"][-1] is not None

    opt = build_option_5m_features(src)
    assert opt.height == 1
    row = opt.to_dicts()[0]
    assert row["volume_delta"] == 650  # stale 99999 excluded
    assert row["oi_delta"] == 1300
    assert row["ofi_sum"] == 85.0
    assert row["iv_close"] == 0.11
    assert row["bid_p1"] > 0.0 and row["ask_p5"] > 0.0

    summary = build_daily_session_rv_and_atm_iv(spot, opt)
    assert summary.height == 1
    srow = summary.to_dicts()[0]
    assert srow["realized_var_daily"] > 0.0
    assert srow["atm_iv_median"] == 0.11
    assert srow["rv_to_atm_iv_ratio"] > 0.0

    out = process_kotak_v2_day(src, out_dir)
    assert out.spot_5m_path.exists()
    assert out.option_5m_path.exists()
    assert out.session_rv_atm_iv_path.exists()
    assert out.spot_5m_rows == 4
    assert out.option_5m_rows == 1


def test_kotak_v2_clips_post_1530_spot_and_quarantines_unconfirmed_spikes(
    tmp_path: Path,
) -> None:
    """Post-15:30 CM settlement sweeps and unconfirmed <15:30 flashes must not inflate Silver RV."""
    import polars as pl

    from ml.data_processing.kotak_v2 import (
        build_option_5m_features,
        quarantine_causal_spot_spikes,
    )

    base_src = _write_sample_v2(tmp_path / "base_v2.parquet")
    base_df = pl.read_parquet(base_src)
    base_day = base_df["received_at_ist"][0]

    spot_tpl = base_df.filter(pl.col("instrument_kind") == "SPOT").head(1)
    opt_tpl = base_df.filter(pl.col("instrument_kind") == "OPTION").head(1)
    ts_dtype = base_df.schema["received_at_ist"]

    def _clone_tick(
        tpl: pl.DataFrame,
        hh: int,
        mm: int,
        ss: int,
        ltp: float,
    ) -> pl.DataFrame:
        ts = base_day.replace(hour=hh, minute=mm, second=ss, microsecond=0)
        exprs: list[pl.Expr] = [
            pl.lit(ts).cast(ts_dtype).alias("received_at_ist"),
            pl.lit(ltp).cast(pl.Float64).alias("ltp"),
        ]
        if "stale_flag" in tpl.columns:
            exprs.append(pl.lit(False).alias("stale_flag"))
        if "is_stale" in tpl.columns:
            exprs.append(pl.lit(False).alias("is_stale"))
        if "minute_ist" in tpl.columns:
            exprs.append(
                pl.lit(ts.replace(second=0, microsecond=0))
                .cast(tpl.schema["minute_ist"])
                .alias("minute_ist")
            )
        if "received_at_ms" in tpl.columns:
            ms_dtype = tpl.schema["received_at_ms"]
            if ms_dtype.is_integer():
                base_ms = int(tpl["received_at_ms"][0])
                delta_ms = int((ts - tpl["received_at_ist"][0]).total_seconds() * 1000)
                exprs.append(pl.lit(base_ms + delta_ms).cast(ms_dtype).alias("received_at_ms"))
            else:
                exprs.append(pl.lit(ts).cast(ms_dtype).alias("received_at_ms"))
        return tpl.with_columns(exprs)

    spot_points = [
        # Bar 0 (09:15): clean baseline
        (9, 15, 0, 25000.0),
        (9, 15, 30, 25005.0),
        # Bar 1 (09:20): clean drift
        (9, 20, 0, 25010.0),
        (9, 20, 30, 25012.0),
        # Bar 2 (10:00): 2-tick unconfirmed >1% flash spike -> must be quarantined
        (10, 0, 0, 25015.0),
        (10, 0, 1, 25315.0),
        (10, 0, 2, 25318.0),
        (10, 0, 3, 25016.0),
        (10, 0, 30, 25018.0),
        # Bar 3 (10:05): 3 consecutive consistent ticks -> confirmed structural move
        (10, 5, 0, 25020.0),
        (10, 5, 5, 25420.0),
        (10, 5, 6, 25421.0),
        (10, 5, 7, 25422.0),
        (10, 5, 30, 25425.0),
        # Post-close CM settlement sweep (15:31) -> hard-clipped out
        (15, 31, 0, 25870.0),
        (15, 31, 1, 25871.0),
        (15, 31, 2, 25872.0),
        (15, 31, 3, 25873.0),
    ]
    rows = [_clone_tick(spot_tpl, h, m, s, p) for h, m, s, p in spot_points]
    # Keep option ticks both before and after 15:30 to confirm option ETL is untouched
    rows.append(_clone_tick(opt_tpl, 9, 15, 0, 120.0))
    rows.append(_clone_tick(opt_tpl, 15, 35, 0, 122.0))

    spike_src = tmp_path / "ticks_spike_v2.parquet"
    pl.concat(rows).write_parquet(spike_src)

    spot_bars = build_spot_5m_bars(spike_src)
    assert spot_bars.height == 4
    assert spot_bars["spot_high"][2] == 25018.0
    assert spot_bars["spot_high"][3] == 25425.0
    assert spot_bars["spot_high"].max() == 25425.0

    # Opt-in diagnostic flags allow seeing unclipped post-15:30 bar
    unclipped = build_spot_5m_bars(spike_src, include_post_1530_spot=True)
    assert unclipped.height == 5
    assert unclipped["spot_high"].max() == 25873.0

    # Direct causal quarantine count check on <15:30 spot ticks
    pre_close_spot = (
        pl.read_parquet(spike_src)
        .filter((pl.col("instrument_kind") == "SPOT") & (pl.col("received_at_ist").dt.hour() < 15))
    )
    filtered_spot, n_quarantined = quarantine_causal_spot_spikes(pre_close_spot)
    assert n_quarantined == 2
    assert filtered_spot["ltp"].max() == 25425.0

    opt_bars = build_option_5m_features(spike_src)
    assert opt_bars.height == 2

    out = process_kotak_v2_day(spike_src, tmp_path / "silver_spike")
    assert out.spot_5m_rows == 4
    assert out.option_5m_rows == 2
    rv_clean = pl.read_parquet(out.session_rv_atm_iv_path)
    assert rv_clean.height == 1
    assert out.spot_5m_path.exists()


def test_causal_guard_resets_median_window_after_confirmation_and_aligns_closing_windows(
    tmp_path: Path,
) -> None:
    """Confirming >=3 jump ticks must flush stale pre-jump median ticks (zero #4 flapping)."""
    from ml.data_processing.kotak_v2 import CausalSpotSpikeGuard

    guard = CausalSpotSpikeGuard()
    # Populate 20 dense ticks in the 30s window before the jump (like real L8 tick rate).
    for i in range(20):
        accepted = guard.step(float(i) * 0.5, 25000.0, 25000.0)
        assert accepted == [25000.0]

    # +1.6% regime jump confirmed by 3 consecutive consistent ticks -> flushes stale baseline.
    assert guard.step(10.0, 25400.0, 25400.0) == []
    assert guard.step(10.5, 25401.0, 25401.0) == []
    assert guard.step(11.0, 25402.0, 25402.0) == [25400.0, 25401.0, 25402.0]

    # Tick #4-#6 at the new level must NOT flap back into pending against pre-jump 25000 ticks.
    assert guard.step(11.5, 25403.0, 25403.0) == [25403.0]
    assert guard.step(12.0, 25404.0, 25404.0) == [25404.0]
    assert guard.step(12.5, 25405.0, 25405.0) == [25405.0]
    assert guard.quarantined_count == 0

    # Option bars clip stray >=15:45:00 ticks; summary ATM IV aligns strictly with <15:30 spot.
    rows = [
        _base_row(datetime(2026, 12, 31, 9, 15, 0), "SPOT", "Nifty 50", ltp=25500.0),
        _base_row(datetime(2026, 12, 31, 9, 20, 0), "SPOT", "Nifty 50", ltp=25510.0),
        _base_row(datetime(2026, 12, 31, 9, 15, 1), "OPTION", "NIFTY27JAN25500CE", iv=0.11),
        _base_row(datetime(2026, 12, 31, 15, 35, 0), "OPTION", "NIFTY27JAN25500CE", iv=0.33),
        _base_row(datetime(2026, 12, 31, 15, 45, 1), "OPTION", "NIFTY27JAN25500CE", iv=0.44),
    ]
    src = tmp_path / "ticks_close_align_v2.parquet"
    pl.DataFrame(rows).write_parquet(src)

    spot = build_spot_5m_bars(src)
    opt_all = build_option_5m_features(src)
    opt_cm = build_option_5m_features(src, continuous_cm_only=True)
    assert opt_all.height == 2
    assert opt_cm.height == 1

    summary = build_daily_session_rv_and_atm_iv(spot, opt_all)
    assert summary["atm_iv_median"][0] == pytest.approx(0.11)


def test_load_clean_silver_daily_rv_excludes_partial_and_qa_fail_days(tmp_path: Path) -> None:
    """Partial (<70 bar) or QA-FAIL sessions must be excluded from Silver daily RV."""
    import json

    from ml.data_processing import load_clean_silver_daily_rv

    silver_root = tmp_path / "silver"
    bronze_root = tmp_path / "bronze"
    schema = {
        "trade_date": pl.Date(),
        "expiry_date": pl.Date(),
        "spot_bars": pl.Int64(),
        "realized_var_daily": pl.Float64(),
        "realized_vol_ann": pl.Float64(),
        "atm_iv_median": pl.Float64(),
        "india_vix_median": pl.Float64(),
        "rv_to_atm_iv_ratio": pl.Float64(),
    }

    days = [
        ("2026-12-23", date(2026, 12, 23), 32, 1.14e-5, 0.0536, "FAIL"),  # half-day + FAIL
        ("2026-12-24", date(2026, 12, 24), 75, 2.23e-5, 0.0750, "PASS"),  # full + PASS
        ("2026-12-28", date(2026, 12, 28), 75, 3.21e-5, 0.0900, "FAIL"),  # full + FAIL
        ("2026-12-29", date(2026, 12, 29), 30, 1.00e-5, 0.0500, "PASS"),  # partial <70 + PASS
    ]
    for d_str, d_val, n_bars, rv, rv_ann, qa_status in days:
        s_dir = silver_root / f"date={d_str}"
        b_dir = bronze_root / f"date={d_str}"
        s_dir.mkdir(parents=True)
        b_dir.mkdir(parents=True)
        pl.DataFrame(
            [
                {
                    "trade_date": d_val,
                    "expiry_date": date(2026, 12, 29),
                    "spot_bars": n_bars,
                    "realized_var_daily": rv,
                    "realized_vol_ann": rv_ann,
                    "atm_iv_median": 0.12,
                    "india_vix_median": 13.1,
                    "rv_to_atm_iv_ratio": 0.70,
                }
            ],
            schema=schema,
        ).write_parquet(s_dir / "session_rv_atm_iv.parquet")
        (b_dir / "quality_report.json").write_text(
            json.dumps({"status": qa_status}),
            encoding="utf-8",
        )

    strict_df = load_clean_silver_daily_rv(
        silver_root, bronze_root=bronze_root, require_quality_pass=True
    )
    assert strict_df["trade_date"].to_list() == [date(2026, 12, 24)]

    no_qa_df = load_clean_silver_daily_rv(
        silver_root, bronze_root=bronze_root, require_quality_pass=False
    )
    assert no_qa_df["trade_date"].to_list() == [date(2026, 12, 24), date(2026, 12, 28)]



