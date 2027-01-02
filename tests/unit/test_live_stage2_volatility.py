"""Stage 2 tests: causal intraday volatility, term slope, vol regime, har_rv_h1 gate, SSE."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.auth import LiveAuthConfig
from backend.paper.intraday.vol_filter import HarRvH1Params, predict_har_rv_h1_ann
from backend.paper.live_tailer import LivePartsTailer, LiveTailerConfig
from ml.data_processing.live_volatility import (
    build_live_volatility_snapshot,
    classify_vol_regime,
    load_har_rv_h1_artifact,
)


def _write_part(parts_dir: Path, name: str, rows: list[dict[str, object]]) -> None:
    parts_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(parts_dir / name)


def _opt(
    ts: datetime,
    sym: str,
    expiry: date,
    strike: float,
    opt_type: str,
    iv: float,
) -> dict[str, object]:
    return {
        "schema_version": "v2",
        "received_at_ist": ts,
        "received_epoch_ms": int(ts.timestamp() * 1000),
        "is_stale": False,
        "instrument_kind": "OPTION",
        "trading_symbol": sym,
        "expiry_date": expiry,
        "strike_price": strike,
        "option_type": opt_type,
        "ltp": 120.0,
        "bid": 119.8,
        "ask": 120.2,
        "spread_pts": 0.4,
        "full_spread_bps": 33.3,
        "spot_at_tick": 25500.0,
        "forward_price": 25540.0,
        "basis_pts": 40.0,
        "india_vix_at_tick": 13.5,
        "volume": 1000,
        "open_interest": 50000,
        "iv": iv,
        "delta": 0.5 if opt_type == "CE" else -0.5,
        "gamma": 0.001,
        "vega": 10.0,
        "theta_per_day": -11.0,
        "greeks_status": "OK",
    }


def _spot(ts: datetime, ltp: float) -> dict[str, object]:
    return {
        "schema_version": "v2",
        "received_at_ist": ts,
        "received_epoch_ms": int(ts.timestamp() * 1000),
        "is_stale": False,
        "instrument_kind": "SPOT",
        "trading_symbol": "Nifty 50",
        "expiry_date": None,
        "strike_price": None,
        "option_type": None,
        "ltp": ltp,
        "bid": 0.0,
        "ask": 0.0,
        "spread_pts": 0.0,
        "full_spread_bps": None,
        "spot_at_tick": ltp,
        "forward_price": 25540.0,
        "basis_pts": None,
        "india_vix_at_tick": 13.5,
        "volume": 0,
        "open_interest": 0,
        "iv": None,
        "delta": None,
        "gamma": None,
        "vega": None,
        "theta_per_day": None,
        "greeks_status": "not_option",
    }


def test_volatility_no_model_fails_closed_and_computes_term_slope() -> None:
    artifact, reason = load_har_rv_h1_artifact(None)
    assert artifact is None
    assert reason == "no_model"

    snap = build_live_volatility_snapshot(
        updated_at_ist="2026-12-24T09:30:06",
        trade_date="2026-12-24",
        closed_spot_bars=[
            {"close": 25500.0},
            {"close": 25525.0},
            {"close": 25510.0},
        ],
        options_snapshot=[
            {
                "expiry_date": "2026-12-29",
                "strike_price": 25500.0,
                "option_type": "CE",
                "iv": 0.14,
            },
            {
                "expiry_date": "2026-12-29",
                "strike_price": 25500.0,
                "option_type": "PE",
                "iv": 0.16,
            },
            {
                "expiry_date": "2027-01-05",
                "strike_price": 25500.0,
                "option_type": "CE",
                "iv": 0.18,
            },
        ],
        spot_ltp=25510.0,
        india_vix_level=14.2,
        basis_pts=38.0,
        artifact=artifact,
        artifact_reason=reason,
    )
    assert snap["model_status"] == "no_model"
    assert snap["har_rv_h1_forecast_ann"] is None
    assert snap["cheapness_allow_entry"] is None
    assert snap["cheapness_reason"] == "no_model"
    assert snap["atm_iv_mid"] == 0.15
    assert snap["iv_term_slope"] == 0.03
    assert snap["vol_regime"] == "NORMAL_VOL"
    assert snap["vol_regime_source"] == "atm_iv_mid"
    assert snap["hmm_status"] == "disabled_pending_positive_oos_ev"
    assert snap["realized_vol_intraday_pace_ann"] > 0.0

    assert classify_vol_regime(atm_iv_mid=0.09, india_vix_level=15.0) == ("LOW_VOL", "atm_iv_mid")
    assert classify_vol_regime(atm_iv_mid=None, india_vix_level=24.0) == ("HIGH_VOL", "india_vix")
    assert classify_vol_regime(atm_iv_mid=None, india_vix_level=None) == ("UNKNOWN", None)


def test_volatility_artifact_matches_vol_filter_in_shadow_mode(tmp_path: Path) -> None:
    recent_rv = [0.00010 + 0.00001 * (i % 4) for i in range(22)]
    model_file = tmp_path / "metrics.json"
    model_file.write_text(
        json.dumps(
            {
                "model": "har_rv_h1",
                "last_oos_date": "2026-12-22",
                "final_params": {
                    "intercept": 0.00002,
                    "beta_daily": 0.35,
                    "beta_weekly": 0.30,
                    "beta_monthly": 0.20,
                    "n_obs": 979,
                },
                "recent_daily_rv": recent_rv,
            }
        ),
        encoding="utf-8",
    )
    artifact, reason = load_har_rv_h1_artifact(model_file)
    assert artifact is not None and reason == "ok"
    assert artifact.mode == "shadow"
    assert artifact.model_version.startswith("har_rv_h1_")

    expected_fc = predict_har_rv_h1_ann(
        HarRvH1Params(
            intercept=0.00002,
            beta_daily=0.35,
            beta_weekly=0.30,
            beta_monthly=0.20,
            n_obs=979,
        ),
        recent_rv,
    )
    snap = build_live_volatility_snapshot(
        updated_at_ist="2026-12-24T09:30:06",
        trade_date="2026-12-24",
        closed_spot_bars=[{"close": 25500.0}],
        options_snapshot=[
            {
                "expiry_date": "2026-12-29",
                "strike_price": 25500.0,
                "option_type": "CE",
                "iv": 0.12,
            }
        ],
        spot_ltp=25500.0,
        india_vix_level=13.0,
        artifact=artifact,
        artifact_reason=reason,
    )
    assert snap["model_status"] == "shadow"
    assert snap["realized_vol_intraday_pace_ann"] is None
    assert snap["realized_vol_reason"] == "insufficient_closed_bars"
    assert abs(snap["har_rv_h1_forecast_ann"] - expected_fc) < 1e-6
    assert snap["cheapness_allow_entry"] is True
    assert snap["cheapness_reason"] == "vol_cheap_pass"

    # Corrupt artifact fails closed to no_model
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"model": "unknown"}', encoding="utf-8")
    bad_art, bad_reason = load_har_rv_h1_artifact(bad_file)
    assert bad_art is None and bad_reason == "invalid_model_type"


def test_tailer_writes_live_volatility_and_api_auth_sse(tmp_path: Path) -> None:
    cfg = LiveTailerConfig(
        collector_data_dir=tmp_path / "collector_data",
        live_state_dir=tmp_path / "live_state",
        bar_close_grace_seconds=5.0,
    )
    day = date(2026, 12, 24)
    parts_dir = cfg.day_dir(day) / "parts"
    _write_part(
        parts_dir,
        "part-0001.parquet",
        [
            _spot(datetime(2026, 12, 24, 9, 15, 10), 25500.0),
            _spot(datetime(2026, 12, 24, 9, 20, 10), 25525.0),
            _spot(datetime(2026, 12, 24, 9, 25, 10), 25540.0),
            _opt(
                datetime(2026, 12, 24, 9, 25, 10),
                "NIFTY26DEC25550CE",
                date(2026, 12, 29),
                25550.0,
                "CE",
                0.15,
            ),
        ],
    )
    tailer = LivePartsTailer(cfg)
    tailer.poll_once(now_ist=datetime(2026, 12, 24, 9, 25, 12))
    assert cfg.volatility_path.exists()

    app = create_app(
        live_state_dir=cfg.live_state_dir,
        auth_config=LiveAuthConfig(token="vol-secret", cookie_secure=False),
    )
    client = TestClient(app)
    assert client.get("/live/volatility").status_code == 401
    assert client.get("/live/regimes").status_code == 401

    assert client.post("/auth/login", json={"token": "vol-secret"}).status_code == 200
    vol = client.get("/live/volatility").json()
    assert vol["closed_bars_count"] == 2
    assert vol["atm_iv_mid"] == 0.15
    assert vol["model_status"] == "no_model"
    assert vol["har_rv_h1_forecast_ann"] is None

    reg = client.get("/live/regimes").json()
    assert reg["vol_regime"] == "NORMAL_VOL"
    assert reg["hmm_status"] == "disabled_pending_positive_oos_ev"

    sse = client.get("/live/stream?interval_seconds=1&max_events=1")
    assert sse.status_code == 200
    assert "event: volatility" in sse.text


def test_stage1_log_har_rv_bundle_is_display_only_no_gating(tmp_path: Path) -> None:
    import math

    bundle_dir = tmp_path / "har_rv_5m_log_h1__1.0.0__abc123"
    bundle_dir.mkdir(parents=True)
    recent_rv = [0.00006 + 0.000005 * (i % 5) for i in range(22)]
    intercept = -2.55
    coefs = [0.30, 0.23, 0.22]
    resid_var = 0.48
    (bundle_dir / "model.json").write_text(
        json.dumps(
            {
                "model_id": "har_rv_5m_log_h1__1.0.0__abc123",
                "model_name": "har_rv_5m_log_h1",
                "last_feature_date": "2026-12-22",
                "n_final_train_obs": 1205,
                "log_space_intercept": intercept,
                "log_space_coefficients": coefs,
                "residual_variance_log_space": resid_var,
                "recent_daily_total_rv": recent_rv,
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "metrics.json").write_text(
        json.dumps({"models": {"har_rv_log_jensen": {"qlike_var": 0.331667}}}),
        encoding="utf-8",
    )

    art, reason = load_har_rv_h1_artifact(bundle_dir / "model.json")
    assert art is not None and reason == "ok"
    assert art.display_only is True
    assert art.mode == "display_only"
    assert art.is_log_space is True
    assert art.qlike_var == 0.331667

    rv_d = recent_rv[-1]
    rv_w = sum(recent_rv[-5:]) / 5.0
    rv_m = sum(recent_rv) / 22.0
    pred_log = (
        intercept
        + coefs[0] * math.log(rv_d)
        + coefs[1] * math.log(rv_w)
        + coefs[2] * math.log(rv_m)
    )
    expected_ann = round(math.sqrt(math.exp(pred_log + 0.5 * resid_var) * 252.0), 6)

    snap = build_live_volatility_snapshot(
        updated_at_ist="2026-12-24T10:00:05",
        trade_date="2026-12-24",
        closed_spot_bars=[{"close": 25500.0}, {"close": 25510.0}],
        options_snapshot=[
            {
                "expiry_date": "2026-12-29",
                "strike_price": 25500.0,
                "option_type": "CE",
                "iv": 0.14,
            }
        ],
        spot_ltp=25510.0,
        india_vix_level=13.5,
        artifact=art,
        artifact_reason=reason,
    )
    assert snap["model_status"] == "display_only"
    assert snap["har_rv_display_only"] is True
    assert snap["har_rv_model_id"] == "har_rv_5m_log_h1__1.0.0__abc123"
    assert snap["har_rv_qlike_var"] == 0.331667
    assert snap["har_rv_h1_forecast_ann"] == expected_ann
    assert snap["har_rv_h1_forecast_source"] == "stage1_log_space_jensen"
    # Display only: MUST NEVER gate entries
    assert snap["cheapness_allow_entry"] is None
    assert snap["cheapness_reason"] == "display_only"


def test_tailer_clips_post_1530_spot_and_quarantines_unconfirmed_spikes(
    tmp_path: Path,
) -> None:
    """Live tailer must reject >=15:30 CM settlement sweeps and unconfirmed <15:30 spikes."""
    import json
    from datetime import date, datetime

    import polars as pl

    from backend.paper.live_tailer import LivePartsTailer, LiveTailerConfig

    def _row(ts: datetime, kind: str, sym: str, ltp: float) -> dict[str, object]:
        return {
            "schema_version": "v2",
            "received_at_ist": ts,
            "received_epoch_ms": int(ts.timestamp() * 1000),
            "is_stale": False,
            "instrument_kind": kind,
            "trading_symbol": sym,
            "expiry_date": None if kind != "OPTION" else date(2026, 12, 29),
            "strike_price": 25000.0 if kind == "OPTION" else None,
            "option_type": "CE" if kind == "OPTION" else None,
            "ltp": ltp,
            "bid": ltp - 0.1 if kind == "OPTION" else 0.0,
            "ask": ltp + 0.1 if kind == "OPTION" else 0.0,
            "spread_pts": 0.2 if kind == "OPTION" else 0.0,
            "full_spread_bps": None,
            "spot_at_tick": 25010.0,
            "forward_price": 25050.0,
            "basis_pts": None,
            "india_vix_at_tick": 13.0,
            "volume": 1000,
            "open_interest": 50000,
            "iv": 0.12 if kind == "OPTION" else None,
            "delta": 0.5 if kind == "OPTION" else None,
            "gamma": 0.001 if kind == "OPTION" else None,
            "vega": 10.0 if kind == "OPTION" else None,
            "theta_per_day": -11.0 if kind == "OPTION" else None,
            "greeks_status": "OK" if kind == "OPTION" else "not_option",
        }

    clean_rows = [
        _row(datetime(2026, 12, 24, 9, 15, 0), "SPOT", "Nifty 50", 25000.0),
        _row(datetime(2026, 12, 24, 9, 15, 30), "SPOT", "Nifty 50", 25005.0),
        _row(datetime(2026, 12, 24, 9, 16, 0), "OPTION", "NIFTY26DEC25000CE", 120.0),
        _row(datetime(2026, 12, 24, 9, 20, 0), "SPOT", "Nifty 50", 25010.0),
        _row(datetime(2026, 12, 24, 10, 0, 0), "SPOT", "Nifty 50", 25015.0),
        _row(datetime(2026, 12, 24, 10, 0, 3), "SPOT", "Nifty 50", 25016.0),
        _row(datetime(2026, 12, 24, 10, 0, 30), "SPOT", "Nifty 50", 25018.0),
        _row(datetime(2026, 12, 24, 15, 25, 0), "SPOT", "Nifty 50", 25020.0),
    ]
    spiky_rows = [
        *clean_rows,
        # Unconfirmed 2-tick flash spike inside 10:00 bar (>1% & <2s) -> must be quarantined
        _row(datetime(2026, 12, 24, 10, 0, 1), "SPOT", "Nifty 50", 25315.0),
        _row(datetime(2026, 12, 24, 10, 0, 2), "SPOT", "Nifty 50", 25318.0),
        # Post-close CM settlement sweep >= 15:30:00 -> must be hard-clipped
        _row(datetime(2026, 12, 24, 15, 31, 0), "SPOT", "Nifty 50", 25870.0),
        _row(datetime(2026, 12, 24, 15, 31, 1), "SPOT", "Nifty 50", 25871.0),
        _row(datetime(2026, 12, 24, 15, 31, 2), "SPOT", "Nifty 50", 25872.0),
        _row(datetime(2026, 12, 24, 15, 31, 3), "SPOT", "Nifty 50", 25873.0),
    ]

    def _run(
        name: str,
        rows: list[dict[str, object]],
    ) -> tuple[dict[str, object], dict[str, object]]:
        cfg = LiveTailerConfig(
            collector_data_dir=tmp_path / name / "collector",
            live_state_dir=tmp_path / name / "state",
            bar_close_grace_seconds=5.0,
        )
        parts_dir = cfg.day_dir(date(2026, 12, 24)) / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        sorted_rows = sorted(rows, key=lambda r: r["received_at_ist"])  # type: ignore[arg-type,return-value]
        pl.DataFrame(sorted_rows).write_parquet(parts_dir / "part-0001.parquet")
        tailer = LivePartsTailer(cfg)
        _, market = tailer.poll_once(now_ist=datetime(2026, 12, 24, 15, 32, 0))
        vol = json.loads((cfg.live_state_dir / "live_volatility.json").read_text(encoding="utf-8"))
        return market, vol

    m_clean, vol_clean = _run("clean", clean_rows)
    m_spiky, vol_spiky = _run("spiky", spiky_rows)

    assert m_spiky["spot"]["ltp"] == 25020.0  # type: ignore[index]
    assert m_spiky["closed_spot_5m"] == m_clean["closed_spot_5m"]
    for key in set(vol_clean) | set(vol_spiky):
        if "updated" not in key and "timestamp" not in key:
            assert vol_spiky[key] == vol_clean[key], f"Mismatch on live_volatility field {key}"


def test_tailer_resets_spot_spike_guard_across_ist_date_rollover_overnight_gap(
    tmp_path: Path,
) -> None:
    """Overnight >1% gap on a persistent LivePartsTailer must accept 09:15 tick #1 immediately."""
    cfg = LiveTailerConfig(
        collector_data_dir=tmp_path / "collector",
        live_state_dir=tmp_path / "state",
        bar_close_grace_seconds=5.0,
    )
    day1 = date(2026, 12, 23)
    day2 = date(2026, 12, 24)
    _write_part(
        cfg.day_dir(day1) / "parts",
        "part-0001.parquet",
        [_spot(datetime(2026, 12, 23, 15, 29, 59), 25000.0)],
    )
    tailer = LivePartsTailer(cfg)
    _, m1 = tailer.poll_once(now_ist=datetime(2026, 12, 23, 15, 30, 5))
    assert m1["spot"]["ltp"] == 25000.0
    assert "2026-12-23" in tailer._spot_guards

    # Roll over on the SAME tailer instance with a +2.0% single opening tick on day 2.
    _write_part(
        cfg.day_dir(day2) / "parts",
        "part-0001.parquet",
        [_spot(datetime(2026, 12, 24, 9, 15, 0), 25500.0)],
    )
    _, m2 = tailer.poll_once(now_ist=datetime(2026, 12, 24, 9, 15, 2))
    assert m2["spot"]["ltp"] == 25500.0
    assert list(tailer._spot_guards.keys()) == ["2026-12-24"]



