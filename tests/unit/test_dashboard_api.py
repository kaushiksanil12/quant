"""Unit and API tests for the strictly read-only dashboard_api package (Pass A)."""

from __future__ import annotations

import ast
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from dashboard_api.app import create_app
from dashboard_api.downsampling import downsample_rows_minmax
from dashboard_api.fixtures import generate_all_fixtures
from dashboard_api.schemas import (
    FOOTER_DISCLAIMER,
    MODEL_ROLE_LABEL,
    PLACEHOLDER_COST_BANNER,
    SYNTHETIC_BANNER,
)

_ROOT = Path(__file__).resolve().parent.parent.parent
_PKG_DIR = _ROOT / "dashboard_api"
_FORBIDDEN_SIBLING_IMPORTS = {
    "adapters_kotak",
    "data_loading",
    "data_processing",
    "models",
    "backtest",
    "spreads",
    "paper_runner",
    "pipelines",
    "scripts",
}


def test_dashboard_api_is_isolated_and_get_only() -> None:
    """Enforce zero cross-service imports (except contracts/) and strictly GET endpoints."""
    py_files = sorted(_PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 8
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in _FORBIDDEN_SIBLING_IMPORTS, (
                        f"{py_path} imports forbidden package {top!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                assert top not in _FORBIDDEN_SIBLING_IMPORTS, (
                    f"{py_path} imports forbidden package {top!r}"
                )

    app = create_app()
    for route in app.routes:
        if isinstance(route, APIRoute):
            methods = (route.methods or set()) - {"HEAD", "OPTIONS"}
            assert methods == {"GET"}, (
                f"Route {route.path!r} exposes non-GET method(s): {sorted(methods)}"
            )


def _write_temp_runs_yaml(tmp_path: Path, fixtures_root: Path) -> Path:
    cfg_path = tmp_path / "runs.yaml"

    def _p(sub: str, filename: str | None = None) -> str:
        target = fixtures_root / sub if filename is None else fixtures_root / sub / filename
        return target.as_posix()

    cfg_text = "\n".join(
        [
            'schema_version: "1.0.0"',
            'default_run_id: "standard"',
            "runs:",
            '  - id: "standard"',
            '    name: "Standard Fixture"',
            '    kind: "backtest"',
            f'    folder: "{_p("standard_run")}"',
            f'    forecasts_dir: "{_p("standard_run")}"',
            f'    features_path: "{_p("standard_run", "daily_features.parquet")}"',
            f'    quality_path: "{_p("standard_run", "daily_quality_report.parquet")}"',
            '    costs_yaml_path: "configs/domain/costs.yaml"',
            "    is_synthetic: true",
            '    holdout_start: "2025-02-01"',
            '    holdout_end: "2025-03-31"',
            '  - id: "empty"',
            '    name: "Empty Trades Fixture"',
            '    kind: "backtest"',
            f'    folder: "{_p("empty_trades_run")}"',
            f'    forecasts_dir: "{_p("empty_trades_run")}"',
            f'    features_path: "{_p("empty_trades_run", "daily_features.parquet")}"',
            f'    quality_path: "{_p("empty_trades_run", "daily_quality_report.parquet")}"',
            '    costs_yaml_path: "configs/domain/costs.yaml"',
            "    is_synthetic: true",
            '  - id: "single"',
            '    name: "Single Trade Fixture"',
            '    kind: "backtest"',
            f'    folder: "{_p("single_trade_run")}"',
            f'    forecasts_dir: "{_p("single_trade_run")}"',
            f'    features_path: "{_p("single_trade_run", "daily_features.parquet")}"',
            f'    quality_path: "{_p("single_trade_run", "daily_quality_report.parquet")}"',
            '    costs_yaml_path: "configs/domain/costs.yaml"',
            "    is_synthetic: true",
            '  - id: "minimal"',
            '    name: "Missing Optional Fixture"',
            '    kind: "backtest"',
            f'    folder: "{_p("missing_optional_run")}"',
            "    costs_yaml_path: null",
            "    is_synthetic: true",
            '  - id: "paper"',
            '    name: "Paper Fixture"',
            '    kind: "paper"',
            f'    folder: "{_p("paper_run")}"',
            f'    forecasts_dir: "{_p("paper_run")}"',
            f'    features_path: "{_p("paper_run", "daily_features.parquet")}"',
            f'    quality_path: "{_p("paper_run", "daily_quality_report.parquet")}"',
            '    costs_yaml_path: "configs/domain/costs.yaml"',
            "    is_synthetic: true",
        ]
    )
    cfg_path.write_text(cfg_text, encoding="utf-8")
    return cfg_path


def test_fixtures_endpoints_banners_empty_single_minimal_and_paper(tmp_path: Path) -> None:
    """Exercise all endpoints across standard, empty, single, minimal, and paper fixtures."""
    fx_root = tmp_path / "fx"
    generate_all_fixtures(fx_root)
    cfg_path = _write_temp_runs_yaml(tmp_path, fx_root)
    client = TestClient(create_app(config_path=cfg_path))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["read_only"] is True
    assert health.json()["disclaimer"] == FOOTER_DISCLAIMER

    runs = client.get("/runs").json()["runs"]
    assert {r["id"] for r in runs} == {"standard", "empty", "single", "minimal", "paper"}

    # Standard run: honesty banners, sample-size warning, trade inspector, attribution, grid
    summary = client.get("/runs/standard/summary")
    assert summary.status_code == 200
    s_json = summary.json()
    banner_msgs = [b["message"] for b in s_json["banners"]]
    assert SYNTHETIC_BANNER in banner_msgs
    assert PLACEHOLDER_COST_BANNER in banner_msgs
    assert s_json["sample_size"]["num_trades"] == 5
    assert s_json["sample_size"]["low_sample_warning"] is True
    assert s_json["model_role_label"] == MODEL_ROLE_LABEL
    assert len(s_json["bootstrap_cis"]) == 2
    assert len(s_json["dsr_table"]) >= 4

    eq = client.get("/runs/standard/equity").json()
    assert eq["available"] is True
    assert eq["total_points"] == 180
    assert any(ev["exit_reason"] == "MARGIN_SHORTFALL" for ev in eq["margin_shortfall_events"])
    assert eq["daily_pnl_stats"]["count"] == 180

    trades = client.get("/runs/standard/trades").json()
    assert trades["total_trades"] == 5
    first_trade = trades["trades"][0]
    assert first_trade["entry_signal_date"] < first_trade["entry_date"]

    detail = client.get(f"/runs/standard/trades/{first_trade['position_id']}").json()
    assert detail["timeline_source"] == "open_position_id"
    assert len(detail["legs_and_hedges"]) == 5
    assert len(detail["signal_vs_fill"]) == 5
    assert len(detail["greek_attribution"]) == 8
    assert detail["cost_totals"]["total_charges_inr"] > 0

    feats = client.get("/runs/standard/features?cols=atm_iv,skew,basis,PCR,fut_oi_buildup_regime")
    assert feats.status_code == 200
    f_json = feats.json()
    assert f_json["available"] is True
    assert f_json["resolved_columns"]["skew"] == "cm_30d_skew_25d"
    assert f_json["resolved_columns"]["basis"] == "near_fut_basis_pct"
    assert f_json["resolved_columns"]["PCR"] == "pcr_oi"
    assert "skew" in f_json["rows"][0]

    bad_col = client.get("/runs/standard/features?cols=does_not_exist")
    assert bad_col.status_code == 400
    assert bad_col.json()["error"] == "invalid_query"

    fc = client.get("/runs/standard/forecasts").json()
    assert fc["available"] is True
    assert "date MADE" in fc["date_semantics"]
    assert len(fc["folds"]) >= 3
    assert fc["points"][0]["forecast_error"] is not None
    assert fc["points"][0]["forecast_minus_realized"] == pytest.approx(
        -fc["points"][0]["forecast_error"]
    )
    assert fc["points"][0]["outcome_known_date"] is not None
    assert fc["points"][0]["outcome_known_date"] > fc["points"][0]["date"]
    assert fc["label_horizon_days"] == 21
    assert fc["purge_days"] == 21
    assert fc["embargo_days"] == 21
    assert {m["model_name"] for m in fc["walk_forward_metrics"]} == {
        "har_rv",
        "ewma_rv",
        "naive_last_rv",
    }

    fills = client.get("/runs/standard/fills").json()
    assert fills["available"] is True
    assert fills["total_fills"] == 25
    hedge_fills = client.get("/runs/standard/fills?trade_tag=HEDGE_REBAL").json()
    assert hedge_fills["total_fills"] == 5

    q = client.get("/runs/standard/quality").json()
    assert q["available"] is True
    assert q["summary"]["total_days"] == 180
    assert q["summary"]["failed_days"] > 0

    assert client.get("/runs/standard/stress").json()["available"] is True
    assert len(client.get("/runs/standard/cost-sensitivity").json()["rows"]) == 3
    assert client.get("/runs/standard/rejected-orders").json()["total_rejected"] == 1
    assert len(client.get("/runs/standard/attribution").json()["yearly"]) >= 1
    pgrid = client.get("/runs/standard/parameter-grid").json()
    assert pgrid["is_in_sample"] is True
    assert "IN-SAMPLE" in pgrid["in_sample_label"]

    # Path traversal blocked on reports endpoint
    assert client.get("/runs/standard/reports").json()["reports"] == ["summary_report.md"]
    assert client.get("/runs/standard/reports/summary_report.md").status_code == 200
    assert client.get("/runs/standard/reports/..%2F..%2Fpyproject.toml").status_code == 404

    # Empty trades fixture
    empty_trades = client.get("/runs/empty/trades").json()
    assert empty_trades["total_trades"] == 0
    assert empty_trades["trades"] == []
    assert client.get("/runs/empty/summary").json()["sample_size"]["low_sample_warning"] is True

    # Single trade fixture
    single_trades = client.get("/runs/single/trades").json()
    assert single_trades["total_trades"] == 1
    single_id = single_trades["trades"][0]["position_id"]
    assert client.get(f"/runs/single/trades/{single_id}").status_code == 200

    # Minimal missing-optional fixture
    min_summary = client.get("/runs/minimal/summary").json()
    assert "option_mtm_inr" in min_summary["missing_optional_columns"]["equity_curve"]
    min_detail = client.get("/runs/minimal/trades/MIN-0001").json()
    assert min_detail["timeline_source"] == "date_range_fallback"
    assert client.get("/runs/minimal/features").json()["available"] is False
    assert client.get("/runs/minimal/forecasts").json()["available"] is False
    assert client.get("/runs/minimal/quality").json()["available"] is False
    assert client.get("/runs/minimal/stress").json()["available"] is False
    assert client.get("/runs/minimal/cost-sensitivity").json()["available"] is False
    assert client.get("/runs/minimal/rejected-orders").json()["available"] is False

    # Paper fixture
    paper_summary = client.get("/runs/paper/summary").json()
    assert any(b["code"] == "PAPER_RUN" for b in paper_summary["banners"])
    paper_trades = client.get("/runs/paper/trades").json()
    assert paper_trades["is_paper"] is True
    assert paper_trades["trades"][0]["period_tag"] == "paper"

    # Unknown run/trade -> 404
    assert client.get("/runs/unknown_xyz/summary").status_code == 404
    assert client.get("/runs/standard/trades/NO_SUCH_TRADE").status_code == 404


def test_schema_validation_rejects_missing_required_columns(tmp_path: Path) -> None:
    """API fails loudly with structured 500 error when required Parquet columns are missing."""
    bad_dir = tmp_path / "bad_run"
    bad_dir.mkdir(parents=True)
    # Missing required 'equity_net_inr'
    pl.DataFrame(
        [
            {
                "trade_date": date(2025, 1, 2),
                "underlying_spot": 24000.0,
                "cash_inr": 2500000.0,
            }
        ]
    ).write_parquet(bad_dir / "equity_curve.parquet")
    # Missing required 'entry_signal_date'
    pl.DataFrame(
        [
            {
                "position_id": "BAD-1",
                "structure_type": "SHORT_STRADDLE",
                "entry_date": date(2025, 1, 2),
                "exit_date": date(2025, 1, 5),
                "exit_reason": "EXIT_DTE",
                "net_pnl_inr": 100.0,
                "is_closed": True,
            }
        ]
    ).write_parquet(bad_dir / "trade_log.parquet")

    cfg_path = tmp_path / "bad_runs.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                'schema_version: "1.0.0"',
                "runs:",
                '  - id: "bad"',
                '    name: "Bad Schema Run"',
                f'    folder: "{bad_dir.as_posix()}"',
                "    is_synthetic: true",
            ]
        ),
        encoding="utf-8",
    )
    client = TestClient(create_app(config_path=cfg_path))

    eq_resp = client.get("/runs/bad/equity")
    assert eq_resp.status_code == 500
    eq_body = eq_resp.json()
    assert eq_body["error"] == "schema_mismatch"
    assert "equity_net_inr" in eq_body["details"]["missing_columns"]

    tr_resp = client.get("/runs/bad/trades")
    assert tr_resp.status_code == 500
    tr_body = tr_resp.json()
    assert tr_body["error"] == "schema_mismatch"
    assert "entry_signal_date" in tr_body["details"]["missing_columns"]


def test_downsampling_preserves_minmax_and_endpoints_on_100k_points() -> None:
    """Downsampling keeps exact first, last, global min, global max, order, and budget."""
    n = 100_000
    rng = np.random.default_rng(7)
    vals_a = rng.normal(0.0, 1.0, size=n)
    vals_b = rng.normal(100.0, 5.0, size=n)
    # Inject sharp isolated extrema far from endpoints
    vals_a[12_345] = -999.25
    vals_a[78_901] = 1234.5
    vals_b[33_333] = -50.0
    vals_b[88_888] = 555.0

    rows = [{"i": i, "a": float(vals_a[i]), "b": float(vals_b[i])} for i in range(n)]
    t0 = time.perf_counter()
    sampled, was_downsampled = downsample_rows_minmax(rows, y_keys=("a", "b"), max_points=1000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert was_downsampled is True
    assert len(sampled) <= 1000
    assert sampled[0]["i"] == 0
    assert sampled[-1]["i"] == n - 1
    assert [r["i"] for r in sampled] == sorted(r["i"] for r in sampled)
    assert len({r["i"] for r in sampled}) == len(sampled)
    assert min(r["a"] for r in sampled) == pytest.approx(-999.25)
    assert max(r["a"] for r in sampled) == pytest.approx(1234.5)
    assert min(r["b"] for r in sampled) == pytest.approx(-50.0)
    assert max(r["b"] for r in sampled) == pytest.approx(555.0)
    assert elapsed_ms < 2000.0

    # No downsampling when input fits within max_points
    small, flag = downsample_rows_minmax(rows[:20], y_keys=("a",), max_points=20)
    assert flag is False
    assert len(small) == 20


def test_date_filters_are_inclusive_and_validated(tmp_path: Path) -> None:
    """Inclusive [from, to] filters keep both boundary dates and reject inverted ranges."""
    fx_root = tmp_path / "fx"
    generate_all_fixtures(fx_root)
    cfg_path = _write_temp_runs_yaml(tmp_path, fx_root)
    client = TestClient(create_app(config_path=cfg_path))

    all_eq = client.get("/runs/standard/equity").json()["points"]
    d_start = all_eq[10]["trade_date"]
    d_end = all_eq[25]["trade_date"]
    before = (date.fromisoformat(d_start) - timedelta(days=1)).isoformat()
    after = (date.fromisoformat(d_end) + timedelta(days=1)).isoformat()

    filt = client.get(f"/runs/standard/equity?from={d_start}&to={d_end}").json()
    dates = [p["trade_date"] for p in filt["points"]]
    assert dates[0] == d_start
    assert dates[-1] == d_end
    assert all(d_start <= d <= d_end for d in dates)
    assert before not in dates
    assert after not in dates
    assert filt["filtered_points"] == 16

    feat_filt = client.get(
        f"/runs/standard/features?cols=atm_iv&from={d_start}&to={d_end}"
    ).json()
    assert feat_filt["rows"][0]["trade_date"] == d_start
    assert feat_filt["rows"][-1]["trade_date"] == d_end

    q_filt = client.get(f"/runs/standard/quality?from={d_start}&to={d_end}").json()
    assert q_filt["rows"][0]["trade_date"] == d_start
    assert q_filt["rows"][-1]["trade_date"] == d_end

    attr_filt = client.get(f"/runs/standard/attribution?from={d_start}&to={d_end}").json()
    assert attr_filt["series"][0]["trade_date"] == d_start
    assert attr_filt["series"][-1]["trade_date"] == d_end

    inv = client.get(f"/runs/standard/equity?from={d_end}&to={d_start}")
    assert inv.status_code == 400
    assert inv.json()["error"] == "invalid_query"


def test_query_cache_hits_and_invalidates_on_file_update(tmp_path: Path) -> None:
    """LRU cache serves repeats and invalidates immediately when run metadata changes."""
    fx_root = tmp_path / "fx"
    generate_all_fixtures(fx_root)
    cfg_path = _write_temp_runs_yaml(tmp_path, fx_root)
    app = create_app(config_path=cfg_path)
    svc = app.state.dashboard_service
    client = TestClient(app)

    r1 = client.get("/runs/standard/summary").json()
    r2 = client.get("/runs/standard/summary").json()
    assert r1 == r2
    assert svc.cache.hits >= 1

    meta_path = fx_root / "standard_run" / "run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sample_status"] = "UPDATED_STATUS_CHECK"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    r3 = client.get("/runs/standard/summary").json()
    assert r3["sample_status"] == "UPDATED_STATUS_CHECK"


def test_real_repo_artifacts_served_cleanly() -> None:
    """Default runs.yaml reads real bhavcopy_bt, models, quality report, and paper_live."""
    client = TestClient(create_app())
    runs = {r["id"]: r for r in client.get("/runs").json()["runs"]}
    if not runs["monthly_baseline"]["available"]:
        pytest.skip("External QUAT_DATA_ROOT artifacts not present in this environment.")
    assert runs["monthly_baseline"]["available"] is True
    assert runs["monthly_baseline"]["num_trading_days"] == 2951
    assert runs["monthly_baseline"]["num_trades"] == 27
    assert runs["monthly_baseline"]["is_placeholder_costs"] is True
    assert runs["monthly_baseline"]["is_synthetic"] is False

    assert runs["w1_weekly"]["equity_curve_matches_trade_log"] is True
    assert runs["w1_weekly"]["num_trades"] == 403
    assert runs["w2_weekly"]["equity_curve_matches_trade_log"] is True
    assert runs["w2_weekly"]["num_trades"] == 92

    summary = client.get("/runs/monthly_baseline/summary").json()
    assert summary["sample_size"]["low_sample_warning"] is True
    assert any(b["code"] == "PLACEHOLDER_COSTS" for b in summary["banners"])

    trades = client.get("/runs/monthly_baseline/trades").json()
    first_id = trades["trades"][0]["position_id"]
    detail = client.get(f"/runs/monthly_baseline/trades/{first_id}").json()
    assert len(detail["legs_and_hedges"]) >= 2

    fc = client.get("/runs/monthly_baseline/forecasts").json()
    assert fc["available"] is True
    assert fc["total_points"] == 2678
    assert fc["label_horizon_days"] == 21
    assert fc["purge_days"] == 21
    assert fc["embargo_days"] == 21
    assert {m["model_name"] for m in fc["walk_forward_metrics"] if m["scope"] == "AGGREGATE"} == {
        "har_rv",
        "ewma_rv",
        "naive_last_rv",
    }

    fills = client.get("/runs/monthly_baseline/fills").json()
    assert fills["available"] is True
    assert fills["total_fills"] >= 100
    assert any(f["trade_tag"] == "DELTA_HEDGE" for f in fills["fills"])

    q = client.get("/runs/monthly_baseline/quality").json()
    assert q["available"] is True
    assert q["total_days"] == 2951

    paper_summary = client.get("/runs/paper_live/summary").json()
    assert any(b["code"] == "PAPER_RUN" for b in paper_summary["banners"])
    if paper_summary["available_sources"]["equity_curve"]:
        assert paper_summary["sample_size"]["num_trading_days"] >= 1
    else:
        assert paper_summary["empty_state_message"] is not None


def test_unknown_trade_id_returns_404_and_attribution_cost_breakdown(tmp_path: Path) -> None:
    """Unknown trade ID returns 404 with clear message; attribution includes cost types."""
    fx_root = tmp_path / "fx"
    generate_all_fixtures(fx_root)
    cfg_path = _write_temp_runs_yaml(tmp_path, fx_root)
    client = TestClient(create_app(config_path=cfg_path))

    missing = client.get("/runs/standard/trades/DOES-NOT-EXIST-999")
    assert missing.status_code == 404
    body = missing.json()
    assert body["error"] == "trade_not_found"
    assert "DOES-NOT-EXIST-999" in body["message"]

    attr = client.get("/runs/standard/attribution")
    assert attr.status_code == 200
    a_json = attr.json()
    assert a_json["available"] is True
    assert a_json["has_attribution_columns"] is True
    assert a_json["cost_by_type"]["total_cost_with_slippage_inr"] > 0.0
    assert len(a_json["cost_by_type_yearly"]) >= 1
    assert a_json["cost_by_type_yearly"][0]["cost_pct_of_gross"] is not None

    attr_min = client.get("/runs/minimal/attribution").json()
    assert attr_min["available"] is True
    assert attr_min["has_attribution_columns"] is False
    assert attr_min["cost_by_type_yearly"] == []


def test_pass_e_anomalies_schema_and_paper_status_endpoints(tmp_path: Path) -> None:
    """Verify Pass E anomalies missing-file/filter/schema-mismatch & paper status endpoints."""
    fx_root = tmp_path / "fx"
    generate_all_fixtures(fx_root)
    cfg_path = _write_temp_runs_yaml(tmp_path, fx_root)
    client = TestClient(create_app(config_path=cfg_path))

    # Bootstrap histogram bins populated on standard run
    summary = client.get("/runs/standard/summary").json()
    assert len(summary["bootstrap_cis"]) >= 1
    assert len(summary["bootstrap_cis"][0]["histogram_bins"]) >= 1

    # Missing anomalies file returns available=False cleanly
    missing_anom = client.get("/runs/standard/quality/anomalies")
    assert missing_anom.status_code == 200
    assert missing_anom.json()["available"] is False

    # Valid anomalies file filters by check_name cleanly
    anom_path = fx_root / "standard_run" / "quality_anomalies.parquet"
    pl.DataFrame(
        {
            "trade_date": [date(2024, 7, 1), date(2024, 7, 2)],
            "contract_symbol": ["NIFTY24000CE", "NIFTY24000PE"],
            "check_name": ["IV_SOLVER_FAILURE", "PARITY_VIOLATION"],
            "reason": ["NaN IV", "Residual > tol"],
            "detail": ["d1", "d2"],
        }
    ).write_parquet(anom_path)
    filtered = client.get("/runs/standard/quality/anomalies?check_name=IV_SOLVER_FAILURE")
    assert filtered.status_code == 200
    f_json = filtered.json()
    assert f_json["available"] is True
    assert f_json["total_anomalies"] == 1
    assert f_json["check_counts"]["PARITY_VIOLATION"] == 1

    # Corrupted anomalies schema fails loudly with schema_mismatch HTTP 500
    pl.DataFrame({"bad_col": [1, 2]}).write_parquet(anom_path)
    bad = client.get("/runs/standard/quality/anomalies")
    assert bad.status_code == 500
    assert bad.json()["error"] == "schema_mismatch"

    # Paper status returns kill_switches + placeholder spreads + overlay
    p_status = client.get("/runs/paper/paper/status?compare=standard")
    assert p_status.status_code == 200
    ps = p_status.json()
    assert ps["is_paper_run"] is True
    assert ps["has_paper_data"] is True
    assert ps["kill_switches"]["min_closed_trades"] == 30
    assert ps["cost_placeholder_spreads"]["is_placeholder"] is True
    assert len(ps["paper_vs_backtest"]) >= 1
