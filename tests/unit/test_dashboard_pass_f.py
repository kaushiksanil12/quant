"""Pass F security, honesty, copy-lint, schema-contract, and deliberate-break tests."""

from __future__ import annotations

import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from backend.api import schemas as api_schemas
from backend.api.app import create_app
from backend.api.db import (
    ParquetSchemaMismatchError,
    assert_readonly_sql,
    validate_parquet_schema,
)
from backend.api.downsampling import downsample_rows_minmax
from backend.api.fixtures import generate_all_fixtures
from backend.api.schemas import TableSchemaSpec

_ROOT = Path(__file__).resolve().parent.parent.parent
_FRONTEND_SRC = _ROOT / "frontend" / "src"

_ALL_SCHEMA_SPECS: list[TableSchemaSpec] = [
    val for val in vars(api_schemas).values() if isinstance(val, TableSchemaSpec)
]

# Configurable banned promotional / directional-promise phrases for UI copy lint.
BANNED_UI_PHRASES: tuple[str, ...] = (
    r"\bsignal to buy\b",
    r"\bsignal to sell\b",
    r"\bbuy now\b",
    r"\bsell now\b",
    r"\bguaranteed\s+(return|profit|alpha|edge|income)\b",
    r"\brisk-free\s+profit\b",
    r"\bAI\s+predicts?\b",
    r"\bprice\s+prediction\b",
    r"\bpredicts?\s+(nifty|price|direction|market|returns?)\b",
    r"\bsure\s+thing\b",
    r"\bbeat\s+the\s+market\b",
)

_ALLOWED_NEGATIONS: tuple[str, ...] = (
    "not a price-direction prediction",
    "not price prediction",
    "no projections of future",
)

_FORBIDDEN_FRONTEND_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"""method\s*:\s*["'`](POST|PUT|DELETE|PATCH)["'`]""", "mutating HTTP method"),
    (r"""\baxios\.(post|put|delete|patch)\b""", "mutating axios call"),
    (
        r"""from\s+["'`][^"'`]*(adapters_kotak|backend[./]broker|backend[./]paper|neo_api_client|kotakneoapi)""",
        "broker import",
    ),
    (r"""\b(place_order|modify_order|cancel_order)\b""", "order-execution symbol"),
)


_ALLOWED_AUTH_POST_ROUTES: frozenset[str] = frozenset({"/auth/login", "/auth/logout"})


def assert_app_is_get_only(app: FastAPI) -> None:
    """Fail if any non-auth APIRoute exposes a method other than GET/HEAD/OPTIONS."""
    for route in app.routes:
        if isinstance(route, APIRoute):
            methods = (route.methods or set()) - {"HEAD", "OPTIONS"}
            if route.path in _ALLOWED_AUTH_POST_ROUTES:
                assert methods == {"POST"}, (
                    f"Auth route {route.path!r} must expose only POST, got {sorted(methods)}"
                )
            else:
                assert methods == {"GET"}, (
                    f"Route {route.path!r} exposes forbidden non-GET method(s): {sorted(methods)}"
                )


def find_banned_ui_phrases(text: str, phrases: tuple[str, ...] = BANNED_UI_PHRASES) -> list[str]:
    """Return banned phrase matches, ignoring explicit negated honesty disclaimers."""
    hits: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        lowered = raw_line.lower()
        if any(allow in lowered for allow in _ALLOWED_NEGATIONS):
            continue
        for pattern in phrases:
            if re.search(pattern, raw_line, flags=re.IGNORECASE):
                hits.append(f"L{line_no}: /{pattern}/ -> {raw_line.strip()[:100]}")
    return hits


def assert_markers_use_fill_date(
    markers: list[dict[str, Any]],
    trades_by_id: dict[str, dict[str, Any]],
) -> None:
    """Fail if any trade entry/exit marker is placed at a date other than its fill date."""
    for marker in markers:
        trade = trades_by_id[marker["trade_id"]]
        expected = trade["entry_date"] if marker["kind"] == "entry" else trade["exit_date"]
        assert marker["time"] == expected, (
            f"Marker {marker['trade_id']} ({marker['kind']}) placed at {marker['time']} "
            f"instead of fill date {expected} (signal={trade.get('entry_signal_date')})"
        )


def test_api_routes_get_only_and_deliberate_post_break_is_caught() -> None:
    """Verify production app is GET-only AND adding a POST route fails the guard."""
    app = create_app()
    assert_app_is_get_only(app)

    # Deliberate-break check #1: inject a POST route and assert our guard catches it.
    broken_app = create_app()

    @broken_app.post("/__deliberate_break_order__")
    def _forbidden_post() -> dict[str, str]:
        return {"status": "bad"}

    with pytest.raises(AssertionError, match="POST"):
        assert_app_is_get_only(broken_app)


def test_duckdb_readonly_sql_guard_blocks_mutations() -> None:
    """Read-only SQL allowlist allows SELECT/WITH/DESCRIBE and rejects mutating SQL."""
    assert_readonly_sql("SELECT * FROM read_parquet('x.parquet') LIMIT 1")
    assert_readonly_sql("WITH cte AS (SELECT 1) SELECT * FROM cte")
    assert_readonly_sql("DESCRIBE SELECT * FROM read_parquet('x.parquet')")

    for bad_sql in [
        "INSERT INTO foo VALUES (1)",
        "DELETE FROM foo",
        "DROP TABLE foo",
        "COPY (SELECT 1) TO 'evil.parquet'",
        "ATTACH 'evil.db' AS x",
        "SELECT 1; DROP TABLE foo",
        "UPDATE foo SET a = 1",
    ]:
        with pytest.raises(PermissionError):
            assert_readonly_sql(bad_sql)


def test_cors_allowlist_and_path_traversal_protection(tmp_path: Path) -> None:
    """Strict CORS allowlist rejects untrusted origins; path traversal returns 404/400."""
    fixtures_root = tmp_path / "fx"
    generate_all_fixtures(fixtures_root)
    cfg_path = tmp_path / "runs.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                'schema_version: "1.0.0"',
                'default_run_id: "std"',
                "runs:",
                '  - id: "std"',
                '    name: "Standard"',
                f'    folder: "{(fixtures_root / "standard_run").as_posix()}"',
                "    is_synthetic: true",
            ]
        ),
        encoding="utf-8",
    )
    app = create_app(config_path=cfg_path, base_dir=tmp_path)
    client = TestClient(app)

    # Strict CORS check
    evil = client.get("/health", headers={"Origin": "https://evil.example"})
    assert evil.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in evil.headers}

    ok_origin = client.get("/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert ok_origin.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
    assert ok_origin.headers.get("access-control-allow-credentials") is None

    # Path traversal checks across report and run_id routes
    for traversal in [
        "../pyproject.toml",
        "..%2F..%2Fpyproject.toml",
        "..\\..\\pyproject.toml",
        "/etc/passwd",
        "C:/Windows/win.ini",
    ]:
        r_rep = client.get(f"/runs/std/reports/{traversal}")
        assert r_rep.status_code in (400, 404), f"Unexpected {r_rep.status_code} for {traversal}"

    # Malicious run_id attempts cannot escape config registry
    r_run = client.get("/runs/..%2Fstd/summary")
    assert r_run.status_code in (400, 404)


def test_default_launcher_binds_localhost_only() -> None:
    """Ensure run_dashboard.py binds uvicorn to 127.0.0.1 (never 0.0.0.0)."""
    src = (_ROOT / "scripts" / "run_dashboard.py").read_text(encoding="utf-8")
    assert '"127.0.0.1"' in src
    assert '"0.0.0.0"' not in src


def test_frontend_static_readonly_and_no_broker_imports() -> None:
    """Frontend source contains zero mutating HTTP calls, broker imports, or order methods."""
    files = [
        p
        for p in sorted(_FRONTEND_SRC.rglob("*"))
        if p.is_file()
        and p.suffix in {".ts", ".tsx"}
        and ".test." not in p.name
    ]
    assert len(files) >= 15
    violations: list[str] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        # Allow POST strictly inside api/client.ts for HttpOnly cookie /auth/login & /auth/logout.
        sanitized = content
        if path.name == "client.ts" and path.parent.name == "api":
            sanitized = re.sub(
                r'fetch\(`\$\{API_BASE\}/auth/(login|logout)`[^)]*method:\s*"POST"',
                "",
                content,
                flags=re.DOTALL,
            )
        for pat, desc in _FORBIDDEN_FRONTEND_PATTERNS:
            if re.search(pat, sanitized, flags=re.IGNORECASE):
                violations.append(f"{path.relative_to(_ROOT)}: {desc} (/{pat}/)")
    assert not violations, "Read-only frontend violations:\n" + "\n".join(violations)


def test_frontend_ui_copy_lint_and_deliberate_break() -> None:
    """Check all non-test frontend files against banned promotional phrases."""
    files = [
        p
        for p in sorted(_FRONTEND_SRC.rglob("*"))
        if p.is_file()
        and p.suffix in {".ts", ".tsx"}
        and ".test." not in p.name
    ]
    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for hit in find_banned_ui_phrases(text):
            violations.append(f"{path.relative_to(_ROOT)}:{hit}")
    assert not violations, "Banned promotional copy found:\n" + "\n".join(violations)

    # Deliberate-break self-check for the copy linter itself
    assert find_banned_ui_phrases("AI predicts NIFTY rallies tomorrow!")
    assert find_banned_ui_phrases("Strong signal to buy calls right now")
    assert not find_banned_ui_phrases(
        "VOLATILITY forecast (realized volatility level) — not a price-direction prediction."
    )


_STRING_COL_TOKENS = (
    "id",
    "type",
    "reason",
    "symbol",
    "side",
    "scope",
    "name",
    "detail",
    "purpose",
    "version",
    "regime",
    "source",
    "check",
)


def _dummy_column(name: str) -> pl.Series:
    lower = name.lower()
    if "date" in lower or "expiry" in lower:
        return pl.Series(name, [date(2025, 1, 2)])
    if (
        lower.startswith("is_")
        or lower.startswith("has_")
        or "passed" in lower
        or "flagged" in lower
    ):
        return pl.Series(name, [True])
    if any(k in lower for k in _STRING_COL_TOKENS):
        return pl.Series(name, ["SAMPLE"])
    return pl.Series(name, [1.0])


@pytest.mark.parametrize("spec", _ALL_SCHEMA_SPECS, ids=[s.name for s in _ALL_SCHEMA_SPECS])
def test_all_artifact_schema_contracts_catch_missing_and_renamed_columns(
    tmp_path: Path,
    spec: TableSchemaSpec,
) -> None:
    """Every TableSchemaSpec accepts valid Parquet and rejects missing/renamed required cols."""
    cols = [_dummy_column(c) for c in spec.required_columns]
    valid_path = tmp_path / f"{spec.name}_valid.parquet"
    pl.DataFrame(cols).write_parquet(valid_path)

    actual, _missing_opt = validate_parquet_schema(valid_path, spec)
    assert set(spec.required_columns).issubset(actual)

    dropped_col = spec.required_columns[0]
    renamed_path = tmp_path / f"{spec.name}_renamed.parquet"
    pl.DataFrame(cols).rename({dropped_col: f"{dropped_col}_renamed"}).write_parquet(renamed_path)

    with pytest.raises(ParquetSchemaMismatchError) as exc_info:
        validate_parquet_schema(renamed_path, spec)
    msg = str(exc_info.value)
    assert spec.name in msg
    assert dropped_col in msg


def test_deliberate_break_marker_shift_guard() -> None:
    """Deliberate-break check #2: shifting a marker by 1 day fails fill-date guard."""
    trades = {
        "T1": {
            "entry_signal_date": "2025-01-01",
            "entry_date": "2025-01-02",
            "exit_date": "2025-01-10",
        }
    }
    good_markers = [
        {"trade_id": "T1", "kind": "entry", "time": "2025-01-02"},
        {"trade_id": "T1", "kind": "exit", "time": "2025-01-10"},
    ]
    assert_markers_use_fill_date(good_markers, trades)

    shifted_markers = [
        {"trade_id": "T1", "kind": "entry", "time": "2025-01-01"},  # shifted back to signal date
        {"trade_id": "T1", "kind": "exit", "time": "2025-01-10"},
    ]
    with pytest.raises(AssertionError, match="fill date 2025-01-02"):
        assert_markers_use_fill_date(shifted_markers, trades)


@given(
    values=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=250,
    ),
    max_points=st.integers(min_value=4, max_value=80),
)
@settings(max_examples=80, deadline=None)
def test_property_downsampler_preserves_minmax_and_endpoints(
    values: list[float],
    max_points: int,
) -> None:
    """Property test: Python min/max downsampler keeps endpoints, min, max, and cap."""
    rows = [{"i": idx, "v": val} for idx, val in enumerate(values)]
    out, _was_downsampled = downsample_rows_minmax(rows, y_keys=("v",), max_points=max_points)
    assert len(out) <= min(len(rows), max_points)
    assert out[0]["i"] == 0
    assert out[-1]["i"] == len(values) - 1
    out_vals = [float(r["v"]) for r in out if math.isfinite(float(r["v"]))]
    assert min(out_vals) == min(values)
    assert max(out_vals) == max(values)
