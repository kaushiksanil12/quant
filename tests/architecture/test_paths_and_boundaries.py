"""Architecture guardrails for canonical paths, no secrets in repo, and thin scripts."""

from __future__ import annotations

from pathlib import Path

from core.contracts.paths import (
    CONFIGS_DIR,
    REPO_ROOT,
    build_hashed_run_dir,
    expand_data_root_template,
    kotak_env_path,
    kotak_session_path,
    resolve_data_root,
)

_LEGACY_REPO_DIRS: tuple[str, ...] = (
    "kotak_paper",
    "dashboard_api/fixtures",
    "dashboard_api/configs",
    "data_loading/configs",
    "data_loading/reference",
    "data_processing/configs",
    "models/configs",
    "backtest/configs",
)


def test_no_secret_env_inside_repo_packages() -> None:
    """Ensure broker ``.env`` files are never placed inside repository code packages."""
    assert not (REPO_ROOT / "kotak_paper" / ".env").exists()
    assert not (REPO_ROOT / "backend" / "broker" / "kotak" / ".env").exists()
    assert not (REPO_ROOT / "backend" / "paper" / ".env").exists()
    assert CONFIGS_DIR.exists()


def test_paths_resolution_and_hash_runs(tmp_path: Path) -> None:
    """Verify ``QUAT_DATA_ROOT`` override, template expansion, and deterministic run hashing."""
    custom_root = tmp_path / "ext_data"
    resolved = resolve_data_root({"QUAT_DATA_ROOT": str(custom_root)})
    assert resolved == custom_root.resolve()
    assert kotak_env_path(resolved) == resolved / "secrets" / "kotak_neo.env"
    assert kotak_session_path(resolved) == resolved / "secrets" / "kotak_session.json"
    expanded = expand_data_root_template("${QUAT_DATA_ROOT}/gold/runs/x", data_root=resolved)
    assert expanded == (resolved / "gold" / "runs" / "x").resolve()

    run_dir_a, hash_a = build_hashed_run_dir("w2_weekly", {"a": 1, "b": 2}, data_root=resolved)
    run_dir_b, hash_b = build_hashed_run_dir("w2_weekly", {"b": 2, "a": 1}, data_root=resolved)
    assert hash_a == hash_b
    assert len(hash_a) == 8
    assert run_dir_a == run_dir_b
    assert run_dir_a.name == f"w2_weekly__{hash_a}"


_STANDALONE_UTILITY_SCRIPTS: frozenset[str] = frozenset(
    {
        "backfill_nifty_1min.py",
        "backfill_option_candles.py",
        "probe_kotak_concurrent_ws.py",
        "train_har_rv_h1.py",
    }
)


def test_scripts_remain_thin_wrappers() -> None:
    """Keep executable CLI wrappers in ``scripts/`` thin (<= 105 lines for quality gate)."""
    scripts_dir = REPO_ROOT / "scripts"
    for py_file in sorted(scripts_dir.glob("*.py")):
        if py_file.name == "__init__.py" or py_file.name in _STANDALONE_UTILITY_SCRIPTS:
            continue
        lines = py_file.read_text(encoding="utf-8").splitlines()
        max_lines = 105 if py_file.name in {"check.py", "run_dashboard.py"} else 45
        assert len(lines) <= max_lines, (
            f"scripts/{py_file.name} has {len(lines)} lines (limit {max_lines}); "
            "move orchestration into ml/evaluation/pipelines/ or package cli.py."
        )


def test_legacy_duplicate_directories_removed() -> None:
    """Prevent reintroduction of overlapping config/fixture/adapter directories."""
    present = [rel for rel in _LEGACY_REPO_DIRS if (REPO_ROOT / rel).exists()]
    assert not present, f"Legacy overlapping directory(s) still present: {present}"
