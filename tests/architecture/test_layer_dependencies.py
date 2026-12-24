"""Enforce layered architecture import boundaries via AST inspection."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_INTERNAL_TOP_LEVEL: frozenset[str] = frozenset(
    {
        "core",
        "ml",
        "backend",
        "scripts",
        "tests",
    }
)

_LEGACY_TOP_LEVEL: frozenset[str] = frozenset(
    {
        "contracts",
        "data_loading",
        "data_processing",
        "models",
        "backtest",
        "pipelines",
        "ec2_collector",
        "adapters_kotak",
        "spreads",
        "paper_runner",
        "dashboard_api",
    }
)

_ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "ml": frozenset({"core", "ml"}),
    "backend": frozenset({"core", "ml", "backend"}),
}


def _iter_python_files(root: Path, *, exclude_dirs: frozenset[str] = frozenset()) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        rel_parts = set(path.relative_to(root).parts)
        if "__pycache__" in rel_parts or (rel_parts & exclude_dirs):
            continue
        files.append(path)
    return files


def _collect_imports(py_file: Path) -> tuple[set[str], list[ast.ImportFrom]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    top_level: set[str] = set()
    relative_imports: list[ast.ImportFrom] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                relative_imports.append(node)
            elif node.module:
                top_level.add(node.module.split(".")[0])
    return top_level, relative_imports


def test_layer_import_rules() -> None:
    """Enforce: core -> ∅, ml -> core, backend -> core + ml (no upward/legacy imports)."""
    violations: list[str] = []

    for layer, allowed in _ALLOWED_INTERNAL_IMPORTS.items():
        layer_dir = REPO_ROOT / layer
        assert layer_dir.is_dir(), f"Missing layer directory: {layer}"
        exclude = frozenset({"collector"}) if layer == "backend" else frozenset()
        py_files = _iter_python_files(layer_dir, exclude_dirs=exclude)
        assert py_files, f"No Python files found in layer: {layer}"

        for py_file in py_files:
            rel = py_file.relative_to(REPO_ROOT)
            top_level, _ = _collect_imports(py_file)
            bad_internal = (top_level & _INTERNAL_TOP_LEVEL) - allowed
            if bad_internal:
                violations.append(
                    f"{rel}: layer '{layer}' cannot import internal {sorted(bad_internal)}"
                )
            bad_legacy = top_level & _LEGACY_TOP_LEVEL
            if bad_legacy:
                violations.append(f"{rel}: imports legacy top-level {sorted(bad_legacy)}")

    assert not violations, "Layer dependency violations:\n" + "\n".join(violations)


def test_collector_is_strictly_standalone() -> None:
    """backend/collector/ must stay 100% standalone for isolated EC2 deployment."""
    collector_dir = REPO_ROOT / "backend" / "collector"
    assert collector_dir.is_dir(), "Missing backend/collector directory"
    py_files = _iter_python_files(collector_dir)
    assert py_files, "No Python files found in backend/collector"

    violations: list[str] = []
    forbidden = _INTERNAL_TOP_LEVEL | _LEGACY_TOP_LEVEL
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        top_level, rel_imports = _collect_imports(py_file)
        bad = top_level & forbidden
        if bad:
            violations.append(f"{rel}: collector cannot import repo package(s) {sorted(bad)}")
        for node in rel_imports:
            # Count how many parent directories relative import traverses above file dir.
            depth = len(py_file.parent.relative_to(collector_dir).parts)
            if node.level > depth:
                violations.append(
                    f"{rel}: relative import level {node.level} escapes backend/collector/"
                )

    assert not violations, "Standalone collector violations:\n" + "\n".join(violations)
