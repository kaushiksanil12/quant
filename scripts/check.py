"""Single-command quality gate runner: ruff lint, mypy strict type check, and pytest."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_stage(name: str, cmd: list[str]) -> int:
    print(f"\n=== [{name}] {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT_DIR, check=False)
    if proc.returncode != 0:
        print(f"FAILED [{name}] (exit code {proc.returncode})", file=sys.stderr, flush=True)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    """Run ruff, mypy, and pytest sequentially using the active Python environment."""
    parser = argparse.ArgumentParser(description="Run lint, typecheck, and full test suite.")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Run ruff with --fix before verification checks.",
    )
    parser.add_argument(
        "-k",
        dest="pytest_expr",
        default=None,
        help="Optional pytest -k filter expression.",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    if args.fix:
        rc = _run_stage("ruff-fix", [py, "-m", "ruff", "check", "--fix", "."])
        if rc != 0:
            return rc

    pytest_cmd = [py, "-m", "pytest", "-v"]
    if args.pytest_expr:
        pytest_cmd.extend(["-k", args.pytest_expr])

    stages: list[tuple[str, list[str]]] = [
        ("ruff", [py, "-m", "ruff", "check", "."]),
        ("mypy", [py, "-m", "mypy", "."]),
        ("tach", [py, "-m", "tach", "check"]),
        ("pytest", pytest_cmd),
    ]
    for stage_name, cmd in stages:
        rc = _run_stage(stage_name, cmd)
        if rc != 0:
            return rc

    print("\nALL CHECKS PASSED: ruff, mypy, tach, and pytest succeeded.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
