"""Single-command quality gate runner: Python + optional frontend, E2E, and supply-chain audit."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_stage(name: str, cmd: list[str], *, cwd: Path = ROOT_DIR, allow_fail: bool = False) -> int:
    print(f"\n=== [{name}] {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        tag = "WARN (non-blocking)" if allow_fail else "FAILED"
        print(f"{tag} [{name}] (exit code {proc.returncode})", file=sys.stderr, flush=True)
    return 0 if allow_fail else proc.returncode


def main(argv: list[str] | None = None) -> int:
    """Run lint, typecheck, boundaries, tests, and (with --all) frontend + E2E + audits."""
    parser = argparse.ArgumentParser(description="Run lint, typecheck, and test suites.")
    parser.add_argument("--fix", action="store_true", help="Run ruff with --fix first.")
    parser.add_argument("-k", dest="pytest_expr", default=None, help="Optional pytest -k filter.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also run frontend tsc/eslint/vitest-coverage/build/bundle-report and Playwright E2E.",
    )
    parser.add_argument(
        "--e2e",
        action="store_true",
        help="Run Playwright E2E suite (implied by --all).",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Run non-blocking pip-audit and npm audit dependency reports.",
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Enable pytest-cov threshold report for dashboard_api (implied by --all).",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    if args.fix:
        rc = _run_stage("ruff-fix", [py, "-m", "ruff", "check", "--fix", "."])
        if rc != 0:
            return rc

    pytest_cmd = [py, "-m", "pytest", "-v"]
    if args.coverage or args.all:
        pytest_cmd.extend(["--cov=dashboard_api", "--cov-report=term-missing"])
    if args.pytest_expr:
        pytest_cmd.extend(["-k", args.pytest_expr])

    stages: list[tuple[str, list[str], Path, bool]] = [
        ("ruff", [py, "-m", "ruff", "check", "."], ROOT_DIR, False),
        ("mypy", [py, "-m", "mypy", "."], ROOT_DIR, False),
        ("tach", [py, "-m", "tach", "check"], ROOT_DIR, False),
        ("pytest", pytest_cmd, ROOT_DIR, False),
    ]

    if args.all or args.e2e or args.audit:
        npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
        if npm_bin is None:
            print("ERROR: npm not found on PATH.", file=sys.stderr)
            return 1
        fe_dir = ROOT_DIR / "frontend"
        if args.all:
            stages.extend(
                [
                    ("tsc", [npm_bin, "run", "typecheck"], fe_dir, False),
                    ("eslint", [npm_bin, "run", "lint"], fe_dir, False),
                    ("vitest-cov", [npm_bin, "run", "test:coverage"], fe_dir, False),
                    ("vite-build", [npm_bin, "run", "build"], fe_dir, False),
                    ("bundle-report", [npm_bin, "run", "bundle:report"], fe_dir, False),
                ]
            )
        if args.all or args.e2e:
            stages.append(("playwright", [npm_bin, "run", "test:e2e"], fe_dir, False))
        if args.audit or args.all:
            stages.append(("pip-audit", [py, "-m", "pip_audit"], ROOT_DIR, True))
            stages.append(("npm-audit", [npm_bin, "audit", "--audit-level=moderate"], fe_dir, True))

    for stage_name, cmd, cwd, allow_fail in stages:
        rc = _run_stage(stage_name, cmd, cwd=cwd, allow_fail=allow_fail)
        if rc != 0:
            return rc

    print("\nALL REQUIRED CHECKS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
