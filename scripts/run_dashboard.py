"""Launch dashboard_api (FastAPI) and frontend (Vite) together for local research."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"


def _ensure_fixtures_exist() -> None:
    std_eq = ROOT_DIR / "dashboard_api" / "fixtures" / "standard_run" / "equity_curve.parquet"
    if std_eq.exists():
        return
    print("Generating synthetic dashboard fixtures...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "dashboard_api.fixtures"],
        cwd=ROOT_DIR,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Start read-only FastAPI backend and Vite frontend dev server concurrently."""
    parser = argparse.ArgumentParser(description="Start NIFTY research dashboard API + frontend.")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port (default 8000).")
    parser.add_argument(
        "--ensure-fixtures",
        action="store_true",
        help="Ensure synthetic fixture Parquets exist before starting.",
    )
    args = parser.parse_args(argv)

    if args.ensure_fixtures:
        _ensure_fixtures_exist()

    npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
    if npm_bin is None:
        print(
            "ERROR: npm not found on PATH. Install Node.js LTS and run `npm install` in frontend/.",
            file=sys.stderr,
        )
        return 1

    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "dashboard_api.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.api_port),
        "--reload",
    ]
    web_cmd = [npm_bin, "--prefix", str(FRONTEND_DIR), "run", "dev"]

    print(f"Starting dashboard API on http://127.0.0.1:{args.api_port} ...", flush=True)
    print("Starting frontend dev server on http://127.0.0.1:5173 ...", flush=True)
    api_proc = subprocess.Popen(api_cmd, cwd=ROOT_DIR)
    web_proc = subprocess.Popen(web_cmd, cwd=ROOT_DIR)

    try:
        while True:
            if api_proc.poll() is not None:
                return api_proc.returncode or 0
            if web_proc.poll() is not None:
                return web_proc.returncode or 0
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nShutting down dashboard servers...", flush=True)
        return 0
    finally:
        for proc in (web_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (web_proc, api_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
