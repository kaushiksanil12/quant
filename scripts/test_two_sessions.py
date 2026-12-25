"""Thin CLI wrapper for the read-only two-session Kotak Neo WebSocket test.

Usage:
    .venv\\Scripts\\python.exe scripts\\test_two_sessions.py
"""

from __future__ import annotations

from pathlib import Path

from backend.live_feed.two_sessions import main as run_two_sessions

if __name__ == "__main__":
    raise SystemExit(run_two_sessions(script_path=Path(__file__).resolve()))
