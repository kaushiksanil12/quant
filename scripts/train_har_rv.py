"""Thin CLI wrapper for Stage 1 HAR-RV training (1m & 5m log-space, expanding WF).

Usage:
    .venv\\Scripts\\python.exe scripts\\train_har_rv.py
"""

from __future__ import annotations

from ml.training.train_har_rv import main

if __name__ == "__main__":
    raise SystemExit(main())
