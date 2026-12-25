"""Thin CLI wrapper for Stage 2 ``intraday_v2`` dataset construction.

Usage:
    .venv\\Scripts\\python.exe scripts\\build_intraday_dataset.py
"""

from __future__ import annotations

from ml.data_processing.intraday_v2_dataset import main

if __name__ == "__main__":
    raise SystemExit(main())
