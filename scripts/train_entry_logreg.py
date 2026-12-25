"""Thin CLI wrapper for Stage 3 CE/PE multinomial L2 Logistic Regression.

Usage:
    .venv\\Scripts\\python.exe scripts\\train_entry_logreg.py
"""

from __future__ import annotations

from ml.training.entry_logreg import main

if __name__ == "__main__":
    raise SystemExit(main())
