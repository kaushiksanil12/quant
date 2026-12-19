"""CLI entrypoint for running Pass 3 purged walk-forward HAR-RV on synthetic NIFTY data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.run_synthetic_rv import main  # noqa: E402

if __name__ == "__main__":
    main()
