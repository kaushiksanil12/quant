"""Thin CLI wrapper delegating real-data RV model training to ``pipelines.real_rv_pipeline``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipelines.real_rv_pipeline import RealRvPipelineOutput, main, run_real_rv_pipeline  # noqa: E402

__all__ = ["RealRvPipelineOutput", "main", "run_real_rv_pipeline"]

if __name__ == "__main__":
    raise SystemExit(main())
