"""CLI wrapper forwarding real-data validation to ``pipelines.real_data_validation``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipelines.real_data_validation import (  # noqa: E402
    RealDataValidationReport,
    StressPeriodCheck,
    VixComparisonStats,
    compute_forward_source_mix_by_year,
    main,
    validate_real_data_frame,
)

__all__ = [
    "RealDataValidationReport",
    "StressPeriodCheck",
    "VixComparisonStats",
    "compute_forward_source_mix_by_year",
    "main",
    "validate_real_data_frame",
]

if __name__ == "__main__":
    raise SystemExit(main())
