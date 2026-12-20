"""Thin CLI wrapper delegating NSE archive downloads to ``data_loading.downloader``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_loading.downloader import (  # noqa: E402
    DownloadSummary,
    NseAccessBlockedError,
    download_nse_archive_range,
    main,
)

__all__ = [
    "DownloadSummary",
    "NseAccessBlockedError",
    "download_nse_archive_range",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
