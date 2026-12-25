"""Read-only loader exposing pure parsing & schema helpers from ``backend/collector/collect.py``.

Never modifies ``backend/collector/``. Loads ``collect.py`` via ``importlib`` with
``backend/collector`` temporarily on ``sys.path`` so standalone EC2 deployment stays intact.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl

_COLLECTOR_DIR = Path(__file__).resolve().parent.parent / "collector"
_COLLECT_PY = _COLLECTOR_DIR / "collect.py"


@dataclass(frozen=True, slots=True)
class CollectorHelpers:
    """Pure schema & parsing functions imported directly from the archive collector."""

    tick_schema: dict[str, pl.DataType]
    default_schema_version: str
    default_pricing_model_version: str
    parse_exch_time: Callable[[Any, datetime], tuple[datetime, bool]]
    nonneg_float: Callable[[Any], float]
    nonneg_int: Callable[[Any], int]
    depth_json: Callable[[Any], str | None]
    flatten_5_levels: Callable[[Any, str], dict[str, float | int]]
    book_pressure: Callable[[Any, Any], float]
    evaluate_quote_staleness: Callable[..., tuple[int, bool]]
    compute_option_iv_and_greeks: Callable[..., tuple[Any, ...]]
    contract_expiry_close_ist: Callable[[date, date, Any], datetime]
    load_market_hours: Callable[[Path], Any]
    resolve_market_hours: Callable[[Any, date], Any]


@lru_cache(maxsize=1)
def load_collector_helpers() -> CollectorHelpers:
    """Import ``collect.py`` read-only and return its canonical pure helpers."""
    if not _COLLECT_PY.exists():
        raise FileNotFoundError(f"Collector module not found: {_COLLECT_PY}")

    mod_name = "_quat_archive_collector_readonly"
    existing = sys.modules.get(mod_name)
    if existing is None:
        coll_str = str(_COLLECTOR_DIR)
        inserted = coll_str not in sys.path
        if inserted:
            sys.path.insert(0, coll_str)
        try:
            spec = importlib.util.spec_from_file_location(mod_name, _COLLECT_PY)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {_COLLECT_PY}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            existing = mod
        finally:
            if inserted and coll_str in sys.path:
                sys.path.remove(coll_str)

    return CollectorHelpers(
        tick_schema=dict(existing.TICK_SCHEMA),
        default_schema_version=str(existing.DEFAULT_SCHEMA_VERSION),
        default_pricing_model_version=str(existing.DEFAULT_PRICING_MODEL_VERSION),
        parse_exch_time=existing._parse_exch_time,
        nonneg_float=existing._nonneg_float,
        nonneg_int=existing._nonneg_int,
        depth_json=existing._depth_json,
        flatten_5_levels=existing._flatten_5_levels,
        book_pressure=existing._book_pressure,
        evaluate_quote_staleness=existing.evaluate_quote_staleness,
        compute_option_iv_and_greeks=existing.compute_option_iv_and_greeks,
        contract_expiry_close_ist=existing.contract_expiry_close_ist,
        load_market_hours=existing.load_market_hours,
        resolve_market_hours=existing.resolve_market_hours,
    )


COLLECTOR_TICK_SCHEMA: dict[str, pl.DataType] = load_collector_helpers().tick_schema
