"""Pure extrema-preserving min-max bucket downsampling for long time-series."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _global_extrema_indices(
    rows: Sequence[dict[str, Any]],
    key: str,
) -> tuple[int | None, int | None]:
    min_idx: int | None = None
    max_idx: int | None = None
    min_val = math.inf
    max_val = -math.inf
    for idx, row in enumerate(rows):
        val = _to_finite_float(row.get(key))
        if val is None:
            continue
        if val < min_val:
            min_val = val
            min_idx = idx
        if val > max_val:
            max_val = val
            max_idx = idx
    return min_idx, max_idx


def downsample_rows_minmax(
    rows: Sequence[dict[str, Any]],
    *,
    y_keys: Sequence[str],
    max_points: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Downsample ordered time-series rows while preserving endpoints and min/max extrema.

    Guarantees:
    - If ``len(rows) <= max_points``, returns all rows unmodified with ``downsampled=False``.
    - Always retains index ``0`` and index ``len(rows) - 1`` (when ``max_points >= 2``).
    - Explicitly preserves global ``min`` and ``max`` across every series in ``y_keys``
      (within the ``max_points`` budget; primary series ``y_keys[0]`` takes priority).
    - Fills remaining point budget using contiguous bucket min/max of ``y_keys[0]``.
    - Returned rows remain strictly sorted in original chronological order with no duplicates.
    """
    n = len(rows)
    if max_points <= 0:
        raise ValueError(f"max_points must be positive, got {max_points}.")
    if n <= max_points:
        return list(rows), False

    if max_points == 1:
        return [rows[0]], True

    selected: set[int] = {0, n - 1}

    # Priority 1: global extrema for each requested numeric key (primary key first).
    for key in y_keys:
        if len(selected) >= max_points:
            break
        lo_idx, hi_idx = _global_extrema_indices(rows, key)
        if lo_idx is not None and len(selected) < max_points:
            selected.add(lo_idx)
        if hi_idx is not None and len(selected) < max_points:
            selected.add(hi_idx)

    # Priority 2: per-bucket min/max of primary series for faithful visual envelope.
    remaining_budget = max_points - len(selected)
    if remaining_budget >= 2 and y_keys and n > 2:
        primary_key = y_keys[0]
        interior_count = n - 2
        num_buckets = max(1, min(remaining_budget // 2, interior_count))
        bucket_span = interior_count / float(num_buckets)

        for b in range(num_buckets):
            start = 1 + math.floor(b * bucket_span)
            end = 1 + math.floor((b + 1) * bucket_span)
            if b == num_buckets - 1:
                end = n - 1
            if start >= end:
                continue

            b_min_idx: int | None = None
            b_max_idx: int | None = None
            b_min_val = math.inf
            b_max_val = -math.inf
            for idx in range(start, end):
                val = _to_finite_float(rows[idx].get(primary_key))
                if val is None:
                    continue
                if val < b_min_val:
                    b_min_val = val
                    b_min_idx = idx
                if val > b_max_val:
                    b_max_val = val
                    b_max_idx = idx

            if b_min_idx is None:
                mid = (start + end) // 2
                if len(selected) < max_points:
                    selected.add(mid)
            else:
                if len(selected) < max_points:
                    selected.add(b_min_idx)
                if b_max_idx is not None and len(selected) < max_points:
                    selected.add(b_max_idx)

    ordered = [rows[idx] for idx in sorted(selected)]
    return ordered, True
