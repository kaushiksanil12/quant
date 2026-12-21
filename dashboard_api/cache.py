"""Thread-safe LRU query cache keyed by request parameters and source file fingerprints."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FileFingerprint = tuple[tuple[str, int, int], ...]


def compute_file_fingerprint(paths: Iterable[Path | None]) -> FileFingerprint:
    """Build deterministic ``(path, mtime_ns, size)`` fingerprint across existing inputs."""
    items: list[tuple[str, int, int]] = []
    for path in paths:
        if path is None:
            continue
        if path.is_dir():
            for child in sorted(path.rglob("*.parquet")):
                st = child.stat()
                items.append((str(child), st.st_mtime_ns, st.st_size))
        elif path.exists():
            st = path.stat()
            items.append((str(path), st.st_mtime_ns, st.st_size))
        else:
            items.append((str(path), -1, -1))
    return tuple(items)


class QueryCache:
    """Bounded thread-safe LRU cache with automatic file mtime/size invalidation."""

    def __init__(self, max_entries: int = 128) -> None:
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        """Return ``(True, value)`` on cache hit or ``(False, None)`` on miss."""
        with self._lock:
            if key not in self._store:
                self.misses += 1
                return False, None
            self._store.move_to_end(key)
            self.hits += 1
            return True, self._store[key]

    def set(self, key: tuple[Any, ...], value: Any) -> None:
        """Insert or update cache entry, evicting least-recently-used key when full."""
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        """Flush all cached entries."""
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0
