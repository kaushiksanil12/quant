"""Shared YAML reader, config validation errors, and warning types."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import yaml


class ConfigLoadError(RuntimeError):
    """Raised when a YAML configuration file cannot be read or fails validation."""


class PlaceholderCostWarning(UserWarning):
    """Warning emitted when a cost schedule contains unverified placeholder rates."""


class PlaceholderReferenceWarning(UserWarning):
    """Warning emitted when reference tables contain unverified placeholder rows."""


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file and return its validated top-level mapping."""
    if not path.exists():
        raise ConfigLoadError(f"Configuration file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigLoadError(f"Malformed YAML in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigLoadError(f"Expected top-level YAML mapping in {path}, got {type(payload)}.")
    return payload


def is_date_in_effective_window(
    as_of_date: date,
    effective_from: date,
    effective_to: date | None,
) -> bool:
    """Return True when ``as_of_date`` falls inside inclusive ``[effective_from, effective_to]``."""
    if as_of_date < effective_from:
        return False
    return not (effective_to is not None and as_of_date > effective_to)
