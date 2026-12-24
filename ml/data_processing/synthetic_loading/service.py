"""Loosely coupled microservice facade for synthetic data loading."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from core.contracts.models import StrategyConfig
from core.contracts.rust_abi import (
    BackendPreference,
    ServiceBackendDescriptor,
    resolve_rust_backend,
)
from ml.data_processing.synthetic_loading.synthetic import SyntheticDataLoader


@dataclass(frozen=True, slots=True)
class _SyntheticBackend:
    descriptor: ServiceBackendDescriptor


class DataLoadingService:
    """Minimal facade exposing deterministic synthetic EOD chain generation."""

    def __init__(self, *, backend_mode: BackendPreference | None = None) -> None:
        desc, _ = resolve_rust_backend(
            "data_loading",
            rust_module_name="nse_rust_loading",
            required_kernels=(),
            mode=backend_mode,
        )
        self._backend = _SyntheticBackend(descriptor=desc)

    @property
    def backend(self) -> _SyntheticBackend:
        """Return active runtime backend descriptor."""
        return self._backend

    def create_synthetic_loader(
        self,
        strategy_config: StrategyConfig,
        *,
        start_date: date = date(2023, 1, 2),
        holidays: frozenset[date] = frozenset(),
    ) -> SyntheticDataLoader:
        """Build a deterministic synthetic EOD chain loader for pipeline testing."""
        return SyntheticDataLoader(strategy_config, start_date=start_date, holidays=holidays)
