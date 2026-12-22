.PHONY: sync lint typecheck boundaries test test-unit test-integration test-properties test-stress test-arch check backtest rv-model

UV ?= uv run --no-sync

sync:
	uv sync

lint:
	$(UV) ruff check .

typecheck:
	$(UV) mypy .

boundaries:
	$(UV) tach check

test:
	$(UV) pytest -v

test-arch:
	$(UV) pytest tests/architecture -v

test-unit:
	$(UV) pytest tests/unit -v

test-integration:
	$(UV) pytest tests/integration -v

test-properties:
	$(UV) pytest tests/properties -v

test-stress:
	$(UV) pytest tests/stress -v

check:
	$(UV) python scripts/check.py

backtest:
	$(UV) python scripts/run_backtest.py

rv-model:
	$(UV) python scripts/run_synthetic_rv.py
