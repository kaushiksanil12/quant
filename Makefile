.PHONY: sync lint typecheck boundaries test test-unit test-integration test-properties test-stress test-arch test-e2e check check-all audit bundle-report screenshots acceptance dashboard backtest rv-model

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

test-e2e:
	npm --prefix frontend run test:e2e

bundle-report:
	npm --prefix frontend run bundle:report

audit:
	$(UV) pip-audit || true
	npm --prefix frontend audit --audit-level=moderate || true

check:
	$(UV) python scripts/check.py

check-all:
	$(UV) python scripts/check.py --all

dashboard:
	$(UV) python scripts/run_dashboard.py --ensure-fixtures

screenshots:
	node frontend/scripts/capture_screenshots.mjs

acceptance:
	$(UV) python scripts/acceptance.py --run-id monthly_baseline

backtest:
	$(UV) python scripts/run_backtest.py

rv-model:
	$(UV) python scripts/run_synthetic_rv.py
