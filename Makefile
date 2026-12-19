.PHONY: sync lint typecheck test check backtest

UV ?= uv run --no-sync

sync:
	uv sync

lint:
	$(UV) ruff check .

typecheck:
	$(UV) mypy .

test:
	$(UV) pytest -v

check:
	$(UV) python scripts/check.py

backtest:
	$(UV) python -m backtest.runner
