# AGENTS.md

NIFTY options quantitative research, backtesting, paper trading, and standalone live data collection.

## Folder Map

- `core/contracts/` — Shared Pydantic schemas, enums, path helpers (`QUAT_DATA_ROOT`), config loaders.
- `ml/data_processing/` — Kotak v2 Silver ETL (`kotak_v2.py`), pricing/Greeks kernels, synthetic loader (`synthetic_loading/`).
- `ml/training/` — Volatility & forecasting models (`har_rv_h1`, `har_rv_h5`, `har_rv_h21`).
- `ml/evaluation/` — EOD backtest engine (`backtest/`), stress/stat analytics, orchestration pipelines (`pipelines/`).
- `backend/collector/` — **Standalone** EC2 live market-data collector (Kotak Neo WS + REST, Black-76, quality report, cron scripts).
- `backend/broker/` — Kotak Neo read-only adapter (`kotak/`) and L1 spread sampler/calibrator (`spreads/`).
- `backend/paper/` — Paper broker, replay harness, smoke strategy, intraday sequential research stack.
- `backend/api/` — Read-only FastAPI dashboard API (GET-only endpoints).
- `frontend/` — Vite + React + TypeScript + ECharts dashboard UI.
- `scripts/` — Thin CLI entrypoints (`check.py`, `run_dashboard.py`, `run_kotak_paper.py`, `log_spreads.py`, `backfill_nifty_1min.py`).
- `configs/` — Versioned YAML domain, model, strategy, adapter, and dashboard configs.
- `tests/` — Unit, integration, stress, and architecture guard tests.
- `docs/` — Research notes and architecture documentation.

## Dependency Rules

Enforced by `tach.toml` and `tests/architecture/test_layer_dependencies.py`:

- `core` imports **nothing** internal (`ml`, `backend`, `scripts`, `tests`).
- `ml` imports **only** `core` (+ intra-`ml`). Never `backend`.
- `backend` imports `core` and `ml` (+ intra-`backend`).
- `backend/collector/` imports **zero** internal packages (must run standalone when copied to EC2).
- No legacy top-level package imports (`contracts`, `data_loading`, `data_processing`, `models`, `backtest`, `pipelines`, `ec2_collector`, `adapters_kotak`, `spreads`, `paper_runner`, `dashboard_api`).

## Key Commands (Windows PowerShell)

- Lint: `.venv\Scripts\python.exe -m ruff check .`
- Boundaries: `.venv\Scripts\python.exe -m tach check`
- Types (library packages): `.venv\Scripts\python.exe -m mypy core ml backend/broker backend/paper backend/api`
- Tests: `.venv\Scripts\python.exe -m pytest -q`
- Collector tests: `.venv\Scripts\python.exe -m pytest backend/collector/tests/test_collector.py -q`
- Frontend build: `npm.cmd --prefix frontend run build`
- Full gate: `.venv\Scripts\python.exe scripts/check.py --all`

## Hard Boundaries & Safety

- **Paper mode & data collection only:** No real order placement, modification, or cancellation code anywhere (`place_order`, `modify_order`, `cancel_order` are forbidden).
- **Read-only API:** `backend/api/` exposes strictly `GET` endpoints (only exception: `POST /auth/login` and `POST /auth/logout` to issue/clear the `HttpOnly` cookie for private SSE).
- **No secrets in git:** Never commit, read, or print `.env`, `backend/collector/.env`, `C:\quat_data\secrets\*`, or `data/kotak_session.json`.
- **External data root:** Local research data lives outside the repo at `QUAT_DATA_ROOT` (`C:\quat_data`). Do not change data paths or Parquet schemas without explicit approval.
- **EC2 collector isolation:** Live collector runs on `ubuntu@3.7.73.143:~/ec2_collector/` (1 GB RAM, IST). Never deploy or restart during market hours (`09:10–15:47 IST`). Sync only `backend/collector/` with trailing slash via `rsync` (excluding `.env`, `.venv`, `data/`, `logs/`, `__pycache__/`).
