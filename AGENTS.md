# AGENTS.md

NIFTY options quantitative research, backtesting, paper trading, live read-only dashboard, and standalone EC2 data collection.

## Folder Map

- `core/contracts/` — Shared Pydantic schemas, enums, path helpers (`QUAT_DATA_ROOT`), config loaders.
- `ml/collector/` — **Standalone** EC2 live market-data collector (Kotak Neo WS + REST, Black-76, quality report, cron & S3 upload scripts).
- `ml/data_processing/` — Kotak v2 Silver ETL (`kotak_v2.py`), causal `intraday_v2` features/dataset, exit dataset, display-only HAR-RV volatility loader, S3 sync helper, pricing/Greeks kernels, synthetic loader (`synthetic_loading/`).
- `ml/training/` — Volatility & forecasting models (`train_har_rv.py`, `har_rv`, `entry_logreg.py`, `ablation_dsr.py`, deterministic bundle `artifacts.py`).
- `ml/evaluation/` — EOD backtest engine (`backtest/`), stress/stat analytics, orchestration pipelines (`pipelines/`).
- `backend/broker/` — Kotak Neo read-only adapter (`kotak/`) and L1 spread sampler/calibrator (`spreads/`).
- `backend/live_feed/` — In-process read-only Kotak feed service (collector parser parity, non-blocking queue, health gate, replay, dual-session probe).
- `backend/paper/` — Paper broker, single-position restart-safe `paper_engine.py`, `live_tailer.py`, fail-closed `live_inference.py`, replay harness, legacy `intraday/` helpers.
- `backend/api/` — Read-only FastAPI dashboard API (`GET`-only endpoints + `POST /auth/login|logout` cookie auth for private `/live/*` SSE).
- `frontend/` — Vite + React + TypeScript + ECharts + Lightweight Charts terminal UI (Carbon & Chalk theme, 11 views).
- `scripts/` — Thin CLI entrypoints (`check.py`, `run_dashboard.py`, `sync_from_s3.py`, `build_intraday_dataset.py`, `train_har_rv.py`, `train_entry_logreg.py`, `backfill_option_candles.py`, `backfill_nifty_1min.py`, `test_two_sessions.py`, `log_spreads.py`, `run_kotak_paper.py`).
- `configs/` — Versioned YAML domain (`costs.yaml`, `costs_intraday_v2.yaml`), model, strategy, adapter, reference calendars, and dashboard configs.
- `tests/` — Unit, integration, stress, and architecture guard tests.
- `docs/` — Architecture, schemas, data sources, pre-registration, and Rust/C++ port docs.

## Dependency Rules

Enforced by `tach.toml` and `tests/architecture/test_layer_dependencies.py`:

- `core` imports **nothing** internal (`ml`, `backend`, `scripts`, `tests`).
- `ml` imports **only** `core` (+ intra-`ml`). Never `backend`.
- `backend` imports `core` and `ml` (+ intra-`backend`).
- `ml/collector/` imports **zero** internal packages (must run standalone when copied to EC2).
- No legacy top-level package imports (`contracts`, `data_loading`, `data_processing`, `models`, `backtest`, `pipelines`, `ec2_collector`, `adapters_kotak`, `spreads`, `paper_runner`, `dashboard_api`).

## Key Commands (Windows PowerShell)

- Lint: `.venv\Scripts\python.exe -m ruff check .`
- Boundaries: `.venv\Scripts\python.exe -m tach check`
- Types: `.venv\Scripts\python.exe -m mypy .`
- Tests: `.venv\Scripts\python.exe -m pytest -q`
- Collector tests: `.venv\Scripts\python.exe -m pytest ml/collector/tests/test_collector.py -q`
- Frontend build: `npm.cmd --prefix frontend run build`
- Full gate: `.venv\Scripts\python.exe scripts/check.py --all`
- Pull S3 data: `.venv\Scripts\python.exe scripts/sync_from_s3.py --bucket option-storage-bucket --run-backfill --run-dataset`

## Hard Boundaries & Safety

- **Paper mode & data collection only:** No real order placement, modification, or cancellation code anywhere (`place_order`, `modify_order`, `cancel_order` are forbidden).
- **Read-only API:** `backend/api/` exposes strictly `GET` endpoints (only exception: `POST /auth/login` and `POST /auth/logout` to issue/clear the `HttpOnly` cookie for private `/live/*` SSE).
- **No secrets in git:** Never commit, read, or print `.env`, `ml/collector/.env`, `C:\quat_data\secrets\*`, or `data/kotak_session.json`.
- **External data root:** Local research data lives outside the repo at `QUAT_DATA_ROOT` (`C:\quat_data`). Do not change data paths, legacy Parquet schemas, or `configs/domain/costs.yaml` without explicit approval.
- **EC2 collector isolation:** Live collector runs on EC2 (`~/ec2_collector/`, `t3.micro` 1 GB RAM, `ap-south-1`, IST, public IP rotates on restart). Cron runs `09:10` start, `15:47` stop, `16:05` S3 upload + byte-size-verified prune (`upload_to_s3.sh --prune-verified`). Never deploy or restart during market hours (`09:10–15:47 IST`). Sync only `ml/collector/` (excluding `.env`, `.venv`, `data/`, `logs/`, `__pycache__/`).
