# NIFTY Derivatives Quant Research, Paper Trading & Read-Only Dashboard

Layered quantitative research, volatility forecasting, event-driven EOD backtesting, intraday paper-mode research stack, standalone EC2 market-data collector, and a **strictly read-only Carbon & Chalk research terminal** for NIFTY 50 index options and futures.

Repository: [`https://github.com/kaushiksanil12/quant`](https://github.com/kaushiksanil12/quant)

> **HONESTY & SAFETY NOTICE:** Synthetic fixtures (`fixture_*` runs) demonstrate pipeline and UI mechanics only and are **not evidence of trading edge**. Legacy EOD schedules in [`configs/domain/costs.yaml`](configs/domain/costs.yaml) carry `is_placeholder: true` (preserved for historical reproducibility); verified intraday option rates live in [`configs/domain/costs_intraday_v2.yaml`](configs/domain/costs_intraday_v2.yaml) (`0.03553%` NSE options txn + IPFT, `0.15%` post-Budget-2026 STT, dual `₹0` base & `₹20/order` stress brokerage). **Paper mode & data collection only — zero real order placement, modification, or cancellation APIs exist anywhere in the repo.**

---

## Repository Layout

| Layer | Purpose |
|---|---|
| `core/contracts/` | Shared Pydantic schemas, enums, Arrow contracts, `QUAT_DATA_ROOT` helpers, YAML config base. Imports **nothing** internal. |
| `ml/collector/` | **100% standalone** EC2 Kotak Neo L8 (`5×5` depth) v2 collector, Black-76 IV/Greeks, `quality_report.py`, cron & S3 uploader (`upload_to_s3.sh`). Zero internal imports. |
| `ml/data_processing/` | Kotak v2 Silver ETL (`kotak_v2.py`), causal `intraday_v2` features & dataset builder (logs all Greeks/IV as diagnostic-only), exit dataset builder, display-only HAR-RV snapshot builder (`live_volatility.py`), `s3_sync.py`, Black-76 kernels, synthetic loader (`synthetic_loading/`). |
| `ml/training/` | Stage 1 HAR-RV log-space (`train_har_rv.py`, `intraday_rv.py`), Stage 3 CE/PE multinomial L2 LogReg (`entry_logreg.py`, `scikit-learn==1.10.0` + `scipy` temp scaling), ablation & Deflated Sharpe Ratio (`ablation_dsr.py`), deterministic bundle writer (`artifacts.py`). |
| `ml/evaluation/` | EOD event-driven backtest engine (`backtest/`), stress/stat analytics, orchestration pipelines (`pipelines/`). |
| `backend/broker/` | Read-only Kotak Neo adapter (`kotak/`) and L1 spread sampler/calibrator (`spreads/`). |
| `backend/live_feed/` | In-process read-only live feed service reusing `ml/collector/collect.py` parsing helpers read-only (queue, health gate, replay, dual-session probe). |
| `backend/paper/` | Paper broker, single-position restart-safe `paper_engine.py` (fixed exits, `N`-bar confirmation, spread gate, cooldown, degraded-feed exit), `live_tailer.py`, fail-closed `live_inference.py`, replay harness. |
| `backend/api/` | Read-only FastAPI dashboard API (`GET`-only endpoints + `POST /auth/login` / `/auth/logout` for `HttpOnly` cookie auth on private `/live/*` SSE). |
| `frontend/` | Vite + React 18 + TypeScript + ECharts + Lightweight Charts terminal UI (**11 views**, Carbon & Chalk Exchange Desk theme, `Instrument Sans` + `JetBrains Mono`). |
| `configs/` | Versioned domain (`costs.yaml`, `costs_intraday_v2.yaml`), model, strategy, adapter, reference NSE calendars (`2022–2026` verified holidays), and dashboard configs. |
| `scripts/` | Thin CLI entrypoints (see commands below). |
| `tests/` | Unit, integration, stress, and architecture guard tests (`tach.toml` + `test_layer_dependencies.py`). |

---

## Quick Start (`uv` + `npm`)

```powershell
# 1. Install locked Python 3.12 dependencies
uv python install 3.12
uv sync --locked

# 2. Install locked frontend dependencies
npm.cmd --prefix frontend ci

# 3. Start read-only FastAPI backend (127.0.0.1:8000) + Vite frontend (127.0.0.1:5173)
.venv\Scripts\python.exe scripts\run_dashboard.py --ensure-fixtures
```

*(In WSL bash, use `./.venv/Scripts/python.exe scripts/run_dashboard.py --ensure-fixtures`.)*

Quality gate & test commands:

```powershell
.venv\Scripts\python.exe scripts\check.py --all      # ruff + mypy + tach + pytest + frontend + Playwright E2E
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy .
.venv\Scripts\python.exe -m tach check
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest ml\collector\tests\test_collector.py -q
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
```

---

## Model Training Pipeline & Current Status

| Stage | Module | Status |
|---|---|---|
| **Stage 1: HAR-RV (`1m` / `5m` log-space, `h=1`)** | `ml/training/train_har_rv.py` | **Trained & verified** on `1,227` clean sessions (`2021-12-27` → `2026-12-22`, `git_dirty=False`, `fold0_train_n=252`). QLIKE **`0.31793`** (1m) / **`0.33167`** (5m), beating both `yesterday_rv` and `avg_22d_rv`. Wired into the dashboard **strictly as display only** (`cheapness_allow_entry=None`). |
| **Stage 2: `intraday_v2` Dataset Builder** | `ml/data_processing/intraday_v2_dataset.py` | **Ready & running.** Uses actual `ask` entry / `bid` exit, `+30% / -12% / 30m / 15:10 IST`, `250ms` latency, overlap uniqueness weights, verified `0.03553%` NSE costs (dual `₹0`/`₹20`), 8 causal baseline features + 5 candidates + **15 logged Greeks/IV diagnostic columns** (added to models only if post-cost OOS ablation/DSR improves). |
| **Stage 3: CE/PE Entry LogReg** | `ml/training/entry_logreg.py` | **Code complete — data-gated.** Runs in `PIPELINE_TEST_NOT_FOR_TRADING` mode below `125` usable days. Full training, calibration, ablation (`ablation_dsr.py`), and one-shot test happen once **~125 clean trading days** are collected. |
| **Paper Order Engine (Part A, Step 2)** | `backend/paper/paper_engine.py` | **Built & unit-tested.** Max 1 open position, tick-by-tick fixed exits, configurable `60s`/`300s` scan cadence, `N`-bar confirmation, spread gate, cooldown, feed-loss recovery exit, restart-safe persistence. |
| **Exit Model (Part B, Step 3–4)** | `ml/data_processing/exit_dataset.py` | Dataset builder done; `exit_ridge.py` trained **after** the entry model is validated OOS. |
| **HMM / LightGBM** | Planned | Deferred until entry LogReg baseline is validated on `>= 125` clean days. |

---

## Automated Daily Collection (EC2 → Private S3 → Local PC)

- **EC2 Collector ([`ml/collector/README.md`](ml/collector/README.md)):** Runs standalone at `~/ec2_collector/` (`t3.micro`, `ap-south-1`, `CRON_TZ=Asia/Kolkata`).
  - `09:10 IST` Mon–Fri — `start_daily.sh`
  - `15:47 IST` Mon–Fri — `stop_daily.sh` (self-stops, compacts `ticks_v2.parquet`, writes `quality_report.json`)
  - `16:05 IST` Mon–Fri — `upload_to_s3.sh --prune-verified` (byte-size verifies in S3 via IAM role, then prunes local `ticks_v2.parquet` and `parts/`)
- **Pull to PC anytime (no EC2 IP dependency):**
  ```powershell
  .venv\Scripts\python.exe scripts\sync_from_s3.py --bucket option-storage-bucket --run-backfill --run-dataset
  ```
- **Market-hours concurrent-session probe (read-only):**
  ```powershell
  .venv\Scripts\python.exe scripts\test_two_sessions.py
  ```

---

## Dashboard Views (11) & API Endpoints

**Views (keyboard shortcuts):** `Live market (L)`, `Overview (1)`, `Strategy chart (2)`, `Volatility (3)`, `Equity & risk (4)`, `Trade inspector (5)`, `Attribution (6)`, `Market structure (7)`, `Robustness (8)`, `Data quality (9)`, `Paper trading (0)`.

**Auth & Live Endpoints (private SSE via `HttpOnly` cookie):**
- `GET /auth/status`, `POST /auth/login`, `POST /auth/logout` *(sole non-GET routes)*
- `GET /live/health` (incl. `gaps_today`, market calendar session label), `GET /live/market` (up to 78 closed 5m bars), `GET /live/volatility` (display-only HAR-RV forecast + ATM IV + term slope), `GET /live/regimes`, `GET /live/stream` (SSE)

**Historical / Backtest Run Endpoints (`GET`-only):**
- `GET /health`, `GET /runs`, `GET /runs/{id}/summary`, `/equity`, `/trades`, `/trades/{trade_id}`, `/fills`, `/features`, `/forecasts`, `/attribution`, `/parameter-grid`, `/cost-sensitivity`, `/stress`, `/rejected-orders`, `/quality`, `/quality/anomalies`, `/paper/status`, `/reports`, `/reports/{name}`

---

## Core Research & Backfill Commands

```powershell
# Stage 1 HAR-RV log-space training (1m & 5m)
.venv\Scripts\python.exe scripts\train_har_rv.py --initial-train-days 273 --test-window-days 21 --step-days 21 --min-1m-bars 200

# Build intraday_v2 dataset from quality-passing ticks_v2 files
.venv\Scripts\python.exe scripts\build_intraday_dataset.py --require-quality-pass

# Update 1-min option candle backfill (token-only, atomic merge)
.venv\Scripts\python.exe scripts\backfill_option_candles.py --update

# Historical NIFTY 50 1-min spot backfill / synthetic EOD backtest / spreads
.venv\Scripts\python.exe scripts\backfill_nifty_1min.py --chunk-days 5 --max-days-back 3650
.venv\Scripts\python.exe scripts\run_backtest.py --data-source synthetic
.venv\Scripts\python.exe scripts\log_spreads.py
```

---

## Documentation Index

- [`AGENTS.md`](AGENTS.md) — Folder map, dependency boundaries, commands, and hard safety rules.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Layered architecture, dataflows, causality guarantees, and Rust/PyO3 boundaries.
- [`ml/collector/README.md`](ml/collector/README.md) — Standalone EC2 collector, cron, S3 backup, and local sync guide.
- [`docs/artifact_schemas.md`](docs/artifact_schemas.md) — All 15 Parquet schemas validated by `backend/api`.
- [`docs/adding_a_view.md`](docs/adding_a_view.md) — Guide for adding a read-only chart or view.
- [`docs/data_sources.md`](docs/data_sources.md) — Legacy vs UDiFF Bhavcopy formats & point-in-time reference rules.
- [`docs/rust_cpp_port.md`](docs/rust_cpp_port.md) — Rust/C++20 hot-path port specs and parity plan.
- [`docs/paper_trading_preregistration.md`](docs/paper_trading_preregistration.md) — Pre-registered W2 paper-trading stop rules.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Automated Python + Frontend + Playwright E2E + audit CI pipeline.
