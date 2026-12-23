# NSE Equity Derivatives Quant Research & Read-Only Dashboard

Microservice-modular quantitative research, volatility forecasting, event-driven end-of-day (EOD) backtesting, and **strictly read-only research dashboard** for NIFTY 50 index options and futures.

> **SYNTHETIC DATA & PLACEHOLDER COST NOTICE:** Synthetic fixtures (`SyntheticDataLoader`, `fixture_*` runs) demonstrate pipeline and UI mechanics only and are **not evidence of trading edge**. Rates in [`configs/domain/costs.yaml`](configs/domain/costs.yaml) carry `is_placeholder: true` and must be verified against official NSE/SEBI/RBI circulars before trusting net PnL figures.

---

## Dashboard Setup & Quick Start (`uv` + `npm`)

```powershell
# 1. Install pinned Python 3.12 dependencies (exact pins in pyproject.toml + uv.lock)
uv python install 3.12
uv sync --locked

# 2. Install pinned frontend dependencies (exact pins in frontend/package.json + package-lock.json)
npm --prefix frontend ci

# 3. Start read-only FastAPI backend (127.0.0.1:8000) + Vite frontend (127.0.0.1:5173) together
uv run --no-sync python scripts/run_dashboard.py --ensure-fixtures
```

Single-command verification (Python + Frontend + Coverage + Bundle Report + Playwright E2E + non-blocking Audits):

```powershell
uv run --no-sync python scripts/check.py --all --audit
# Or targeted:
uv run --no-sync python scripts/check.py              # ruff + mypy + tach + pytest
npm --prefix frontend run test:coverage              # vitest + fast-check + v8 coverage
npm --prefix frontend run bundle:report              # chunk budgets
npm --prefix frontend run test:e2e                   # Playwright + axe-core checks
node frontend/scripts/capture_screenshots.mjs        # regenerate docs/screenshots/*.png
uv run --no-sync python scripts/acceptance.py --run-id monthly_baseline
```

---

## Dashboard Architecture (Read-Only, Isolated)

```mermaid
flowchart LR
  subgraph Data["QUAT_DATA_ROOT / Fixtures (Parquet + YAML)"]
    GOLD["gold/runs/* (equity, trades, costs, metrics, stress, grid)"]
    MOD["gold/models/* (oos_rv_forecasts, walk_forward_metrics)"]
    SIL["silver/quality/* (daily_quality_report, quality_anomalies)"]
    CFG["configs/dashboard/runs.yaml + costs.yaml + w2_preregistered_paper.yaml"]
  end

  subgraph API["dashboard_api/ (FastAPI · GET-only · 127.0.0.1:8000)"]
    VAL["Schema Validator (15 TableSchemaSpec contracts)"]
    DB["DuckDB (:memory:) + assert_readonly_sql()"]
    DS["Min/Max Downsampler + Query Cache"]
  end

  subgraph UI["frontend/ (React 18 + TS strict + Vite · 127.0.0.1:5173)"]
    SHELL["AppShell + Non-Dismissible HonestyBanners + ErrorBoundary"]
    CHARTS["ChartFrame (Lightweight Charts) + EChartFrame (Apache ECharts)"]
    VIEWS["10 Lazy-Loaded Views (Overview .. Paper Trading)"]
  end

  GOLD & MOD & SIL & CFG --> VAL --> DB --> DS --> SHELL --> VIEWS --> CHARTS
```

- **Isolation:** `dashboard_api/` imports **only** `contracts/` (enforced by `tach.toml` and AST tests). Zero order-execution imports or broker modules exist in the dashboard or frontend.
- **Read-only guarantees:** GET routes only (with deliberate-break POST test), `assert_readonly_sql()` allowlist on DuckDB queries, strict localhost binding (`127.0.0.1`), strict CORS allowlist (`allow_credentials=False`, `allow_methods=["GET"]`), and config-only file path resolution (path-traversal tested).

---

## Pointing the Dashboard at a Run Folder (`configs/dashboard/runs.yaml`)

Each entry maps a `run_id` to an artifact directory (`${QUAT_DATA_ROOT}` expands from the environment, defaulting to `<repo>/var`):

```yaml
schema_version: "1.0.0"
default_run_id: "monthly_baseline"
cors_origins:
  - "http://localhost:5173"
  - "http://127.0.0.1:5173"
runs:
  - id: "monthly_baseline"
    name: "Monthly Baseline (Bhavcopy 2015–2026)"
    kind: "backtest" # or "paper"
    folder: "${QUAT_DATA_ROOT}/gold/runs/monthly_baseline__c785edfc"
    forecasts_dir: "${QUAT_DATA_ROOT}/gold/models/har_rv_h21__89262ac6"
    quality_path: "${QUAT_DATA_ROOT}/silver/quality/daily_quality_report.parquet"
    costs_yaml_path: "configs/domain/costs.yaml"
    is_synthetic: false
    sample_status: "HISTORICAL_ARCHIVE_SPENT_EXPLORATORY"
    holdout_start: "2025-12-19"
    holdout_end: "2026-12-18"
    label_horizon_days: 21
    purge_days: 21
    embargo_days: 21
```

See [`docs/artifact_schemas.md`](docs/artifact_schemas.md) for every Parquet file and column validated by the API, and [`docs/adding_a_view.md`](docs/adding_a_view.md) to add a new view or chart.

---

## Read-Only API Endpoints (`GET` Only)

| Endpoint | Purpose |
|---|---|
| `GET /health` | API health check and read-only disclaimer |
| `GET /runs` | Configured backtest, holdout, fixture, and paper runs |
| `GET /runs/{id}/summary` | Headline metrics, sample sizes, bootstrap CIs, DSR table, banners |
| `GET /runs/{id}/equity` | Downsampled equity curve, drawdown, rolling Sharpe, margin, skipped days |
| `GET /runs/{id}/trades` | Paginated trades anchored at `t+1` fill dates (with signal dates) |
| `GET /runs/{id}/trades/{trade_id}` | Single-trade timeline, fills, itemized costs, Greek attribution |
| `GET /runs/{id}/fills` | Paginated per-fill `cost_breakdown.parquet` rows |
| `GET /runs/{id}/features` | Daily options/futures features with alias resolution |
| `GET /runs/{id}/forecasts` | Purged OOS volatility forecasts strictly anchored at the date MADE |
| `GET /runs/{id}/attribution` | Cumulative & yearly Greek attribution + cost breakdown by type |
| `GET /runs/{id}/parameter-grid` | Parameter sensitivity grid (explicitly flagged IN-SAMPLE) |
| `GET /runs/{id}/cost-sensitivity` | Cost & slippage multiplier sensitivity table |
| `GET /runs/{id}/stress` | Stress-scenario replay shocks & post-shock margin status |
| `GET /runs/{id}/rejected-orders` | Pre-trade margin rejection log |
| `GET /runs/{id}/quality` | Daily quality-gate summary, failure rates, cache freshness |
| `GET /runs/{id}/quality/anomalies` | Filtered/paginated `quality_anomalies.parquet` explorer |
| `GET /runs/{id}/paper/status` | Display-only kill-switch criteria, realized vs placeholder spreads, comparison |
| `GET /runs/{id}/reports` | Allow-listed Markdown report filenames inside the run folder |
| `GET /runs/{id}/reports/{name}` | Read one allow-listed Markdown report (traversal-blocked) |

---

## Dashboard Screenshots (Generated From Fixture Runs)

> Generated from deterministic synthetic fixtures (`fixture_standard` / `fixture_paper`) via `node frontend/scripts/capture_screenshots.mjs`. Not real trading performance.

| 1. Overview | 2. Strategy Chart |
|---|---|
| ![Overview](docs/screenshots/01_overview.png) | ![Strategy](docs/screenshots/02_strategy.png) |
| 3. Volatility Forecast | 4. Equity & Risk |
| ![Volatility](docs/screenshots/03_volatility.png) | ![Equity & Risk](docs/screenshots/04_equity_risk.png) |
| 5. Trade Inspector | 6. Attribution |
| ![Trade Inspector](docs/screenshots/05_trade_inspector.png) | ![Attribution](docs/screenshots/06_attribution.png) |
| 7. Market Structure | 8. Robustness |
| ![Market Structure](docs/screenshots/07_market_structure.png) | ![Robustness](docs/screenshots/08_robustness.png) |
| 9. Data Quality | 10. Paper Trading |
| ![Data Quality](docs/screenshots/09_data_quality.png) | ![Paper Trading](docs/screenshots/10_paper_trading.png) |

---

## Known Limitations

1. **EOD data only:** Intraday gamma spikes, auction prints, bid-ask dynamics, and order-queue priority are not modeled.
2. **Placeholder spreads and costs:** Statutory rates and proxy option/futures spreads in [`configs/domain/costs.yaml`](configs/domain/costs.yaml) carry `is_placeholder: true` pending measured live L1 quote calibration.
3. **Approximate SPAN + exposure margin:** Margin utilization approximates NSE SPAN + exposure rather than replaying official NSE Clearing PRISMA risk arrays.
4. **Post-hoc strategy selection:** Weekly candidate `W2` was formulated after observing `W1` weak years (`2021`, `2023`); parameter grid peaks are IN-SAMPLE only.
5. **Already-inspected holdout:** The 2025-12-19 to 2026-12-18 holdout window has already been viewed across earlier research runs. Only forward, pre-registered paper data is untouched.
6. **Research results only:** This dashboard displays historical research artifacts and simulated paper logs — **not live market data, order execution, or investment advice**.
7. **Real-data dashboard gaps:** `silver/daily_features/` is not yet materialized for real runs, `w1_weekly`/`w2_weekly` lack standalone stress/cost/grid sidecar Parquets, and `pcr_volume`/annualized basis/expiry-cycle columns are absent from the current `daily_features` schema.

## What to Verify Before Trusting Any Number

- [ ] **Cost rates:** Reconcile brokerage, STT (incl. Oct 2024 & Apr 2026 revisions), exchange charges, SEBI fee, stamp duty, and GST in `configs/domain/costs.yaml` against broker contract notes and circulars.
- [ ] **Lot sizes:** Verify point-in-time contract-series lot sizes (incl. the Dec 2025 revision from 75 → 65) against NSE circulars.
- [ ] **Expiry rules:** Verify weekly/monthly expiry weekdays, cutover dates, and holiday shifts in `configs/reference/`.
- [ ] **Spread measurements:** Replace placeholder 15 bps options / 1 bps futures spreads with live logged L1 bid/ask spreads (`spreads/`).
- [ ] **Data freshness:** Confirm Parquet cache manifest version, `daily_quality_report.parquet` degraded days, and missing-day counts match the expected archive dates.
- [ ] **Sample size:** Treat any run or cell with fewer than 100 trades (flagged by the low-sample chip) as inconclusive; inspect bootstrap CIs and DSR across multiple variance assumptions.

---

## Intraday Sequential Paper Stack & Standalone EC2 Collector (`v2`)

The repo now also includes a **strictly paper-mode** intraday sequential NIFTY F&O stack (`₹10,000` capital, `lot_size = 65`, long-only) and a **100% standalone** cloud collector (zero imports from the main repo, zero order-execution code):

- **[`paper_runner/intraday/`](paper_runner/intraday/)** — 4-layer research architecture:
  - `costs.py`: `2026-04-01` statutory rates + dual brokerage logging (`₹0/order` API vs `₹20/order` stress) + L8 `5×5` book walking, book pressure, and OFI helpers.
  - `vol_filter.py`: 1-day intraday `har_rv_h1` (5-min realized variance) + weekly ATM IV cheapness gate (`RV_hat_h1 / weekly_ATM_IV > 1.0`).
  - `direction_model.py`: Triple-Barrier labeling, 6-feature builder, Purged Walk-Forward CV (1-day embargo), L2 Logistic Regression, and Platt scaling.
  - `ev_gate.py`: Cost-aware EV gate (`E[Net P&L] > 0` under `2×` spread stress) + paper state machine (`max 2 trades/day`, `-₹500` kill-switch, `<= ₹140` premium, spread filter).
  - `validation.py`: Deflated Sharpe Ratio (DSR) + gated 3-state walk-forward HMM stub.
- **Historical 1-min backfill & `har_rv_h1` training:**
  ```powershell
  # Backfill max available NIFTY 50 1-min spot candles from Kotak Neo (token-only, 5-day chunks)
  $env:QUAT_DATA_ROOT='C:\quat_data'
  uv run --no-sync python scripts/backfill_nifty_1min.py --chunk-days 5 --max-days-back 3650

  # Resample to 5-min bars and run strictly causal walk-forward har_rv_h1 training
  uv run --no-sync python scripts/train_har_rv_h1.py
  ```
  Verified on `2021-12-24` → `2026-12-22` (`463,844` 1-min bars → `93,270` 5-min bars, `979` OOS days): `har_rv_h1` beats EWMA & Naive (`RMSE 0.034491` vs `0.036081` / `0.038734`; `QLIKE 0.242492` vs `0.257879` / `0.330435`).
- **[`ec2_collector/`](ec2_collector/README.md)** — Standalone v2 Kotak Neo L8 (`5×5` depth) collector for EC2 (`ap-south-1`):
  - Writes strictly to `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/{ticks_v2.parquet, gaps.jsonl, quality_report.json}` (never mixes with legacy 35-col rows).
  - Captures two nearest weekly expiries (no DTE filter), nearest future, `Nifty 50`, `India VIX`, and sticky CE/PE priced `₹10–₹80` plus `±100 pts` ATM.
  - Inline Black-76 forward-price IV/Greeks with `greeks_status`, `risk_free_rate`, and `pricing_model_version`; separate `1min` candle backfill (`microstructure_usable=False`); dated NSE CAS 2.0 `market_hours.yaml` (eff. `2026-12-07`: `15:30` expiring index, `15:45` non-expiring, `15:47` stop).
  - Fully unattended Mon–Fri IST cron via `bash ~/ec2_collector/install_cron.sh` (`NEO_TOTP_SECRET` in `chmod 600 .env`; weekend/holiday auto-skip).
  - Offline legacy recompute: `python3 ec2_collector/recompute_iv_black76.py --input <old_ticks.parquet>`.
  - Tests: `uv run --no-sync pytest ec2_collector/tests/test_collector.py -v`.

---

## Core Research Framework Commands & Docs

```powershell
# Download NSE archives, validate against India VIX, run backtest, or standalone HAR-RV
uv run --no-sync python scripts/download_nse_data.py --start-date 2015-01-01 --end-date 2026-12-18
uv run --no-sync python scripts/validate_real_data.py
uv run --no-sync python scripts/run_backtest.py --data-source synthetic
uv run --no-sync python scripts/run_synthetic_rv.py
```

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — System architecture, service boundaries, and Rust/PyO3 swap path.
- [`docs/artifact_schemas.md`](docs/artifact_schemas.md) — All 15 Parquet schemas validated by `dashboard_api`.
- [`docs/adding_a_view.md`](docs/adding_a_view.md) — Guide for adding a read-only chart or view.
- [`docs/data_sources.md`](docs/data_sources.md) — Old vs UDiFF Bhavcopy formats & point-in-time reference rules.
- [`docs/rust_cpp_port.md`](docs/rust_cpp_port.md) — Rust/C++20 hot-path port specifications and parity plan.
- [`docs/paper_trading_preregistration.md`](docs/paper_trading_preregistration.md) — Pre-registered W2 paper-trading stop rules.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Automated Python + Frontend + E2E + audit CI pipeline.
