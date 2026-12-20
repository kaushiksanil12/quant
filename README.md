# NSE Equity Derivatives Quant Research & Backtesting System (Stage 1)

Microservice-modular quantitative research, volatility forecasting, and event-driven end-of-day (EOD) backtesting framework for NIFTY 50 index options and futures, written in **Python 3.12** with isolated domain services communicating solely through shared **Arrow/Pydantic `contracts/`** and stateless `rust_bridge.py` ports for one-service-at-a-time **Rust (PyO3)** replacement.

> **SYNTHETIC DATA NOTICE:** Unless backed by verified historical NSE data, all synthetic data outputs (`SyntheticDataLoader`) demonstrate pipeline mechanics only and are **not evidence of trading edge**. In addition, all transaction cost and slippage rates in [`backtest/configs/costs.yaml`](backtest/configs/costs.yaml) carry `is_placeholder: true` and must be verified against official circulars before trusting net PnL figures.

---

## Quick Setup (`uv` + Python 3.12)

```powershell
# Install Python 3.12 and sync project + dev dependencies (Polars, DuckDB, NumPy/SciPy, Pydantic v2, pytest, Hypothesis, ruff, mypy)
uv python install 3.12
uv sync
```

Verify the full codebase quality gate (lint, strict typecheck, and complete test suite including AST service-isolation tests, Rust backend parity checks, Hypothesis property suites, and statistical/stress tests):

```powershell
# Single-command check (cross-platform)
uv run --no-sync python scripts/check.py

# Or via Makefile targets
make check
```

Individual checks:

```powershell
uv run --no-sync ruff check .
uv run --no-sync mypy .
uv run --no-sync pytest -v
```

---

## Microservice Architecture & Swapping Services to Native Rust

Every functional domain lives in its own loosely coupled folder owning both its implementation and local `configs/`, importing **only** `contracts/` and itself (enforced by [`tests/unit/test_service_boundaries.py`](tests/unit/test_service_boundaries.py)):

```text
quat/
├── contracts/                  # Shared wire schemas (Pydantic v2 / PyArrow / Polars), Protocol ports & rust_abi.py
├── data_loading/               # Service 1: Archive downloading, OLD/UDiFF bhavcopy, spot/VIX, reference tables, Parquet cache
│   ├── bhavcopy/               # formats.py, loader.py (DuckDB 'bhavcopy_eod'), spot.py
│   ├── configs/bhavcopy.yaml   # Format headers, cutover date, unit rules, proxy spreads & quality thresholds
│   ├── reference/              # Point-in-time CSV tables (2015+, marked PLACEHOLDER / TODO)
│   ├── downloader.py           # Public nsearchives.nseindia.com downloader
│   ├── service.py & rust_bridge.py
├── data_processing/            # Service 2: Black-76 pricing, IV solver, Greeks, chain features & 7-gate QA audit
│   ├── configs/processing.yaml # Pricing, IV solver tolerances, liquidity filters, CM-30D config
│   ├── pricing.py, chain_features.py, quality.py
│   ├── service.py & rust_bridge.py
├── models/                     # Service 3: Realized vol estimators, HAR-RV, baselines, purged walk-forward & ALL model/strategy configs
│   ├── configs/                # strategy.yaml & model.yaml stored directly alongside models
│   ├── realized_vol.py, har_rv.py, baselines.py, walk_forward.py, evaluate.py
│   ├── service.py & rust_bridge.py
├── backtest/                   # Service 4: Event-driven t+1 simulator, portfolio, hedging, expiry, margin, costs & analytics
│   ├── configs/costs.yaml      # Versioned effective-date cost & slippage rates (2015+)
│   ├── portfolio/, risk_costs/, analytics/, engine.py
│   ├── service.py & rust_bridge.py
├── pipelines/                  # Composition root wiring services via contracts/ ports (backtest_runner, real_data_validation, synthetic_rv_pipeline)
├── scripts/                    # Thin CLI wrappers: check.py, download_nse_data.py, validate_real_data.py, run_backtest.py, run_synthetic_rv.py
├── data/raw/                   # Gitignored raw NSE downloads & _parquet_cache (non-package data directory)
├── tests/                      # unit/, integration/, properties/, stress/
└── docs/                       # data_sources.md & rust_cpp_port.md
```

Each service reads `backend_mode: "python" | "rust" | "auto"` (or env overrides `NSE_RUST_BACKEND` / `NSE_RUST_DATA_PROCESSING` / `NSE_RUST_MODELS` / `NSE_RUST_BACKTEST` / `NSE_RUST_DATA_LOADING`) through [`contracts/rust_abi.py`](contracts/rust_abi.py). Once Python modeling is tested, a single compiled `nse_rust_<service>` PyO3 module swaps cleanly behind the same contract and passes [`verify_array_kernel_parity`](contracts/rust_abi.py).

---

## Running Downloads, Validation & Backtests

```powershell
# 1) Fetch public NSE F&O bhavcopies, NIFTY 50 spot closes, & India VIX (e.g., 2015 to latest)
uv run --no-sync python scripts/download_nse_data.py --start-date 2015-01-01 --end-date 2026-12-18

# 2) Validate real NSE dataset (ATM IV vs India VIX, stress windows, & forward_source mix)
uv run --no-sync python scripts/validate_real_data.py --bhavcopy-dir data/raw/fo --spot-csv data/raw/nifty_spot.csv --vix-csv data/raw/india_vix.csv

# 3) Run end-to-end EOD strategy backtest (real bhavcopy or synthetic)
uv run --no-sync python scripts/run_backtest.py --data-source bhavcopy --bhavcopy-dir data/raw/fo --spot-csv data/raw/nifty_spot.csv --output-dir artifacts/bhavcopy_bt
uv run --no-sync python scripts/run_backtest.py --data-source synthetic --output-dir artifacts/backtest

# 4) Standalone HAR-RV purged walk-forward synthetic run
uv run --no-sync python scripts/run_synthetic_rv.py
```

When `--oos-forecasts` is omitted, [`pipelines/backtest_runner.py`](pipelines/backtest_runner.py) computes purged walk-forward HAR-RV out-of-sample forecasts first, runs the EOD event loop (signals generated at close of day `t`, filled at day `t+1` settlement or OHLC reference price adjusted for spread/size slippage), and writes Parquet + Markdown artifacts into `artifacts/backtest/`:

- `oos_rv_forecasts.parquet`: Purged OOS HAR-RV forecasts (`date`, `rv_forecast`, `fold_id`).
- `equity_curve.parquet`: Daily equity, Greek & hedge attribution, margin utilization, signal/skip/exit reasons.
- `trade_log.parquet`: Position-level gross/net PnL, entry/exit dates, ATM strike, point-in-time lot size, exit reason.
- `cost_breakdown.parquet`: Itemized fill-level slippage, brokerage, STT, NSE txn fees, SEBI turnover fee, stamp duty, and GST.
- `metrics.parquet`: Paired `GROSS` vs `NET` Sharpe, Sortino, max drawdown, Calmar, CAGR, win rate, profit factor, and exposure.
- `rejected_orders.parquet`: Pre-trade risk/margin rejections with utilization ratios and reasons.
- `summary_report.md`: Human-readable Gross vs Net performance and Greek attribution summary.

---

## Known Limitations & Pre-Live Checklist

1. **EOD Frequency Only**: Intraday gamma spikes, auction prints, and limit-order queue priority are not modeled.
2. **Approximate SPAN + Exposure Margin**: [`backtest/risk_costs/margin.py`](backtest/risk_costs/margin.py) approximates NSE SPAN + exposure rather than replaying full PRISMA risk arrays.
3. **Synthetic Data Caveat**: [`data_loading/synthetic.py`](data_loading/synthetic.py) validates pipeline causality/accounting only and is **not evidence of live market edge**.
4. **Placeholder Cost & Reference Tables**: Rates in [`backtest/configs/costs.yaml`](backtest/configs/costs.yaml), rules in [`data_loading/configs/bhavcopy.yaml`](data_loading/configs/bhavcopy.yaml), and CSV schedules in [`data_loading/reference/`](data_loading/reference/) carry explicit `PLACEHOLDER` / `TODO` markers and must be verified against official NSE/SEBI/RBI circulars before live sizing.

## Documentation Index

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Complete system architecture diagram, microservice dependency rules, end-to-end dataflow, event-loop workflow diagrams, math specs, and Rust swap lifecycle.
- [`docs/rust_cpp_port.md`](docs/rust_cpp_port.md) — Hot-path Python signatures, Arrow/array memory layouts, proposed Rust (PyO3) & C++20 signatures, and numerical parity test plan.
- [`docs/data_sources.md`](docs/data_sources.md) — Legacy vs UDiFF NSE F&O Bhavcopy schema guide and point-in-time rules for lot sizes, expiry dates, and corporate actions.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Automated CI workflow running `ruff`, `mypy`, and `pytest` on every push and pull request.
