# NSE Equity Derivatives Quant Research & Backtesting System (Stage 1)

Modular quantitative research, volatility forecasting, and event-driven end-of-day (EOD) backtesting framework for NIFTY 50 index options and futures, written in **Python 3.12** with stateless, pure-function hot paths designed for incremental migration to **Rust (PyO3)** or **C++20**.

> **SYNTHETIC DATA NOTICE:** Unless backed by verified historical NSE data, all synthetic data outputs (`SyntheticDataLoader`) demonstrate pipeline mechanics only and are **not evidence of trading edge**. In addition, all transaction cost and slippage rates in [`configs/costs.yaml`](configs/costs.yaml) carry `is_placeholder: true` and must be verified against official circulars before trusting net PnL figures.

---

## Quick Setup (`uv` + Python 3.12)

```powershell
# Install Python 3.12 and sync project + dev dependencies (Polars, DuckDB, NumPy/SciPy, Pydantic v2, pytest, Hypothesis, ruff, mypy)
uv python install 3.12
uv sync
```

Verify the full codebase quality gate (lint, strict typecheck, and complete test suite including property-based and statistical/stress tests):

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

## Running a Backtest & Volatility Pipeline

### End-to-End EOD Strategy Backtest

```powershell
# Synthetic baseline run
uv run --no-sync python scripts/run_backtest.py --data-source synthetic --output-dir artifacts/backtest --fill-price-mode SETTLE

# Real NSE F&O bhavcopy run (after populating raw CSV/ZIP files, spot CSV, configs/bhavcopy.yaml & data/reference/)
uv run --no-sync python scripts/run_backtest.py --data-source bhavcopy --bhavcopy-dir data/raw/fo --spot-csv data/raw/nifty_spot.csv --output-dir artifacts/bhavcopy_bt

# Real-data validation (ATM IV vs India VIX, stress coverage, & forward_source mix)
uv run --no-sync python scripts/validate_real_data.py --bhavcopy-dir data/raw/fo --spot-csv data/raw/nifty_spot.csv --vix-csv data/raw/india_vix.csv
```

When `--oos-forecasts` is omitted, `backtest.runner` computes purged walk-forward HAR-RV out-of-sample forecasts first, runs the EOD event loop (signals generated at close of day `t`, filled at day `t+1` settlement or OHLC reference price adjusted for spread/size slippage), and writes Parquet + Markdown artifacts into `artifacts/backtest/`:

- `oos_rv_forecasts.parquet`: Purged OOS HAR-RV forecasts (`date`, `rv_forecast`, `fold_id`).
- `equity_curve.parquet`: Daily equity, Greek & hedge attribution, margin utilization, signal/skip/exit reasons.
- `trade_log.parquet`: Position-level gross/net PnL, entry/exit dates, ATM strike, point-in-time lot size, exit reason.
- `cost_breakdown.parquet`: Itemized fill-level slippage, brokerage, STT, NSE txn fees, SEBI turnover fee, stamp duty, and GST.
- `metrics.parquet`: Paired `GROSS` vs `NET` Sharpe, Sortino, max drawdown, Calmar, CAGR, win rate, profit factor, and exposure.
- `rejected_orders.parquet`: Pre-trade risk/margin rejections with utilization ratios and reasons.
- `summary_report.md`: Human-readable Gross vs Net performance and Greek attribution summary.

### Standalone HAR-RV Purged Walk-Forward Run

```powershell
uv run --no-sync python scripts/run_synthetic_rv.py
```

Targeted test layers:

```powershell
uv run --no-sync pytest tests/unit -v
uv run --no-sync pytest tests/integration -v
uv run --no-sync pytest tests/properties -v
uv run --no-sync pytest tests/stress -v
```

---

## Project Structure

```text
quat/
├── configs/                  # Config schemas, YAML loader, strategy.yaml, costs.yaml & bhavcopy.yaml
├── data/
│   ├── bhavcopy/             # OLD & UDiFF parsers, BhavcopyLoader, IndexSpotLoader & IndiaVixLoader
│   ├── reference/            # Point-in-time CSV tables (lot sizes, expiry rules, holidays, RF rates)
│   ├── quality.py            # Per-load bhavcopy quality gate & Parquet anomaly reports
│   └── ...                   # MarketDataLoader interface, schemas, synthetic & Parquet loaders
├── features/                 # Vectorized Black-76 pricing, Greeks, IV solver & chain features
├── models/                   # Daily OHLC RV, purged walk-forward HAR-RV, baselines & evaluation
├── execution_interface/      # Stateless TradingSignal / OrderIntent / Risk & Router ports
├── backtest/
│   ├── engine.py             # Daily event-driven EOD loop
│   ├── runner.py             # End-to-end backtest orchestrator
│   ├── portfolio/            # positions.py, hedging.py, expiry.py
│   ├── risk_costs/           # margin.py, costs.py
│   └── analytics/            # metrics.py, attribution.py, statistics.py, stress.py
├── scripts/                  # CLI entrypoints: check.py, run_backtest.py, run_synthetic_rv.py, validate_real_data.py
├── tests/
│   ├── unit/                 # Schemas, configs, pricing extremes, synthetic generator
│   ├── integration/          # Feature causality, walk-forward, end-to-end backtester
│   ├── properties/           # Hypothesis invariant suites
│   └── stress/               # DSR, bootstrap, MC, parameter sensitivity, stress & edge cases
└── docs/                     # data_sources.md & rust_cpp_port.md
```

---

## Configuration Overview

1. **Strategy, Pricing, Risk & Walk-Forward ([`configs/strategy.yaml`](configs/strategy.yaml), schemas in [`configs/schemas.py`](configs/schemas.py))**
   - **Universe & Contract Spec**: Symbol `NIFTY`, NSE weekly/monthly expiries, tick size, and default lot size (overridable point-in-time via `LotSizeEffectiveRule` in [`backtest/engine.py`](backtest/engine.py)).
   - **Capital & Margin**: Starting capital `INR 25,00,000` (configurable), SPAN + exposure approximation parameters, short-straddle risk offset, utilization cap, and margin buffer.
   - **Pricing**: Black-76 on index futures/forward price `F` (`features/pricing.py`), configurable risk-free rate and dividend yield, spot-BS divergence diagnostics, vectorized Newton-Raphson + bisection IV solver.
   - **Baseline Strategy & Exits**: Short ATM straddle entered when `IV Rank > 70` and `(ATM IV - forecast RV) > threshold` inside the entry DTE window; exits at `50%` of max profit, `21` DTE exit trigger, or `2x` credit stop-loss; daily EOD futures delta-hedge when `|net_delta_lots|` breaches the configured band.
   - **Walk-Forward Validation**: Train window, test window, step size, and purge/embargo horizon `h` matching the option holding horizon.

2. **Versioned Transaction Costs & Slippage ([`configs/costs.yaml`](configs/costs.yaml), resolver in [`configs/loader.py`](configs/loader.py))**
   - Effective-dated cost regimes (`v1-placeholder-regime-a` through `2024-09-30`, `v2-placeholder-regime-b` from `2024-10-01`) covering GST (`gst_rate` over enumerated fee components), options & futures STT, exercise STT (`stt_exercise_intrinsic_rate`), exchange transaction charges, SEBI turnover fee, buyer-side stamp duty, brokerage schedule, and spread + square-root size-impact slippage.
   - **All rates currently carry explicit `PLACEHOLDER` / `TODO` markers.** Zero rates are hard-coded inside Python source files.

---

## Architecture & Data Flow

```text
  MarketDataLoader (data/loaders.py)
     ├─ SyntheticDataLoader (data/synthetic.py)  [Stage 1 default + runtime warning]
     ├─ ParquetDataLoader                        [Historical normalized Parquet]
     └─ BhavcopyLoader (data/bhavcopy/)          [Dual OLD + UDiFF CSV/ZIP + IndexSpotLoader + quality.py]
            │
            ▼  DERIVATIVE_TICK_POLARS_SCHEMA / ARROW_SCHEMA (data/schemas.py)
  Pricing & Chain Features (features/pricing.py, features/chain_features.py)
     ├─ Vectorized Black-76 price, Greeks (dF), Newton+bisection IV solver
     ├─ Liquidity/staleness filter, 30D constant-maturity IV & 25d skew
     ├─ Causal point-in-time rolling IV Rank / IV Percentile / realized vol / basis / PCR
     └─ Data-quality report + year-partitioned Parquet (DuckDB queryable)
            │
            ▼
  Volatility Forecasting (models/)
     ├─ Daily OHLC estimators: Close-to-Close, Parkinson, Garman-Klass (realized_vol.py)
     ├─ Purged Walk-Forward splitter with embargo = horizon h (walk_forward.py)
     └─ Fold-local OLS HAR-RV vs Naive/EWMA baselines -> OOS Parquet (har_rv.py, evaluate.py)
            │
            ▼
  Event-Driven EOD Backtest & Analytics (backtest/ & execution_interface/)
     ├─ Close(t): mark-to-market -> exit checks -> delta hedge band -> new entry signal
     ├─ Stateless interfaces: TradingSignal -> OrderIntent -> check_margin_pure -> RoutingDecision
     ├─ Execution(t+1): FillProvider (no same-day/future lookahead) + expiry cash settlement
     ├─ Versioned Cost Engine (`risk_costs/`) + Attribution & Metrics (`analytics/`)
     └─ Statistical & Stress Suite (`analytics/statistics.py`, `analytics/stress.py`):
           Deflated Sharpe, Block Bootstrap CIs, Monte Carlo trade reshuffle,
           Parameter grid fragility detector, Gap/Vol/Liquidity stress & 1x-2x cost sweep
```

---

## Known Limitations

1. **EOD Frequency Only**: Bars capture end-of-day OHLC and settlement prices. Intraday gamma spikes, intraday stop-loss breaches, auction prints, and limit-order queue priority are not modeled.
2. **Approximate SPAN + Exposure Margin**: [`backtest/risk_costs/margin.py`](backtest/risk_costs/margin.py) approximates exchange SPAN + exposure with percentage scans, OTM credit reduction, straddle offset, and wing capping — it does not replay NSE PRISMA/SPAN risk arrays or extreme short-option stress add-ons.
3. **Synthetic Data Caveat**: [`data/synthetic.py`](data/synthetic.py) simulates Black-76 chains with a stylized stochastic vol regime. Backtest Sharpe ratios, win rates, or drawdowns produced on synthetic data validate code causality and accounting conservation only and **cannot be interpreted as live market profitability**.
4. **Placeholder Fee Schedules**: All statutory taxes, NSE exchange fees, SEBI turnover fees, stamp duties, brokerage caps, and slippage coefficients in [`configs/costs.yaml`](configs/costs.yaml) are unverified placeholders.
5. **Placeholder Reference & Unverified Archive Headers**: Point-in-time CSV tables in [`data/reference/`](data/reference/) and raw format rules in [`configs/bhavcopy.yaml`](configs/bhavcopy.yaml) carry explicit `PLACEHOLDER` / `TODO` markers and must be verified against official NSE/RBI circulars and sample CSVs before running production research.

---

## Verification Checklist Before Trusting Backtest Results

- [ ] **Statutory & Broker Cost Audit**: Replace every `PLACEHOLDER` rate in [`configs/costs.yaml`](configs/costs.yaml) against current Union Budget / Finance Act circulars (STT on option sell & expiry exercise), NSE F&O fee circulars (transaction charges & clearing fees), SEBI turnover circulars, Indian Stamp Act rules, GST rules, and your executing broker's tariff schedule.
- [ ] **Slippage Calibration**: Calibrate `spread_fraction`, `size_impact_coeff`, `reference_liquidity_contracts`, and `min_slippage_ticks` using live or L1 tick depth snapshots for NIFTY weekly/monthly ATM options and near futures.
- [ ] **Point-in-Time Lot Size Schedule**: Populate `BacktestRunConfig.lot_size_schedule` with exact historical NSE NIFTY lot-size effective dates (`LotSizeEffectiveRule`) so multi-year backtests use true historical contract multipliers on each trade date.
- [ ] **NSE Trading Holidays & Expiry Calendar**: Supply the full historical and forward NSE clearing holiday set in `BacktestRunConfig.holidays` and verify weekday shifts for NIFTY weekly vs monthly expiries (see [`docs/data_sources.md`](docs/data_sources.md)).
- [ ] **Real Bhavcopy Ingestion & Corporate Actions**: Implement [`NSEBhavcopyLoader`](data/loaders.py) for `legacy` and `udiff` formats against verified raw headers, run strict unit parity checks, and re-run [`tests/integration/test_backtest.py`](tests/integration/test_backtest.py) causality truncation checks on real data.
- [ ] **Stress & Statistical Fragility Review**: Inspect parameter grid fragility (`depends_on_narrow_cell`), Deflated Sharpe Ratio adjusted for total trials evaluated, and `TAIL_CRASH_-10PCT_VOL+15_ILLIQUID` margin/drawdown impact under realistic leverage limits before moving to paper trading.

---

## Documentation Index

- [`docs/rust_cpp_port.md`](docs/rust_cpp_port.md) — Hot-path Python signatures, Arrow/array memory layouts, proposed Rust (PyO3) & C++20 signatures, and numerical parity test plan.
- [`docs/data_sources.md`](docs/data_sources.md) — Legacy vs UDiFF NSE F&O Bhavcopy schema guide and point-in-time rules for lot sizes, expiry dates, and corporate actions.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Automated CI workflow running `ruff`, `mypy`, and `pytest` on every push and pull request.
