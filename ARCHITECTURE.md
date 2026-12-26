# System Architecture, Workflows, and Dataflow Reference

This companion README explains the internal design of the **NSE Equity Derivatives Quant Research & Backtesting System (Stage 1)** in detail: its microservice boundaries, Apache Arrow / Pydantic wire contracts, end-to-end dataflows, causal workflows, mathematical kernels, and Rust (`PyO3`) migration path.

> **Important Research Guardrails**
> 1. **Synthetic Data Caveat**: Outputs from `SyntheticDataLoader` emit `SyntheticDataWarning` and demonstrate pipeline causality and accounting mechanics only — **never market edge**.
> 2. **Placeholder Regulatory & Reference Rates**: Fee schedules in [`configs/domain/costs.yaml`](configs/domain/costs.yaml) (`is_placeholder: true`), rules in [`configs/domain/bhavcopy.yaml`](configs/domain/bhavcopy.yaml), and point-in-time CSV tables in [`configs/reference/`](configs/reference/) carry explicit `PLACEHOLDER` / `TODO` markers and must be verified against official NSE, SEBI, and RBI circulars before live capital allocation.

---

## 1. Microservice Architecture & Dependency Rules

The codebase is organized as **four strictly isolated domain microservices** coordinated by thin composition pipelines (`ml/evaluation/pipelines/`) over a single shared wire-schema and port layer (`core/contracts/`). Sibling services **never import one another directly** — a rule enforced automatically by AST inspection in [`tests/architecture/test_layer_dependencies.py`](tests/architecture/test_layer_dependencies.py).

```mermaid
flowchart TB
    subgraph Entrypoints["Thin CLI & Verification Entrypoints"]
        CLI_DL["scripts/download_nse_data.py"]
        CLI_VAL["scripts/validate_real_data.py"]
        CLI_RV["scripts/run_synthetic_rv.py"]
        CLI_BT["scripts/run_backtest.py"]
        CLI_CHK["scripts/check.py (ruff + mypy + pytest)"]
    end

    subgraph Comp["Composition Root (ml/evaluation/pipelines/)"]
        P_VAL["ml/evaluation/pipelines/real_data_validation.py"]
        P_RV["ml/evaluation/pipelines/synthetic_rv_pipeline.py"]
        P_BT["ml/evaluation/pipelines/backtest_runner.py"]
    end

    subgraph Services["Isolated Domain Microservices (Zero Cross-Service Imports)"]
        direction LR
        S1["ml/data_processing/synthetic_loading/\nconfigs/bhavcopy.yaml + reference/*.csv\nservice.py + rust_bridge.py"]
        S2["ml/data_processing/\nconfigs/processing.yaml\nservice.py + rust_bridge.py"]
        S3["ml/training/\nconfigs/model.yaml + strategy.yaml\nservice.py + rust_bridge.py"]
        S4["ml/evaluation/backtest/\nconfigs/costs.yaml\nservice.py + rust_bridge.py"]
    end

    subgraph Shared["Shared Wire Contracts & Ports (core/contracts/)"]
        C_MD["core/contracts/market_data.py\nDERIVATIVE_TICK_ARROW_SCHEMA\nMarketDataLoader"]
        C_PR["core/contracts/processing.py\nPricingKernelPort\nDataQualityChecker"]
        C_MO["core/contracts/models.py\nTRADING_SIGNAL_ARROW_SCHEMA\nVolatilityForecasterPort"]
        C_EX["core/contracts/execution.py\nORDER_LEG_INTENT_ARROW_SCHEMA\nOrderRouter + CostConfig"]
        C_RS["core/contracts/rust_abi.py\nresolve_rust_backend\nverify_array_kernel_parity"]
    end

    subgraph RustOpt["Optional Stage-2 Native Rust PyO3 Crates"]
        R1["nse_rust_loading"]
        R2["nse_rust_processing"]
        R3["nse_rust_models"]
        R4["nse_rust_execution"]
    end

    CLI_DL --> S1
    CLI_VAL --> P_VAL
    CLI_RV --> P_RV
    CLI_BT --> P_BT

    P_VAL --> S1
    P_VAL --> S2
    P_RV --> S1
    P_RV --> S3
    P_BT --> S1
    P_BT --> S2
    P_BT --> S3
    P_BT --> S4

    S1 --> Shared
    S2 --> Shared
    S3 --> Shared
    S4 --> Shared
    Comp --> Shared

    S1 -. "mode=rust|auto" .-> R1
    S2 -. "mode=rust|auto" .-> R2
    S3 -. "mode=rust|auto" .-> R3
    S4 -. "mode=rust|auto" .-> R4
```

### Service Responsibilities & Local Config Ownership

| Package | Role & Responsibilities | Local Configs & Reference Files | Facade & Rust Bridge |
| :--- | :--- | :--- | :--- |
| [`core/contracts/`](core/contracts/) | Immutable Pydantic v2 models, 22-column derivative tick & signal/order Arrow schemas, `Protocol` ports (`MarketDataLoader`, `PricingKernelPort`, `DataQualityChecker`, `VolatilityForecasterPort`, `OrderRouter`), pure array helpers, and Rust ABI registry. Zero dependency on any domain package. | `core/contracts/config_base.py` (strict YAML loader & date window helper) | [`core/contracts/rust_abi.py`](core/contracts/rust_abi.py) |
| [`ml/data_processing/synthetic_loading/`](ml/data_processing/synthetic_loading/) | Public NSE archive downloader (`nsearchives.nseindia.com` + `PR*.zip` fallback), dual-format `legacy`/`udiff` F&O bhavcopy parsers, spot & VIX CSV loaders, point-in-time CSV reference lookups, idempotent year-partitioned Parquet cache (`_parquet_cache`), DuckDB SQL view (`bhavcopy_eod`), and synthetic Heston/rough-like chain generator. | [`configs/domain/bhavcopy.yaml`](configs/domain/bhavcopy.yaml), [`configs/reference/*.csv`](configs/reference/) | [`DataLoadingService`](ml/data_processing/synthetic_loading/service.py) -> `nse_rust_loading` |
| [`ml/data_processing/`](ml/data_processing/) | Vectorized Black-76 pricing, Newton-Raphson + bisection IV solver, spot-BSM divergence flags, Greeks, 7-gate bhavcopy data-quality audit, liquidity/staleness filter, constant-maturity 30D total-variance interpolation, 25-delta skew, causal rolling IVR/IVP/RV, PCR & futures OI buildup, and year-partitioned feature Parquet/DuckDB writer. | [`configs/domain/processing.yaml`](configs/domain/processing.yaml) | [`DataProcessingService`](ml/data_processing/service.py) -> `nse_rust_processing` |
| [`ml/training/`](ml/training/) | Near-futures rollover-safe OHLC RV estimators (Close-to-Close, Parkinson, Garman-Klass), HAR-RV (Corsi daily/weekly/monthly lags + ridge OLS in level or log space), naive & causal EWMA baselines, purged + embargoed walk-forward splitter with target-leakage detector, RMSE / QLIKE / Mincer-Zarnowitz evaluation, and strategy/model config ownership. | [`configs/model/model.yaml`](configs/model/model.yaml), [`configs/model/strategy.yaml`](configs/model/strategy.yaml) | [`ForecastModelService`](ml/training/service.py) -> `nse_rust_models` |
| [`ml/evaluation/backtest/`](ml/evaluation/backtest/) | Event-driven strictly `T+1` simulator, multi-leg & futures hedge tracker (`Short Straddle` extensible to strangle/condor), whole-lot delta-hedging, holiday-aware cash expiry settlement & futures roll, SPAN + exposure margin engine & shortfall rules, effective-date versioned statutory cost & spread/size slippage engine, Greek PnL attribution, statistical stability & stress sweeps. | [`configs/domain/costs.yaml`](configs/domain/costs.yaml) | [`BacktestService`](ml/evaluation/backtest/service.py) -> `nse_rust_execution` |
| [`ml/evaluation/pipelines/`](ml/evaluation/pipelines/) | Dependency-injection composition root assembling the isolated services for end-to-end backtests, real-data validation, and synthetic RV benchmarks. | Consumes configs via service facades | Orchestrates all backends |

---

## 2. End-to-End Dataflow & Wire Contracts

Data flows unidirectionally through four explicit contract boundaries. Neither features nor models nor backtester ever touch raw exchange CSV columns or global mutable state.

```mermaid
flowchart LR
    subgraph RawSources["Raw Inputs"]
        RAW_FO["NSE F&O Archives\nlegacy fo*.zip / UDiFF .zip"]
        RAW_IND["NSE Index CSV / PR*.zip\nNifty 50 Spot + India VIX"]
        RAW_SYN["SyntheticDataLoader\nSeeded EOD Options/Futures"]
    end

    subgraph S1_Work["1. data_loading"]
        PARSE["Format Auto-Detect\nlegacy vs udiff + column map"]
        PIT["Point-in-Time Enrich\nlot_sizes + expiry_rules + spot"]
        CACHE["Year-Partitioned Parquet\ndata/raw/fo/_parquet_cache\n+ DuckDB bhavcopy_eod"]
    end

    C1(["Contract 1\nDERIVATIVE_TICK_ARROW_SCHEMA\n22 validated columns"])

    subgraph S2_Work["2. data_processing"]
        QA["7-Gate Data Quality Audit\nduplicates, OHLC, settle/close,\nOI jump, parity, IV fail rate"]
        B76["Forward Resolve & Black-76\nFUTIDX -> PCP_IMPLIED -> CARRY\nIV Solver + Greeks"]
        FEATS["Liquidity Filter + Surface\nCM-30D Variance Interp + 25D Skew\nCausal IVR/IVP, RV, Basis, PCR, OI"]
    end

    C2(["Contract 2\nEnriched Chain\n+ Causal Daily Features\n+ daily_quality_report"])

    subgraph S3_Work["3. models"]
        RV_EST["Near-Futures OHLC RV\nClose-to-Close / Parkinson / Garman-Klass"]
        WF["Purged & Embargoed Walk-Forward\npurge >= h, embargo == h\nin-fold scaling + leak check"]
        HAR["HAR-RV vs Naive & EWMA\nRMSE + QLIKE + Mincer-Zarnowitz"]
    end

    C3(["Contract 3\nOOS_FORECAST_ARROW_SCHEMA\ndate, rv_forecast, fold_id"])

    subgraph S4_Work["4. backtest (Event Loop)"]
        SIG["Day t Close Signal Gen\nIVR > 70 & IV-RV > thresh\nDTE in [28, 45]"]
        ORD["TradingSignal -> OrderIntent\nORDER_LEG_INTENT_ARROW_SCHEMA\nPre-trade SPAN+Exposure Check"]
        SIM["Day t+1 Execution & Portfolio\nCash/PnL Conservation + Delta Hedge\nExpiry Settlement + Versioned Costs"]
    end

    C4(["Outputs (artifacts/)\noos_rv_forecasts.parquet\nequity_curve.parquet\ntrade_log.parquet\ncost_breakdown.parquet\nmetrics.parquet & rejected_orders.parquet\nsummary_report.md"])

    RAW_FO --> PARSE
    RAW_IND --> PIT
    PARSE --> PIT
    PIT --> QA
    QA --> CACHE
    CACHE --> C1
    RAW_SYN --> C1

    C1 --> B76
    B76 --> FEATS
    FEATS --> C2
    C1 --> RV_EST
    RV_EST --> WF
    WF --> HAR
    HAR --> C3

    C2 --> SIG
    C3 --> SIG
    SIG --> ORD
    ORD --> SIM
    SIM --> C4
```

### Wire Schema Summary

1. **Contract 1 — [`DERIVATIVE_TICK_ARROW_SCHEMA`](core/contracts/market_data.py) (22 columns)**:
   - Identification & contract metadata: `trade_date`, `symbol`, `contract_symbol`, `instrument_type` (`OPTIDX`/`FUTIDX`), `expiry_date`, `expiry_type` (`WEEKLY`/`MONTHLY`), `dte` (`int32`), `strike_price` (`float64`, nullable for futures), `option_type` (`CE`/`PE`, nullable for futures).
   - Prices & liquidity: `open`, `high`, `low`, `close`, `settle_price`, `bid`, `ask`, `volume_contracts`, `open_interest_contracts`, `oi_change_contracts`, `lot_size` (`int32`, point-in-time), `turnover_inr`, `underlying_spot`.
   - Validation gate: both Pydantic row-level `DerivativeTick` and vectorized NumPy/Arrow [`validate_tick_batch_arrays`](core/contracts/market_data.py) enforce `high >= max(open, close)`, `low <= min(open, close)`, `ask >= bid`, `lot_size > 0`, `dte >= 0`, and option-vs-futures nullability rules.

2. **Contract 2 — Enriched Chain, Daily Features & Quality Frames ([`ml/data_processing/chain_features.py`](ml/data_processing/chain_features.py))**:
   - **Enriched chain adds**: `forward_price`, `forward_source` (`FUTIDX` / `PCP_IMPLIED` / `CARRY_THEORETICAL`), `implied_vol`, `delta`, `gamma`, `theta_annual`, `theta_per_day`, `vega`, `vega_per_pct`, `spot_bs_diverges_flag`.
   - **Daily features include**: ATM strike/IV (`atm_iv`, `front_weekly_atm_iv`, `near_monthly_atm_iv`, `cm_30d_atm_iv`, `iv_term_slope`), 25-delta skew (`target_skew_25d`, `cm_30d_skew_25d`), causal trailing rank/percentile (`iv_rank`, `iv_percentile`, `cm_30d_iv_rank`, `cm_30d_iv_percentile`, `iv_rank_is_warm`), trailing RV (`rv_5d`, `rv_21d`, `rv_63d`), `iv_rv_spread`, `near_fut_basis_pts`, `fut_oi_buildup_regime`, CE/PE PCR (`OI` & `volume`), `rolling_21d_has_gap`.
   - **Quality diagnostics**: `iv_solver_failure_rate`, `dropped_liquidity_rows`, `retained_liquid_opt_rows`, `cm_30d_method`, `quality_status` (`OK` / `DEGRADED`).

3. **Contract 3 — [`OOS_FORECAST_ARROW_SCHEMA`](ml/training/evaluate.py) (3 columns)**:
   - Strictly out-of-sample walk-forward predictions: `date` (`date32`), `rv_forecast` (`float64`), `fold_id` (`int32`).

4. **Contract 4 — [`TRADING_SIGNAL_ARROW_SCHEMA`](core/contracts/models.py) & [`ORDER_LEG_INTENT_ARROW_SCHEMA`](core/contracts/execution.py)**:
   - `TradingSignal`: `signal_id`, `trade_date`, `action` (`ENTER_SHORT_STRADDLE`, `DELTA_HEDGE`, `EXIT_PROFIT_TARGET`, `EXIT_DTE`, `EXIT_STOP_LOSS`, `EXIT_MARGIN_SHORTFALL`, `EXPIRY_SETTLEMENT`, `HOLD`, `SKIP`), target expiry/strike, `iv_rank`, `atm_iv`, `forecast_rv`, `iv_rv_spread`, `net_delta_lots`, `reason`.
   - `OrderIntent` / `OrderLegIntent`: multi-leg atomic bundle verified by [`check_margin_pure`](core/contracts/execution.py) and [`route_order_intent_pure`](core/contracts/execution.py) before execution on day `t+1`.

---

## 3. Deep-Dive Working Explanation & Workflows

### Workflow A: Real NSE Archive Acquisition, Recovery & Validation

Running [`scripts/download_nse_data.py`](scripts/download_nse_data.py) and [`scripts/validate_real_data.py`](scripts/validate_real_data.py) executes the ingestion and verification lifecycle cleanly:

```mermaid
flowchart TD
    START(["Start Date Range\n2015-01-01 to 2026-12-18"]) --> LOOP["Weekday Requests on\nnsearchives.nseindia.com"]
    LOOP --> FO_DL["Download F&O Zip\nLegacy foDDMMMYYYY or UDiFF"]
    LOOP --> IND_DL["Download Index CSV\nind_close_all_DDMMYYYY.csv"]

    FO_DL --> MISS_CHECK{"Missing Weekday?"}
    IND_DL --> MISS_CHECK
    MISS_CHECK -- "Yes & --retry-missing" --> PR_FB["Fallback to NSE PR Zip\narchives/equities/bhavcopy/pr/PRddmmyy.zip\nRecover fo*.zip + Pr*.csv (Nifty 50 & VIX)"]
    MISS_CHECK -- "No / Holiday 404" --> RAW_DISK["Save Raw Files\ndata/raw/fo/*.zip + nifty_spot.csv + india_vix.csv"]
    PR_FB --> RAW_DISK

    RAW_DISK --> SYNC["BhavcopyLoader.sync_cache()\nChronological 25-file Batches"]
    SYNC --> FMT["Auto-Detect Schema\nlegacy vs udiff (cutover 2024-07-08)"]
    FMT --> QA7["Run 7-Gate Data Quality Audit\nml/data_processing/quality.py"]
    QA7 --> WRITE_PQ["Write Atomic Hive Parquet\ndata/raw/fo/_parquet_cache/year=YYYY/\n+ _quality/*.parquet"]

    WRITE_PQ --> DUCK["DuckDB Virtual View\nbhavcopy_eod"]
    DUCK --> VAL["ml/evaluation/pipelines/real_data_validation.py\nATM IV vs India VIX + March 2020/2022 + Forward Mix"]
    VAL --> REP(["artifacts/real_data_validation.md"])
```

**Key Mechanics Inside Ingestion & Quality Gating**:
1. **Strict Format Auto-Detection ([`ml/data_processing/synthetic_loading/bhavcopy/formats.py`](ml/data_processing/synthetic_loading/bhavcopy/formats.py))**: Compares archive headers against required `legacy` columns (`INSTRUMENT`, `SYMBOL`, `EXPIRY_DT`, `STRIKE_PR`, `OPTION_TYP`, `OPEN`..`SETTLE_PR`, `CONTRACTS`, `VAL_INLAKH`, `OPEN_INT`, `CHG_IN_OI`, `TIMESTAMP`) and 34-column `udiff` headers (`TradDt`, `TckrSymb`, `FinInstrmTp`, `XpryDt`, `StrkPric`, `OptnTp`, ..., `NewBrdLotQty`). Unrecognized schemas fail loudly. Legacy `VAL_INLAKH` converts via `* 100,000`, `FUTIDX` strikes normalize to `None`, and UDiFF `IDF`/`IDO` normalize to `FUTIDX`/`OPTIDX`.
2. **Point-in-Time Enrichments ([`ml/data_processing/synthetic_loading/reference_tables.py`](ml/data_processing/synthetic_loading/reference_tables.py))**: Spot closes join by `trade_date` where missing in legacy files; lot sizes, expiry classifications (`WEEKLY` vs final-in-month `MONTHLY`), risk-free rates, and holiday sets resolve strictly on `trade_date` (`resolve_lot_size_on_date`, `resolve_risk_free_rate_on_date`). Untraded zero-volume options with `open=high=low=0` and `close > 0` undergo logged OHLC carry (`open=high=low=close`) so open interest stays intact without silently distorting schema invariants.
3. **7-Gate Quality Audit ([`ml/data_processing/quality.py`](ml/data_processing/quality.py))**: Checks expected trading days against holidays, duplicate `(trade_date, contract_symbol)` keys, zero/stale settles and zero-volume options, `negative/zero` prices and `OHLC` inequalities, `settle vs close` divergence, single-day OI jump outliers, per-day put-call parity violations, and active-option Black-76 IV solver failure rate (`max_iv_solver_failure_rate` threshold). Persists `daily_quality_report.parquet` and `quality_anomalies.parquet` under `_parquet_cache/_quality/`.
4. **Resumable Cache & DuckDB Integration**: Manifest [`_cache_manifest.json`](ml/data_processing/synthetic_loading/bhavcopy/loader.py) tracks `(file, size, mtime_ns, reference_price_mode, symbols)` chronologically so subsequent runs read cached `year=YYYY/data.parquet` directly and expose SQL analytics via `BhavcopyLoader.query_cache_duckdb(...)`.

---

### Workflow B: Black-76 Option Pricing, Surface Interpolation & Feature Construction

Because NSE index options settle against underlying index levels while futures reflect cost-of-carry and short-term dividend/funding expectations, [`ml/data_processing/pricing.py`](ml/data_processing/pricing.py) uses **Black-76 directly on each expiry's forward price `F`**:

```mermaid
flowchart LR
    EXP["Per (trade_date, expiry_date) Slice"] --> F1{"Active FUTIDX\non same expiry?"}
    F1 -- "Yes" --> USE_FUT["forward = futures ref price\nsource = FUTIDX"]
    F1 -- "No (e.g., Weekly Expiry)" --> F2{"Valid CE/PE Pairs\nfor PCP Median?"}
    F2 -- "Yes" --> USE_PCP["F = median_K(K + (C - P) * exp(r*T))\nsource = PCP_IMPLIED"]
    F2 -- "No" --> USE_CAR["F = spot * exp((r - q) * T)\nsource = CARRY_THEORETICAL"]

    USE_FUT --> IV["Vectorized IV Solver\nNewton-Raphson (max 25 iters, tol 1e-7)\nwith Bisection Fallback"]
    USE_PCP --> IV
    USE_CAR --> IV

    IV --> GR["Vectorized Black-76 Greeks\ndelta, gamma, theta_annual,\ntheta_per_day, vega, vega_per_pct"]
    GR --> SB["Spot-BS Divergence Audit\ncompare_black76_vs_spot_bs"]
    SB --> LIQ["Liquidity/Staleness Filter\nmin_dte>=1, px>=0.50, vol>=1, oi>=1, rel_spread<=0.35"]
    LIQ --> SURF["Target Expiry & Constant-Maturity 30D\nTotal-Variance Interpolation: w(T) = sigma(T)^2 * T\n25-Delta Put-Call Skew (iv_25d_put - iv_25d_call)"]
    SURF --> CAUSAL["Strictly Causal Rolling Arrays [:i+1]\nIV Rank (min_hist=20, lookback=252)\nIV Percentile + Trailing RV (5/21/63d)\nGap Check (>5 cal days) + OI Regime"]
```

**Why Total-Variance Interpolation & Causal Arrays Matter**:
- **Constant-Maturity 30-Day IV (`cm_30d_atm_iv`)**: Linearly interpolates variance time $w(T) = \sigma_{\text{ATM}}(T)^2 T$ between bracketing expiries around $T_{30} = 30 / 365$, then recovers $\sigma_{30} = \sqrt{w(T_{30}) / T_{30}}$, preventing calendar-roll jumps every Thursday/Tuesday expiry cycle.
- **25-Delta Skew (`target_skew_25d`, `cm_30d_skew_25d`)**: Interpolates call IV at $\Delta = +0.25$ and put IV at $\Delta = -0.25$ (when wings span `[0.12, 0.38]`) and reports $\sigma_{25\text{P}} - \sigma_{25\text{C}}$.
- **Strict Truncation Invariance**: Rolling windows slice `series[max(0, i - L + 1) : i + 1]` in pure 1D NumPy arrays — verified by full-pipeline truncation tests asserting features at day `t` remain bit-for-bit identical if future rows `> t` are removed.

---

### Workflow C: Purged & Embargoed Walk-Forward Volatility Forecasting (`ml/training/`)

To prevent forward-horizon overlap from leaking future realized volatility into parameter estimation or feature scalers, [`ml/training/walk_forward.py`](ml/training/walk_forward.py) enforces strict purging and embargoing tied to holding horizon $h$ (`horizon_days = 21` in `model.yaml` and backtest integration):

```mermaid
flowchart LR
    subgraph Timeline["Walk-Forward Fold k Index Geometry (Target horizon h = 21 trading days)"]
        direction LR
        TR["Train Window\ni in [s, e)\ny[i] ends at <= e + h - 1\nmax(train_end + h) < test_start"]
        PG["Purge Gap\nlength >= h (= 21)\nDrops train samples whose\nlabel overlaps Test"]
        TE["Test Window\nj in [test_start, test_end)\nStrict OOS Predictions\n(no refit, use Fold k Scaler)"]
        EM["Embargo Window\nlength == h (= 21)\nBlocks autocorrelated\ntest leakage into next folds"]
    end

    TR --> PG --> TE --> EM
```

**Model Architecture & Evaluation Loop**:
1. **Realized Volatility Extraction ([`ml/training/realized_vol.py`](ml/training/realized_vol.py))**: Extracts near-futures OHLC bars (`dte > 0` priority, tracking `prev_close_same_contract` so contract rolls never produce spurious close-to-close overnight jumps) and computes annualized daily RV via Close-to-Close, Parkinson (`high`/`low`), or default Garman-Klass estimators.
2. **Causal Features & Forward Labels ([`ml/training/har_rv.py`](ml/training/har_rv.py))**:
   - Features at index $t$: $\mathbf{x}_t = [\text{RV}_t^{(d)}, \overline{\text{RV}}_{t-L_w+1:t}^{(w)}, \overline{\text{RV}}_{t-L_m+1:t}^{(m)}]$ using strictly $\le t$ observations (`weekly_lag=5`, `monthly_lag=22` in `model.yaml`, `21` default in `HarRvConfig`).
   - Forward label at index $t$: $y_t = \frac{1}{h} \sum_{k=1}^{h} \text{RV}_{t+k}$ (`horizon_days = 21`).
   - Standardization (`scaler_mean`, `scaler_std`) and ridge OLS coefficients are fit **inside each training fold only**; predictions never see aggregate statistics.
3. **Leakage & Model Verification ([`ml/training/evaluate.py`](ml/training/evaluate.py))**:
   - [`verify_fold_no_leakage`](ml/training/walk_forward.py) raises `DataLeakageError` if `max_train + h >= test_start` or any index sets intersect.
   - [`detect_target_leakage_in_features`](ml/training/walk_forward.py) flags abnormal feature-to-forward-target correlation (`|corr| >= 0.995` or significant lead alignment over contemporaneous correlation), verified by deliberate leak-injection tests.
   - Evaluates **HAR-RV** alongside **Naive Last-RV** and **Causal EWMA** baselines using **RMSE**, **QLIKE**, and **Mincer-Zarnowitz regression** ($y = \alpha + \beta \hat{y} + \varepsilon$ with joint Wald $F$-test for $(\alpha=0, \beta=1)$), writing `oos_rv_forecasts.parquet` (`date`, `rv_forecast`, `fold_id`).

---

### Workflow D: Event-Driven EOD Backtest Engine (`ml/evaluation/backtest/engine.py`)

Every trading day $t$ in [`run_eod_backtest`](ml/evaluation/backtest/engine.py) executes an immutable **8-step causality sequence**. Signals generated at close of day $t$ **never execute on day $t$**; they become pending intents executed at day $t+1$ (validated via `validate_fill_causality_pure`, raising `ExecutionTimingError` on same-day or future-quoted fills).

```mermaid
flowchart TD
    DAY(["Trading Day t Starts\nLoad day_chain[t], feature_row[t], oos_rv[t]"]) --> S1

    S1["Step 1: Execute Queued t-1 -> t PendingOrders\n- Re-check execution-day SPAN+Exposure margin\n- Validate quote_date == t > signal_date\n- Fill at t settle/close + spread/size slippage\n- Deduct STT, NSE txn, SEBI, stamp duty, brokerage, GST"] --> S2

    S2["Step 2: Cash Settlement at Expiry\n- Options with shifted_expiry <= t settle at intrinsic\n- Long ITM exercises apply exercise STT\n- Futures expiring today settle at final settle_price"] --> S3

    S3["Step 3: EOD Mark-to-Market & Solve Greeks\n- Update option leg IV/delta/gamma/theta/vega\n- Solve futures MTM\n- Compute cash + MTM equity & Greek Taylor attribution"] --> S4

    S4{"Step 4: Portfolio Margin Shortfall?\nutilization > 85% or\nequity - req_margin < buffer"}
    S4 -- "Yes" --> M_RULE["Trigger MarginShortfallRule\nFORCE_CLOSE_ALL / FORCE_CLOSE_HEDGE_FIRST / LOG_ONLY\nQueue priority T+1 exit & log MarginShortfallRecord"]
    S4 -- "No" --> S5

    S5{"Step 5: Strategy Exit Rule Triggered?\n(cost_to_close vs initial_credit & DTE)"}
    S5 -- "cost >= 2.0x credit" --> Q_EXIT["Queue EXIT_STOP_LOSS at t+1"]
    S5 -- "cost <= 0.50x credit" --> Q_EXIT2["Queue EXIT_PROFIT_TARGET at t+1"]
    S5 -- "rem_dte <= 21" --> Q_EXIT3["Queue EXIT_DTE at t+1"]
    S5 -- "None & No exit queued" --> S6

    M_RULE --> S7_SKIP["Skip Entry Check Today"]
    Q_EXIT --> S8
    Q_EXIT2 --> S8
    Q_EXIT3 --> S8

    S6["Step 6: Hedge Roll & Delta Band Check\n- Roll futures if dte <= roll_before_dte (1)\n- Close orphan futures if options gone\n- If |net_delta_lots| > 0.25 -> round whole lots & queue hedge"] --> S7

    S7{"Step 7: Flat Portfolio & Entry Checks?\n- quality_status == OK & iv_fail <= max & no 21d gap\n- warm IVR > 70 & (ATM IV - OOS RV) > 0.02\n- target DTE in [28, 45] & pre-trade margin approved"}
    S7 -- "All Pass" --> Q_ENT["Queue ENTER_SHORT_STRADDLE OrderIntent for t+1"]
    S7 -- "Fail / Reject" --> LOG_SKIP["Record skip_reason / RejectedOrderRecord"]

    S7_SKIP --> S8
    LOG_SKIP --> S8
    Q_ENT --> S8

    S8(["Step 8: Record Immutable Daily Snapshot\nAssert Equity Conservation Identity & Advance to Day t+1"])
```

#### Strategy Position State Lifecycle

```mermaid
stateDiagram-v2
    [*] --> FLAT
    FLAT --> PENDING_ENTRY_T1 : Day t close signal (IVR > 70, IV-RV > 0.02, DTE 28..45, margin OK)
    PENDING_ENTRY_T1 --> FLAT : Execution-day margin breach (RejectedOrderRecord)
    PENDING_ENTRY_T1 --> SHORT_STRADDLE_OPEN : Day t+1 CE+PE short fill (record credit)
    SHORT_STRADDLE_OPEN --> SHORT_STRADDLE_OPEN : Day t EOD MTM + whole-lot delta-hedge or futures roll
    SHORT_STRADDLE_OPEN --> PENDING_EXIT_T1 : Profit >= 50% credit, Stop >= 2x credit, DTE <= 21, or Margin Shortfall
    PENDING_EXIT_T1 --> FLAT : Day t+1 buyback + hedge flatten fill
    SHORT_STRADDLE_OPEN --> FLAT : Expiry day cash settlement (intrinsic vs final settle)
```

---

## 4. Core Mathematical & Risk Subsystems

### 4.1 Margin Model (`ml/evaluation/backtest/risk_costs/margin.py` & `core/contracts/execution.py`)
Per-expiry portfolio margin is computed purely over arrays:
- **Short Option SPAN Component**: For each short leg, unit SPAN equals $\max(\text{span\_pct} \cdot S - \text{OTM}, \; \text{min\_short\_pct} \cdot S)$, capped by protective wing width when paired with a same-expiry long wing (supporting vertical spreads and iron condors).
- **Short Straddle CE+PE Offset**: Matched opposite CE/PE short notional per expiry receives configurable `straddle_hedge_offset_pct` (`0.35` in `strategy.yaml`) reduction on the combined matched SPAN.
- **Exposure Margin**: Applied to unhedged option notional and futures hedge notional (`exposure_margin_pct = 0.03`).
- **Pre-Trade & EOD Gate**: Rejects trades where `total_required / equity > max_margin_utilization_pct` (`0.85`) or `(equity - total_required) < margin_buffer_inr` (`50,000` INR). Active margin breaches invoke `MarginShortfallRule`.

### 4.2 Versioned Cost & Slippage Engine (`ml/evaluation/backtest/risk_costs/costs.py` & `configs/domain/costs.yaml`)
Cost rates resolve strictly by `trade_date` against disjoint `effective_from`..`effective_to` versions (`v0-placeholder-pre-2020`, `v1-placeholder-regime-a`, `v2-placeholder-regime-b`):
- **Spread & Size Slippage** (skipped on cash expiry settlements) scales with bid-ask spread $s$, order size $Q_{\text{lots}}$, reference liquidity $L_{\text{ref}}$, and tick size $\tau$:

$$\text{slippage\_per\_unit} = \max\!\left(\text{spread\_frac} \cdot s + \text{coeff} \cdot s \cdot \left(\frac{Q_{\text{lots}}}{L_{\text{ref}}}\right)^{\gamma}, \; \text{min\_ticks} \cdot \tau\right)$$

  Adversely shifts buy fills up and sell fills down, rounded outward by tick size.
- **Statutory & Broker Charges**: Option SELL STT (`stt_sell_premium_rate` on market sell; `stt_exercise_intrinsic_rate` on ITM long option expiry exercise), Futures SELL STT, NSE exchange transaction charges, SEBI turnover fee, buyer-only Stamp Duty, configurable brokerage (`FLAT_PER_ORDER` / `PCT_OF_TURNOVER`), and GST over configured fee components.

### 4.3 Daily Accounting Conservation & Greek Attribution (`ml/evaluation/backtest/analytics/attribution.py`)
Every step preserves strict double-entry equity identity:
$$\Delta \text{Equity}_t = \text{OptionGrossPnL}_t + \text{HedgeGrossPnL}_t - (\text{ExplicitCharges}_t + \text{Slippage}_t)$$

Gross portfolio PnL splits into second-order Black-76 Taylor terms plus hedge PnL and higher-order residual:
$$\text{GrossPnL}_t = \underbrace{\sum_i u_i \theta_i \Delta t}_{\text{Theta}} + \underbrace{\sum_i u_i \nu_i \Delta \sigma_i}_{\text{Vega}} + \underbrace{\left(\sum_i u_i \Delta_i \Delta F_i + \sum_i \tfrac{1}{2} u_i \Gamma_i (\Delta F_i)^2 + \text{HedgePnL}_t\right)}_{\text{Hedged Delta/Gamma}} + \text{Residual}_t$$

### 4.4 Statistical Hardening & Stress Replay (`ml/evaluation/backtest/analytics/`)
- [`ml/evaluation/backtest/analytics/statistics.py`](ml/evaluation/backtest/analytics/statistics.py): **Deflated Sharpe Ratio** (adjusting for multi-trial count and return skew/kurtosis), **stationary/circular block bootstrap** confidence intervals for Sharpe & max drawdown, **Monte Carlo** trade-return reshuffling, and a 3D parameter stability grid (`IVR threshold x IV-RV threshold x stop multiple`) flagging isolated single-cell peaks.
- [`ml/evaluation/backtest/analytics/stress.py`](ml/evaluation/backtest/analytics/stress.py): Spot gap moves (`-10%`, `-5%`, `+5%`, `+10%`), implied-volatility spikes, spread widening liquidity dry-ups, and `1x`/`1.5x`/`2x` cost-and-slippage multiplier sweeps.

---

## 5. Rust (`PyO3`) Stage-2 Porting Boundary

Each service declares a `rust_bridge.py` adapter and resolves its compiled backend via [`core/contracts/rust_abi.py`](core/contracts/rust_abi.py) using `mode="python" | "rust" | "auto"` or environment variables (`NSE_RUST_BACKEND` globally, or per-service `NSE_RUST_DATA_LOADING`, `NSE_RUST_DATA_PROCESSING`, `NSE_RUST_MODELS`, `NSE_RUST_BACKTEST`).

```mermaid
flowchart LR
    CALLER["Service Method\n(e.g. DataProcessingService.price)"] --> RESOLVE["resolve_rust_backend()\nCheck mode or NSE_RUST_<SERVICE>"]
    RESOLVE -- "python\nor auto (wheel absent)" --> PY["Python / NumPy Golden Reference"]
    RESOLVE -- "rust\nor auto (wheel present)" --> RS["Compiled PyO3 Crate\nnse_rust_<service>"]
    RESOLVE -- "rust requested\n& wheel missing" --> ERR["Raise RustBackendUnavailableError"]

    PY --> PARITY["verify_array_kernel_parity()\nMax Abs & Rel Diff Within rtol/atol"]
    RS --> PARITY
```

| Service | Env Variable Override | Target Rust Crate | Swapped Hot-Path Kernels (`EXPECTED_KERNELS`) |
| :--- | :--- | :--- | :--- |
| `data_loading` | `NSE_RUST_DATA_LOADING` | `nse_rust_loading` | `validate_tick_batch_arrays` |
| `data_processing` | `NSE_RUST_DATA_PROCESSING` | `nse_rust_processing` | `black76_price`, `black76_greeks`, `implied_volatility_black76`, `compute_rolling_iv_rank_pure`, `compute_rolling_iv_percentile_pure`, `compute_trailing_rv_pure` |
| `models` | `NSE_RUST_MODELS` | `nse_rust_models` | `daily_garman_klass_rv`, `daily_parkinson_rv`, `build_har_features_pure`, `compute_causal_ewma_vol_series` |
| `backtest` | `NSE_RUST_BACKTEST` | `nse_rust_execution` | `check_margin_pure`, `evaluate_position_margin_pure`, `compute_fill_cost_pure`, `compute_delta_hedge_target_pure`, `evaluate_backtest_metrics_pure` |

See [`docs/rust_cpp_port.md`](docs/rust_cpp_port.md) for byte-level Arrow C Data Interface layouts, Rust (`PyO3` + `rust-numpy`) structs, C++20 `std::span` equivalents, and parity tolerance specifications.

---

## 6. Configuration & Operational Commands Map

| Config / Reference File | Purpose | Key Settings Controlled |
| :--- | :--- | :--- |
| [`configs/domain/bhavcopy.yaml`](configs/domain/bhavcopy.yaml) | Exchange schema & ingest QA | `symbols`, `reference_price_mode`, `udiff_cutover_date`, `old_format`/`new_format` headers, `proxy_quote` spread, `quality` gates |
| [`configs/reference/*.csv`](configs/reference/) | Point-in-time exchange rules | `nifty_lot_sizes.csv`, `nifty_expiry_rules.csv`, `nse_trading_holidays.csv`, `risk_free_rates.csv` |
| [`configs/domain/processing.yaml`](configs/domain/processing.yaml) | Pricing & surface pipeline | `constant_maturity_days` (`30.0`), `min_iv_rank_history_days` (`20`), `max_calendar_gap_days` (`5`), `liquidity_filter`, `pricing` solver tolerances |
| [`configs/model/model.yaml`](configs/model/model.yaml) | RV forecasting & validation | `primary_model` (`har_rv`), `rv_estimator` (`garman_klass`), `horizon_days` (`21`), lags (`1`/`5`/`22`), `ewma_decay` (`0.94`), `walk_forward` (`252`/`63`/`21`) |
| [`configs/model/strategy.yaml`](configs/model/strategy.yaml) | Strategy, margin & synthetic sim | `starting_capital_inr` (`2.5M`), SPAN/exposure % (`0.12`/`0.03`), entry IVR (`>70`), IV-RV (`>0.02`), DTE (`28..45`), exits (`50%`, `21 DTE`, `2x stop`), hedge band (`0.25` lots) |
| [`configs/domain/costs.yaml`](configs/domain/costs.yaml) | Effective-date costs & slippage | Multi-regime schedules (`2015-01-01..`) for GST, STT, NSE txn fees, SEBI fee, stamp duty, brokerage, and spread/size slippage |

### Common CLI Workflows

```powershell
# 1. Codebase quality & architectural isolation gate (ruff + mypy + all pytest tests)
uv run --no-sync python scripts/check.py

# 2. Download & retry-recover real NSE archives (F&O bhavcopies, Nifty 50 Spot, India VIX)
uv run --no-sync python scripts/download_nse_data.py --start-date 2015-01-01 --end-date 2026-12-18 --retry-missing

# 3. Validate cached NSE bhavcopy dataset against India VIX and historical stress windows
uv run --no-sync python scripts/validate_real_data.py --bhavcopy-dir data/raw/fo --spot-csv data/raw/nifty_spot.csv --vix-csv data/raw/india_vix.csv

# 4. Run end-to-end EOD backtest (synthetic or cached real NSE bhavcopy)
uv run --no-sync python scripts/run_backtest.py --data-source synthetic --output-dir artifacts/backtest
uv run --no-sync python scripts/run_backtest.py --data-source bhavcopy --bhavcopy-dir data/raw/fo --spot-csv data/raw/nifty_spot.csv --output-dir artifacts/bhavcopy_bt

# 5. Standalone purged walk-forward HAR-RV synthetic benchmark
uv run --no-sync python scripts/run_synthetic_rv.py
```
