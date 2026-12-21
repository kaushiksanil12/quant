# NSE Data Sources & Point-in-Time Ingestion Rules

Stage 1 uses an abstract [`MarketDataLoader`](../contracts/market_data.py) interface so research, pricing, walk-forward forecasting, and backtesting code remain decoupled from raw vendor file formats.

- Implemented in Stage 1: [`SyntheticDataLoader`](../data_loading/synthetic.py) (pipeline mechanics only), [`ParquetDataLoader`](../data_loading/parquet_store.py) (reads normalized [`DERIVATIVE_TICK_POLARS_SCHEMA`](../contracts/market_data.py) Parquet stores), and [`BhavcopyLoader`](../data_loading/bhavcopy/loader.py) (dual-format `OLD` + `UDiFF` NSE F&O CSV/ZIP ingestion with [`IndexSpotLoader`](../data_loading/bhavcopy/spot.py), point-in-time [`data_loading/reference/`](../data_loading/reference/), [`data_processing/quality.py`](../data_processing/quality.py) audit gate, and year-partitioned DuckDB-queryable Parquet cache).
- Legacy interface stub [`NSEBhavcopyLoader`](../data_loading/parquet_store.py) remains in place for backward-compatible interface references.

---

## 1. NSE F&O Bhavcopy Format Differences (`legacy` vs `udiff`)

SEBI mandated migration across Indian exchanges from legacy F&O bhavcopy files (`foDDMMMYYYYbhav.csv`) to the **UDiFF (Unified Distilled File Formats)** schema (`BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv`). Cutover date, exact column headers, unit flags (`volume_in_units`, `oi_in_units`), and reference price mode (`SETTLE` vs `CLOSE`) are configured in [`data_loading/configs/bhavcopy.yaml`](../data_loading/configs/bhavcopy.yaml) and enforced strictly by [`detect_bhavcopy_format`](../data_loading/bhavcopy/formats.py):

| Normalized Column (`DERIVATIVE_TICK_POLARS_SCHEMA`) | Legacy F&O Bhavcopy (`legacy`) | Harmonized UDiFF Bhavcopy (`udiff`) | Mapping & Unit Notes |
|---|---|---|---|
| `trade_date` | `TIMESTAMP` (`DD-MMM-YYYY`) | `TradDt` / `BizDt` (`YYYY-MM-DD`) | Prefer ISO `TradDt`; handle month-abbreviation parsing cleanly on legacy files. |
| `symbol` | `SYMBOL` | `TckrSymb` | Strip whitespace and uppercase (`NIFTY`). |
| `instrument_type` | `INSTRUMENT` (`FUTIDX`, `OPTIDX`) | `FinInstrmTp` (`IDF`, `IDO`) | Normalize UDiFF `IDF` -> `FUTIDX` and `IDO` -> `OPTIDX`. Filter out stock/currency derivatives if mixed files appear. |
| `expiry_date` | `EXPIRY_DT` (`DD-MMM-YYYY`) | `XpryDt` (`YYYY-MM-DD`) | Parse strictly as `pl.Date`. Compute `dte = (expiry_date - trade_date).days`. |
| `expiry_type` | Derived | Derived | Classify via [`classify_expiry_type`](../backtest/portfolio/expiry.py): `MONTHLY` if contract is the final expiry in its calendar month, else `WEEKLY`. |
| `strike_price` | `STRIKE_PR` (`0` for futures) | `StrkPric` (null/0 for futures) | Store `None` (`null`) for `FUTIDX` rows, strictly `> 0.0` for `OPTIDX` rows (`DerivativeTick` constraint). |
| `option_type` | `OPTION_TYP` (`CE`, `PE`, `XX`) | `OptnTp` (`CE`, `PE`, empty) | Store `None` (`null`) when `XX` or empty on `FUTIDX`. |
| `open`, `high`, `low`, `close` | `OPEN`, `HIGH`, `LOW`, `CLOSE` | `OpnPric`, `HghPric`, `LwPric`, `ClsPric` | Enforce `low <= min(open, close)` and `high >= max(open, close)` in [`validate_tick_batch_arrays`](../contracts/market_data.py); log/sanitize stale illiquid OHLC discrepancies explicitly if found in raw exchange data. |
| `settle_price` | `SETTLE_PR` | `SttlmPric` | Fallback check needed on UDiFF if `ClsPric` vs `SttlmPric` differs on zero-volume strikes. |
| `bid`, `ask` | *Not present in EOD bhavcopy* | *Not present in EOD bhavcopy* | Bhavcopy files do **not** include EOD closing bid/ask quotes! Synthetic or proxy spread rules must be configured explicitly (and validated before trusting slippage). |
| `volume_contracts` | `CONTRACTS` (contracts/lots) | `TtlTradgVol` | **CRITICAL CHECK**: Legacy `CONTRACTS` counts lots, whereas UDiFF `TtlTradgVol` must be checked per archive release (units vs lots) so dividing/multiplying by `lot_size` never double-counts volume! |
| `turnover_inr` | `VAL_INLAKH * 100_000` | `TtlTrfVal` | **CRITICAL CHECK**: Legacy `VAL_INLAKH` is in INR Lakhs (`1e5`), whereas UDiFF `TtlTrfVal` is reported in INR rupees! Verify sample totals against `sum(close * units)`. |
| `open_interest_contracts`, `oi_change_contracts` | `OPEN_INT`, `CHG_IN_OI` | `OpnIntrst`, `ChngInOpnIntrst` | Legacy reports share/index units vs contracts depending on period; normalize cleanly to contract-lot count matching `volume_contracts`. |
| `lot_size` | *Not in legacy bhavcopy* | `NewBrdLotQty` (where present) | Legacy files omit market lot size, requiring a verified point-in-time `LotSizeEffectiveRule` lookup! |
| `underlying_spot` | *Not in F&O bhavcopy* | `UndrlygPric` (if populated) | Join official NSE Nifty 50 TRI/Index EOD closing level by `trade_date` when bhavcopy `UndrlygPric` is missing or null. |

---

## 2. Point-in-Time Rules (No Lookahead)

### 2.1 NIFTY Contract Lot Sizes

Point-in-time contract multipliers are configured in [`data_loading/reference/nifty_lot_sizes.csv`](../data_loading/reference/nifty_lot_sizes.csv) (currently pre-populated with explicit `PLACEHOLDER` / `TODO` rows) and resolved per `(trade_date, symbol)` via [`resolve_lot_size_on_date`](../data_loading/reference_tables.py).

1. **Never forward-fill today's lot size into historical trades.** Doing so distorts contract turnover, flat per-order brokerage impact, SPAN margin utilization, and discrete whole-lot delta-hedge rounding.
2. **Use `LotSizeEffectiveRule` ([`backtest/portfolio/positions.py`](../backtest/portfolio/positions.py))**:
   - Configure `BacktestRunConfig.lot_size_schedule` with disjoint `[effective_from, effective_to]` ranges verified against NSE circular dates.
   - New option positions and daily futures hedge adjustments resolve the multiplier point-in-time on each `trade_date` via [`resolve_point_in_time_lot_size`](../backtest/portfolio/positions.py).
   - Previously opened legs preserve their entry lot size until expiry/close (unless an exchange mid-contract lot-size adjustment rule dictates proportional conversion, which must be modeled explicitly if present in that regime).

### 2.2 Expiry Days, Clearing Holidays & SEBI Late-2024 Regulatory Shifts

1. **Weekday Transitions (Verified Circulars)**:
   - Historical NIFTY weekly/monthly contracts expired on **Thursday** through `2025-08-31` (NIFTY weekly options launched `2019-02-11`, first weekly expiry `2019-02-14`).
   - Per **Circular `NSE/FAOP/68589`** (17-Jun-2025) and **`NSE/FAOP/68747`** (25-Jun-2025), NSE shifted NIFTY index derivatives expiries from **Thursday to Tuesday effective `2025-09-01`** (first weekly Tuesday expiry `2025-09-02`). Pre-existing long-dated quarterly contracts retain their printed expiry dates until verified realignment. Always resolve expiry metadata from [`nifty_expiry_rules.csv`](../data_loading/reference/nifty_expiry_rules.csv) plus actual listed contracts in bhavcopy.
2. **SEBI Oct 2024 Index Derivatives Rules (`SEBI/HO/MRD/TPD-1/P/CIR/2024/132`, 01-Oct-2024)**:
   - **Contract size increase (eff. `2024-11-20`):** Minimum contract value raised to INR 15–20 lakhs; NIFTY lot size raised from `25` to `75` for newly introduced contracts (`nifty_lot_sizes.csv` tracks contract-series lot sizes including the subsequent `75 -> 65` cutover effective `2025-12-30`).
   - **Weekly expiry consolidation (eff. `2024-11-20`):** Exchanges restricted to one benchmark weekly index option (`NIFTY` on NSE).
   - **Additional +2% Expiry-Day ELM (eff. `2024-11-20`):** Short index option positions incur an additional **2% Extreme Loss Margin (ELM)** specifically on `dte == 0`. Supported in [`CapitalMarginConfig`](../contracts/models.py) (`expiry_day_extra_elm_pct=0.02`, `expiry_day_extra_elm_effective_from=date(2024, 11, 20)`) and [`compute_position_margin_pure`](../backtest/risk_costs/margin.py).
   - **Upfront option premium collection & calendar-spread benefit removal on expiry day (eff. `2025-02-01`):** Buyers post full premium upfront and expiry-day calendar spread offsets are removed.
3. **NSE Clearing Daily SPAN Risk Parameter Files (`.spn`)**:
   - Approximating clearing margin with fixed `12%` SPAN or synthetic `VIX * clip(1x..4x)` scaling under- or over-states stress regimes. Validate modeled margin against **NSE Clearing Limited (NCL)** daily SPAN risk parameter archives (`nsccl.YYYYMMDD.*.spn` zipped EOD/bod files containing contract risk arrays, scan risk, and inter-month spread rates under NSE Clearing Data & Reports).
4. **Exchange Holiday Advancement**: If a nominal expiry falls on an NSE trading/clearing holiday, expiry moves to the **preceding trading session** (see [`adjust_expiry_date_for_holidays`](../backtest/portfolio/expiry.py)).
   - Supply a complete verified holiday calendar in `BacktestRunConfig.holidays`.
   - Note that EOD bar `dte` for that contract drops to `0` on the shifted preceding session, triggering cash settlement at expiry (`ExecutionChannel.EXPIRY_SETTLEMENT`) against final settlement price.
5. **Futures Hedge Contract Selection & Roll**: Select the nearest active futures contract whose `dte > futures_roll_before_dte` ([`select_hedge_futures_contract`](../backtest/portfolio/hedging.py)), and roll/close hedges prior to expiry ([`plan_futures_expiry_action`](../backtest/portfolio/expiry.py)) rather than holding futures through expiry freeze windows.

### 2.3 Live L1 Bid/Ask Spread Collection (Replacing Bhavcopy Spread Placeholders)

Because NSE F&O bhavcopy files lack bid/ask quotes, use [`SpreadSnapshotLogger`](../data_loading/spread_logger.py) and [`scripts/log_live_spreads.py`](../scripts/log_live_spreads.py) (`configs` in [`spread_calibration.yaml`](../data_loading/configs/spread_calibration.yaml)) to capture L1 quotes 3x/day (`09:30, 12:30, 15:15 IST`) into `data/live_spreads/year=YYYY/snapshots.parquet` and calibrate median/`P75` options and futures spreads (`bps`) before production sizing.

### 2.4 Corporate Actions, Index Revisions & Data Hygiene

1. **Index Constituents & Dividends**: Nifty 50 constituent rebalances and ordinary dividends are absorbed by the NSE index divisor on ex-dates; **index option strikes are not adjusted** for constituent actions.
   - Spot vs futures carry shifts across dividend seasons are captured automatically because Stage 1 runs **Black-76 on observed futures/forward prices `F`**, not spot Black-Scholes (`compare_black76_vs_spot_bs` flags where naive spot BS would misprice).
2. **Biannual/Extraordinary Events & Symbol Continuity**:
   - Normalize ticker symbols cleanly before joining across pre/post-UDiFF epochs (`NIFTY`).
   - Do not interpolate missing trading holidays or exchange outage days when building rolling windows (`check_trading_day_gaps_pure` explicitly flags gaps exceeding `max_expected_calendar_gap_days`, and `backtest.engine` skips entries on `low_quality_features`).
3. **Strict Causality**:
   - Exclude post-session exchange restatements or end-of-month settlement revisions if unavailable at day `t` close.
   - Walk-forward HAR-RV training strictly applies purge + embargo (`horizon_days = 21`) so no label overlap `[t, t + h]` leaks across train/test boundaries.
