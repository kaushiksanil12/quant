# Hot-Path Porting Specification: Python -> Rust (PyO3) & C++20

Stage 1 implements every latency-critical mathematical, validation, risk, and execution kernel as **stateless pure functions** over flat contiguous NumPy arrays, scalar primitives, or frozen Pydantic/PyArrow schemas — with **zero pandas dependencies** and **zero global mutable state**. This allows Stage 2 porting behind identical function contracts without changing upstream strategy research or backtest orchestration logic.

---

## 1. Architectural Porting Principles

1. **Zero Hidden State**: No module-level caches, RNG singletons, or implicit config globals in hot-path modules.
2. **Flat Contiguous Memory (`C`-order)**: All array kernels accept 1D contiguous `float64` (`double`), `int64` (`int64_t`), `int32` (`int32_t`), or `uint8` (`bool`) buffers, and pre-allocate outputs once when sizes are known.
3. **Zero-Copy Columnar Interchange**: Boundary serialization uses explicit PyArrow schemas ([`DERIVATIVE_TICK_ARROW_SCHEMA`](../core/contracts/market_data.py) and [`ORDER_LEG_INTENT_ARROW_SCHEMA`](../core/contracts/execution.py)) so Rust (`arrow-rs` / `arro3` / `pyo3-arrow`) and C++20 (`arrow::RecordBatch` / Arrow C Data Interface) can consume batches zero-copy.
5. **Service-by-Service Runtime Swapping**: Each microservice loads its optional PyO3 module (`nse_rust_loading`, `nse_rust_processing`, `nse_rust_models`, `nse_rust_execution`) via [`core/contracts/rust_abi.py`](../core/contracts/rust_abi.py) and per-service `rust_bridge.py` dispatchers (`backend_mode="python" | "rust" | "auto"`).
4. **Python as Golden Reference**: During migration, every native module runs side-by-side against the Stage 1 Python function over deterministic random grids and Hypothesis boundary suites with explicit numerical tolerances before cutting over.

---

## 2. Hot-Path Function Specifications

### 2.1 Tick Parsing & Vectorized Batch Validation (`core/contracts/market_data.py`)

#### Current Python Signatures

```python
def parse_tick_record(raw: Mapping[str, Any]) -> DerivativeTick: ...

def validate_tick_batch_arrays(
    *,
    open_px: npt.NDArray[np.float64],
    high_px: npt.NDArray[np.float64],
    low_px: npt.NDArray[np.float64],
    close_px: npt.NDArray[np.float64],
    settle_px: npt.NDArray[np.float64],
    bid_px: npt.NDArray[np.float64],
    ask_px: npt.NDArray[np.float64],
    strike_px: npt.NDArray[np.float64],
    is_option_mask: npt.NDArray[np.bool_],
    lot_size: npt.NDArray[np.int32],
    dte: npt.NDArray[np.int32],
    underlying_spot: npt.NDArray[np.float64],
) -> tuple[bool, tuple[str, ...]]: ...
```

#### Data Layout

- Batch columnar interchange via `DERIVATIVE_TICK_ARROW_SCHEMA` (`22` fields):
  - `trade_date: date32`, `symbol: utf8`, `contract_symbol: utf8`, `instrument_type: utf8`, `expiry_date: date32`, `expiry_type: utf8`, `dte: int32`, `strike_price: float64 (nullable)`, `option_type: utf8 (nullable)`, `open/high/low/close/settle_price/bid/ask: float64`, `volume_core/contracts/open_interest_core/contracts/oi_change_contracts: int64`, `lot_size: int32`, `turnover_inr: float64`, `underlying_spot: float64`.
- Pure array check takes 12 aligned 1D arrays (`float64`, `int32`, `bool`) of equal length `n`.

#### Proposed Rust (`PyO3` + `rust-numpy`) & C++20 Equivalents

```rust
// Rust (PyO3 + numpy)
#[pyfunction]
pub fn validate_tick_batch_arrays_rs<'py>(
    open_px: PyReadonlyArray1<'py, f64>,
    high_px: PyReadonlyArray1<'py, f64>,
    low_px: PyReadonlyArray1<'py, f64>,
    close_px: PyReadonlyArray1<'py, f64>,
    settle_px: PyReadonlyArray1<'py, f64>,
    bid_px: PyReadonlyArray1<'py, f64>,
    ask_px: PyReadonlyArray1<'py, f64>,
    strike_px: PyReadonlyArray1<'py, f64>,
    is_option_mask: PyReadonlyArray1<'py, bool>,
    lot_size: PyReadonlyArray1<'py, i32>,
    dte: PyReadonlyArray1<'py, i32>,
    underlying_spot: PyReadonlyArray1<'py, f64>,
) -> PyResult<(bool, Vec<String>)>;

// Batch Arrow C Data Interface entry point for bhavcopy row parsing:
#[pyfunction]
pub fn parse_tick_arrow_batch_rs(batch: PyArrowType<RecordBatch>) -> PyResult<Vec<String>>;
```

```cpp
// C++20 (header-only kernel + nanobind / pybind11 wrapper)
struct TickBatchView {
    std::span<const double> open_px, high_px, low_px, close_px, settle_px, bid_px, ask_px;
    std::span<const double> strike_px, underlying_spot;
    std::span<const std::uint8_t> is_option_mask;
    std::span<const std::int32_t> lot_size, dte;
};

struct BatchValidationResult {
    bool is_valid;
    std::vector<std::string> errors;
};

BatchValidationResult validate_tick_batch_arrays_cpp(const TickBatchView& view) noexcept;
```

---

### 2.2 Vectorized Black-76 Pricing & Greeks (`ml/data_processing/pricing.py`)

#### Current Python Signatures

```python
def black76_price(
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    vol: npt.ArrayLike,
    is_call: npt.ArrayLike,
) -> npt.NDArray[np.float64]: ...

def black76_greeks(
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    vol: npt.ArrayLike,
    is_call: npt.ArrayLike,
    *,
    calendar_days_per_year: int = 365,
) -> Black76Greeks: ...
```

#### Data Layout

- Broadcasted or aligned contiguous 1D `float64` arrays `(forward, strike, time_to_expiry_years, risk_free_rate, vol)` and `bool` mask `is_call`.
- Output for `black76_greeks` is a Struct-of-Arrays bundle matching `Black76Greeks`: 6 contiguous 1D `float64` buffers `(delta, gamma, theta, theta_per_day, vega, vega_per_pct)`.
- Domain rule: invalid/non-positive `(F, K, vol)` or non-finite values write `NaN`; `T <= 0` returns intrinsic `max(F - K, 0)` / `max(K - F, 0)` for price and step deltas (`±1` ITM, `0` OTM, `0.5 / -0.5` ATM) with zero gamma/theta/vega.

#### Proposed Rust (`PyO3`) & C++20 Equivalents

```rust
#[pyfunction]
pub fn black76_price_rs<'py>(
    py: Python<'py>,
    forward: PyReadonlyArray1<'py, f64>,
    strike: PyReadonlyArray1<'py, f64>,
    time_to_expiry_years: PyReadonlyArray1<'py, f64>,
    risk_free_rate: PyReadonlyArray1<'py, f64>,
    vol: PyReadonlyArray1<'py, f64>,
    is_call: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyArray1<f64>>>;

#[pyfunction]
#[pyo3(signature = (forward, strike, time_to_expiry_years, risk_free_rate, vol, is_call, *, calendar_days_per_year=365))]
pub fn black76_greeks_rs<'py>(
    py: Python<'py>,
    forward: PyReadonlyArray1<'py, f64>,
    strike: PyReadonlyArray1<'py, f64>,
    time_to_expiry_years: PyReadonlyArray1<'py, f64>,
    risk_free_rate: PyReadonlyArray1<'py, f64>,
    vol: PyReadonlyArray1<'py, f64>,
    is_call: PyReadonlyArray1<'py, bool>,
    calendar_days_per_year: i32,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>, // delta
    Bound<'py, PyArray1<f64>>, // gamma
    Bound<'py, PyArray1<f64>>, // theta
    Bound<'py, PyArray1<f64>>, // theta_per_day
    Bound<'py, PyArray1<f64>>, // vega
    Bound<'py, PyArray1<f64>>, // vega_per_pct
)>;
```

```cpp
struct Black76GreeksSoA {
    std::span<double> delta, gamma, theta, theta_per_day, vega, vega_per_pct;
};

void black76_price_cpp(
    std::span<const double> forward,
    std::span<const double> strike,
    std::span<const double> time_to_expiry_years,
    std::span<const double> risk_free_rate,
    std::span<const double> vol,
    std::span<const std::uint8_t> is_call,
    std::span<double> out_price
) noexcept;

void black76_greeks_cpp(
    std::span<const double> forward,
    std::span<const double> strike,
    std::span<const double> time_to_expiry_years,
    std::span<const double> risk_free_rate,
    std::span<const double> vol,
    std::span<const std::uint8_t> is_call,
    int calendar_days_per_year,
    Black76GreeksSoA out_greeks
) noexcept;
```

---

### 2.3 Safeguarded Vectorized Implied Volatility Solver (`ml/data_processing/pricing.py`)

#### Current Python Signature

```python
def implied_volatility_black76(
    market_price: npt.ArrayLike,
    forward: npt.ArrayLike,
    strike: npt.ArrayLike,
    time_to_expiry_years: npt.ArrayLike,
    risk_free_rate: npt.ArrayLike,
    is_call: npt.ArrayLike,
    *,
    initial_guess: float = 0.18,
    tol: float = 1e-7,
    max_newton_iter: int = 25,
    min_vol: float = 1e-4,
    max_vol: float = 5.0,
    max_bisection_iter: int = 60,
) -> npt.NDArray[np.float64]: ...
```

#### Data Layout & Algorithm Notes

- Six contiguous input 1D arrays `(market_price, forward, strike, time_to_expiry_years, risk_free_rate)` (`float64`) + `is_call` (`bool`); one contiguous `float64` output array initialized to `NaN`.
- Row-independent scalar loop in Rust/C++ (auto-vectorizable or `rayon`/OpenMP across strike chunks) eliminates intermediate boolean indexing allocations made in Python/NumPy: checks no-arbitrage bounds `[lb, ub]`, evaluates `[min_vol, max_vol]` bracket, iterates safeguarded Newton-Raphson keeping live `[lo, hi]`, falls back to bisection when vega drops near zero or step leaves `(lo, hi)`.

#### Proposed Rust (`PyO3`) & C++20 Equivalents

```rust
#[pyfunction]
#[pyo3(signature = (
    market_price, forward, strike, time_to_expiry_years, risk_free_rate, is_call,
    *, initial_guess=0.18, tol=1e-7, max_newton_iter=25, min_vol=1e-4, max_vol=5.0, max_bisection_iter=60
))]
pub fn implied_volatility_black76_rs<'py>(
    py: Python<'py>,
    market_price: PyReadonlyArray1<'py, f64>,
    forward: PyReadonlyArray1<'py, f64>,
    strike: PyReadonlyArray1<'py, f64>,
    time_to_expiry_years: PyReadonlyArray1<'py, f64>,
    risk_free_rate: PyReadonlyArray1<'py, f64>,
    is_call: PyReadonlyArray1<'py, bool>,
    initial_guess: f64,
    tol: f64,
    max_newton_iter: usize,
    min_vol: f64,
    max_vol: f64,
    max_bisection_iter: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>>;
```

```cpp
struct IvSolverConfig {
    double initial_guess = 0.18;
    double tol = 1e-7;
    int max_newton_iter = 25;
    double min_vol = 1e-4;
    double max_vol = 5.0;
    int max_bisection_iter = 60;
};

void implied_volatility_black76_cpp(
    std::span<const double> market_price,
    std::span<const double> forward,
    std::span<const double> strike,
    std::span<const double> time_to_expiry_years,
    std::span<const double> risk_free_rate,
    std::span<const std::uint8_t> is_call,
    const IvSolverConfig& cfg,
    std::span<double> out_iv
) noexcept;
```

---

### 2.4 Risk & Margin Checks (`core/contracts/execution.py`, `backtest/risk_costs/margin.py`)

#### Current Python Signatures

```python
def check_margin_pure(
    *,
    required_span_inr: float,
    required_exposure_inr: float,
    available_margin_inr: float,
    max_utilization_pct: float,
    margin_buffer_inr: float = 0.0,
) -> MarginEvaluationResult: ...

def compute_position_margin_pure(
    *,
    option_signed_units: npt.ArrayLike,
    option_strikes: npt.ArrayLike,
    option_is_call: npt.ArrayLike,
    option_expiry_ids: npt.ArrayLike,
    hedge_signed_units: int,
    underlying_spot: float,
    margin_config: CapitalMarginConfig,
) -> tuple[float, float]: ...

def evaluate_position_margin_pure(
    *,
    option_signed_units: npt.ArrayLike,
    option_strikes: npt.ArrayLike,
    option_is_call: npt.ArrayLike,
    option_expiry_ids: npt.ArrayLike,
    hedge_signed_units: int,
    underlying_spot: float,
    available_margin_inr: float,
    margin_config: CapitalMarginConfig,
) -> MarginEvaluationResult: ...
```

#### Data Layout

- Portfolio legs encoded as 4 parallel contiguous arrays `(option_signed_units: float64, option_strikes: float64, option_is_call: bool, option_expiry_ids: int64)` plus scalar `hedge_signed_units`, `underlying_spot`, `available_margin_inr`, and flat `CapitalMarginParams` struct (`span_margin_pct`, `exposure_margin_pct`, `option_short_minimum_margin_pct`, `straddle_hedge_offset_pct`, `max_margin_utilization_pct`, `margin_buffer_inr`).

#### Proposed Rust (`PyO3`) & C++20 Equivalents

```rust
#[pyclass(frozen)]
#[derive(Clone, Copy)]
pub struct CapitalMarginParamsRs {
    pub span_margin_pct: f64,
    pub exposure_margin_pct: f64,
    pub option_short_minimum_margin_pct: f64,
    pub straddle_hedge_offset_pct: f64,
    pub max_margin_utilization_pct: f64,
    pub margin_buffer_inr: f64,
}

#[pyfunction]
pub fn compute_position_margin_rs<'py>(
    option_signed_units: PyReadonlyArray1<'py, f64>,
    option_strikes: PyReadonlyArray1<'py, f64>,
    option_is_call: PyReadonlyArray1<'py, bool>,
    option_expiry_ids: PyReadonlyArray1<'py, i64>,
    hedge_signed_units: i64,
    underlying_spot: f64,
    params: CapitalMarginParamsRs,
) -> PyResult<(f64, f64)>;

#[pyfunction]
pub fn check_margin_rs(
    required_span_inr: f64,
    required_exposure_inr: f64,
    available_margin_inr: f64,
    max_utilization_pct: f64,
    margin_buffer_inr: f64,
) -> PyResult<(bool, f64, f64)>; // (approved, total_required, utilization_ratio)
```

```cpp
struct CapitalMarginParams {
    double span_margin_pct;
    double exposure_margin_pct;
    double option_short_minimum_margin_pct;
    double straddle_hedge_offset_pct;
    double max_margin_utilization_pct;
    double margin_buffer_inr;
};

struct MarginDecision {
    bool approved;
    double required_span_inr;
    double required_exposure_inr;
    double total_required_margin_inr;
    double utilization_ratio;
};

std::pair<double, double> compute_position_margin_cpp(
    std::span<const double> option_signed_units,
    std::span<const double> option_strikes,
    std::span<const std::uint8_t> option_is_call,
    std::span<const std::int64_t> option_expiry_ids,
    std::int64_t hedge_signed_units,
    double underlying_spot,
    const CapitalMarginParams& params
);

MarginDecision check_margin_cpp(
    double required_span_inr,
    double required_exposure_inr,
    double available_margin_inr,
    double max_utilization_pct,
    double margin_buffer_inr
) noexcept;
```

---

### 2.5 Cost & Slippage Calculation (`backtest/risk_costs/costs.py`)

#### Current Python Signatures

```python
def compute_slippage_per_unit_pure(
    *,
    reference_price: float,
    bid_ask_spread: float,
    quantity_lots: int,
    tick_size: float,
    slippage_schedule: SlippageSchedule,
) -> float: ...

def compute_brokerage_pure(
    schedule: BrokerageSchedule,
    turnover_inr: float,
) -> float: ...

def compute_fill_cost_pure(
    *,
    contract_symbol: str,
    instrument_type: InstrumentType,
    side: OrderSide,
    trade_date: date,
    quantity_lots: int,
    lot_size: int,
    reference_price: float,
    bid_ask_spread: float,
    tick_size: float,
    schedule: CostScheduleVersion,
    execution_channel: ExecutionChannel = ExecutionChannel.MARKET_ORDER,
    is_long_option_exercise: bool = False,
    apply_costs: bool = True,
    apply_slippage: bool = True,
) -> FillCostBreakdown: ...

def compute_fill_costs_batch_pure(
    *,
    is_option_mask: npt.NDArray[np.bool_],
    is_buy_mask: npt.NDArray[np.bool_],
    quantity_lots: npt.NDArray[np.int32],
    lot_size: npt.NDArray[np.int32],
    reference_price: npt.NDArray[np.float64],
    bid_ask_spread: npt.NDArray[np.float64],
    tick_size: float,
    schedule: CostScheduleVersion,
    apply_costs: bool = True,
    apply_slippage: bool = True,
) -> dict[str, npt.NDArray[np.float64]]: ...
```

#### Data Layout

- Batch kernel accepts 6 contiguous 1D arrays `(is_option_mask: bool, is_buy_mask: bool, quantity_lots: int32, lot_size: int32, reference_price: float64, bid_ask_spread: float64)` + immutable flat fee struct `CostScheduleParams` (all values resolved upstream from `configs/domain/costs.yaml` by `trade_date`, zero YAML I/O inside the kernel).
- Outputs 9 aligned 1D `float64` arrays `(effective_fill, slippage_inr, brokerage_inr, stt_inr, exchange_txn_inr, sebi_inr, stamp_inr, gst_inr, total_charges_inr)`.

#### Proposed Rust (`PyO3`) & C++20 Equivalents

```rust
#[pyfunction]
pub fn compute_fill_costs_batch_rs<'py>(
    py: Python<'py>,
    is_option_mask: PyReadonlyArray1<'py, bool>,
    is_buy_mask: PyReadonlyArray1<'py, bool>,
    quantity_lots: PyReadonlyArray1<'py, i32>,
    lot_size: PyReadonlyArray1<'py, i32>,
    reference_price: PyReadonlyArray1<'py, f64>,
    bid_ask_spread: PyReadonlyArray1<'py, f64>,
    tick_size: f64,
    schedule: CostScheduleParamsRs,
    apply_costs: bool,
    apply_slippage: bool,
) -> PyResult<HashMap<&'static str, Bound<'py, PyArray1<f64>>>>;
```

```cpp
struct FillCostsBatchOut {
    std::span<double> effective_fill, slippage_inr, brokerage_inr, stt_inr;
    std::span<double> exchange_txn_inr, sebi_inr, stamp_inr, gst_inr, total_charges_inr;
};

void compute_fill_costs_batch_cpp(
    std::span<const std::uint8_t> is_option_mask,
    std::span<const std::uint8_t> is_buy_mask,
    std::span<const std::int32_t> quantity_lots,
    std::span<const std::int32_t> lot_size,
    std::span<const double> reference_price,
    std::span<const double> bid_ask_spread,
    double tick_size,
    const CostScheduleParams& schedule,
    bool apply_costs,
    bool apply_slippage,
    FillCostsBatchOut out
);
```

---

### 2.6 Order Routing & Delta-Hedge Target Kernels (`core/contracts/execution.py`, `backtest/portfolio/hedging.py`)

#### Current Python Signatures

```python
def route_order_intent_pure(
    intent: OrderIntent,
    *,
    required_span_inr: float,
    required_exposure_inr: float,
    max_utilization_pct: float,
    margin_buffer_inr: float = 0.0,
) -> RoutingDecision: ...

def compute_option_book_greeks_pure(
    signed_units: npt.ArrayLike,
    deltas: npt.ArrayLike,
    gammas: npt.ArrayLike,
    thetas_per_day: npt.ArrayLike,
    vegas: npt.ArrayLike,
) -> PortfolioGreeks: ...

def compute_net_delta_lots_pure(
    option_signed_units: npt.ArrayLike,
    option_deltas: npt.ArrayLike,
    hedge_signed_lots: int,
    hedge_lot_size: int,
) -> float: ...

def compute_delta_hedge_target_pure(
    *,
    option_signed_units: npt.ArrayLike,
    option_deltas: npt.ArrayLike,
    current_hedge_lots: int,
    hedge_lot_size: int,
    abs_band_lots: float,
) -> HedgeRebalanceDecision: ...
```

#### Data Layout

- Wire contract serialized via [`ORDER_LEG_INTENT_ARROW_SCHEMA`](../core/contracts/execution.py) (`23` fields covering `intent_id`, `signal_id`, `trade_date`, `symbol`, `purpose`, `time_in_force`, `leg_id`, `contract_symbol`, `instrument_type`, `expiry_date`, `strike_price`, `option_type`, `side`, `quantity_lots`, `lot_size`, `quantity_units`, `order_type`, `limit_price`, `reference_mid_price`, `reference_spread`, `estimated_margin_inr`, `available_margin_inr`, `max_slippage_bps`).
- Delta-hedge kernel takes 2 contiguous `float64` arrays `(option_signed_units, option_deltas)` plus scalar `current_hedge_lots`, `hedge_lot_size`, `abs_band_lots`.

#### Proposed Rust (`PyO3`) & C++20 Equivalents

```rust
#[pyfunction]
pub fn route_order_intents_arrow_rs(
    intents_batch: PyArrowType<RecordBatch>,
    required_span_inr: PyReadonlyArray1<f64>,
    required_exposure_inr: PyReadonlyArray1<f64>,
    max_utilization_pct: f64,
    margin_buffer_inr: f64,
) -> PyResult<Vec<(String, bool, f64, f64)>>; // (intent_id, accepted, total_req, util)

#[pyfunction]
pub fn compute_delta_hedge_target_rs<'py>(
    option_signed_units: PyReadonlyArray1<'py, f64>,
    option_deltas: PyReadonlyArray1<'py, f64>,
    current_hedge_lots: i64,
    hedge_lot_size: i64,
    abs_band_lots: f64,
) -> PyResult<(i64, i64, bool, f64)>; // (target_hedge_lots, delta_trade_lots, band_breached, net_delta_lots)
```

```cpp
struct HedgeDecisionCpp {
    double option_delta_units;
    double net_delta_lots;
    double ideal_hedge_lots;
    std::int64_t target_hedge_lots;
    std::int64_t delta_trade_lots;
    bool band_breached;
};

HedgeDecisionCpp compute_delta_hedge_target_cpp(
    std::span<const double> option_signed_units,
    std::span<const double> option_deltas,
    std::int64_t current_hedge_lots,
    std::int64_t hedge_lot_size,
    double abs_band_lots
);
```

---

## 3. Golden-Reference Parity Test Plan

Before replacing any Stage 1 Python function with its PyO3/C++20 native backend, add a differential parity test suite in `tests/integration/test_native_parity.py` running Python and native implementations side-by-side:

| Kernel | Input Coverage | Required Tolerance Bounds (`atol` / `rtol`) |
|---|---|---|
| `validate_tick_batch_arrays` | Empty batch, valid synthetic day batch, deliberate OHLC/ask/strike/DTE/spot violations | Exact boolean match (`is_valid_native == is_valid_py`), identical error flags |
| `black76_price` | Randomized grid (`10,000` points) + extreme cases (`T=0`, `T=1e-8`, `vol=0`, `F/K in [0.3, 3.0]`) | `atol=1e-10, rtol=1e-11`; exact `NaN` bit-mask agreement on invalid inputs |
| `black76_greeks` | Same grid across calls/puts and `T <= 0` expiry boundary | `delta/gamma`: `atol=1e-10`; `theta/vega`: `atol=1e-7` (`rtol=1e-10`) |
| `implied_volatility_black76` | Re-inverted valid prices + Newton fallback / deep wings / arbitrage-violating inputs | `atol=1e-6, rtol=1e-6` where `vega >= 1.0`; identical `NaN` mask on rejected quotes |
| `compute_position_margin_pure` & `check_margin_pure` | Unhedged straddle, straddle + futures, multi-expiry book, iron condor wings, exact boundary utilization | Exact `approved` & `rejection_reason` boolean parity; `atol=1e-8` INR on margin values |
| `compute_fill_cost_pure` / batch | Buy/sell options & futures across both cost versions (`v1`/`v2`), exercise STT, zero-slippage | `atol=1e-9` INR across every itemized fee field and `effective_fill_price` |
| `compute_delta_hedge_target_pure` & `route_order_intent_pure` | Band interior/boundary/breach, half-lot rounding (`np.rint` ties), margin accept vs reject | Exact integer equality on `target_hedge_lots`, `delta_trade_lots`, `accepted`; `atol=1e-12` on `net_delta_lots` |

**Cautionary Note on Banker's Rounding**: Python/NumPy `np.rint` and IEEE round-half-to-even should be matched explicitly in Rust (`f64::round_ties_even()`) and C++ (`std::nearbyint` with default `FE_TONEAREST`) rather than `f64::round()` / `std::round()`, which round ties away from zero and would diverge on exact `±0.5`-lot boundary checks.
