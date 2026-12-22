# Stage-2 Rust / PyO3 Extension Slot

This directory is intentionally reserved for compiled Rust crates (built via `maturin` + `PyO3`)
once profiling identifies concrete hot-path bottlenecks in Stage 1 Python kernels:

- `data_loading` (`nse_rust_loading`)
- `data_processing` (`nse_rust_processing` — Black-76, IV solver, Greeks, rolling IVR/RV)
- `models` (`nse_rust_models`)
- `backtest` (`nse_rust_backtest` — net delta, margin, itemized costs, metrics)

See [docs/rust_cpp_port.md](../docs/rust_cpp_port.md) for current Python signatures, Arrow/array
layouts, and golden parity-test requirements. Do not introduce Rust crates until Stage-1
measurements justify the build complexity.
