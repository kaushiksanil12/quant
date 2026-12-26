# Pre-Registered Forward Paper-Trading Protocol: `W2_IVR40_WEEKLY_PAPER_V1`

## 1. Epistemic Status of Prior Data
- **Historical NSE Bhavcopy (`2015-01-01` to `2026-12-18`) is SPENT.** Both the IS grid (`2015–2025`) and the previously evaluated 12-month holdout (`11` trades) have been observed across parameter design and diagnostics. **No historical period may be reused for further threshold tuning or model selection.**
- **HAR-RV forecast claim removed from W2.** Ablation over `2019–2026` showed that `W2` (`cm_30d_iv_rank > 40`, `DTE in [5, 14]`, zero RV gate) yields `94` trades, `₹272,223` net PnL (`Sharpe +0.752`), whereas adding `atm_iv - har_rv5 > 0.005` passes `318/326` (`97.5%`) of `IVR > 40` candidate days and slightly degrades results (`92` trades, `₹247,212`, `Sharpe +0.680`). HAR-RV forecast error (`RMSE ~0.0445`, 4.5 vol pts) is ~9x larger than a `0.5` vol pt filter.

---

## 2. Frozen Strategy & Risk Parameters (No Changes Permitted During Trial)

| Parameter | Frozen Value | Source / Rationale |
|---|---:|---|
| Strategy Type | Short NIFTY ATM Straddle (Weekly) | One position at a time |
| Entry DTE Window | `[5, 14]` calendar days | Weekly expiry cycle |
| Entry Regime Filter | `cm_30d_iv_rank > 40.0` (252d rolling) | Pure IVR gate (`rv_forecast_gate_enabled: false`) |
| IV Surface Hygiene | `volume_contracts >= 50` & `|settle - close|/close <= 0.15` | Eliminates theoretical-settle / 1-lot noise seen in `2021`/`2023` |
| Profit Target / Time Exit / Stop | `50%` credit / `1 DTE` / `2.0x` credit stop | Fixed asymmetric tail cap |
| Daily EOD Delta Hedge | Near-month futures, band `0.35` lots | Whole-lot rounding at `t+1` fill |
| Capital & Max Size | `₹25,00,000`, **max `2` lots** | `~51.5%` fixed / `68.0%` VIX-scaled peak utilization historically |
| Margin Rule | VIX-scaled SPAN (`12% * clip(VIX/15, 1x..4x)`) + `2%` Exposure + **`+2%` expiry-day short ELM** | Aligned with `SEBI/HO/MRD/TPD-1/P/CIR/2024/132` (`2024-11-20`+) |

---

## 3. Data Collection Prerequisites (Start Immediately)
Before paper PnL is eligible for validation, log **live L1 broker bid/ask snapshots** 3x/day (`09:30, 12:30, 15:15 IST`) via [`scripts/log_spreads.py`](../scripts/log_spreads.py):
- Front weekly & near-monthly NIFTY ATM CE/PE (`±2.5%` strikes).
- Near-month NIFTY futures (`FUTIDX`).
- Replace placeholder spreads in [`configs/domain/costs.yaml`](../configs/domain/costs.yaml) once `>= 15` trading days and `>= 30` snapshots per bucket are calibrated (`p75_spread_bps`). *(Intraday option research uses the separate verified [`configs/domain/costs_intraday_v2.yaml`](../configs/domain/costs_intraday_v2.yaml).)*

---

## 4. Minimum Sample Size & Evaluation Horizon
- **Minimum duration:** `>= 26` calendar weeks (**6 months**) of uninterrupted forward execution.
- **Minimum trade count:** `>= 30` closed weekly trades (`W2` averages `~12` trades/year; reaching `30` selective trades at `IVR > 40` may take `18–30` months — **do not lower `IVR > 40` mid-trial to force trade count**).
- **Mandatory benchmark:** Net PnL **after live-logged bid-ask slippage + Budget 2026 statutory charges (`0.05%` futures STT, `0.15%` options sell/exercise STT)** vs unencumbered `6.5%` T-bill cash yield on `₹25,00,000` capital.

---

## 5. Explicit Kill / Drop Criteria (`W2` Is Dropped If...)
1. **Negative expectancy at gate:** Spread-calibrated Net Derivatives PnL `<= ₹0` once `30` closed trades (or `26` weeks with `>= 15` trades) complete.
2. **Drawdown breach:** Peak-to-trough paper drawdown on `₹25,00,000` capital exceeds **`-10.0%` (`-₹2,50,000`)**. *(Note: single-day `±10%` overnight gap at 2 lots already risks `-10.9%` to `-12.0%` capital loss under Black-76 stress tests.)*
3. **Consecutive stop-outs:** `>= 5` consecutive `2.0x`-credit stop-loss exits (regime shift / structural underpricing of weekly gamma).
4. **Spread invalidation:** Calibrated live `P75` bid-ask spread exceeds **`5.0 bps` on futures** or **`60.0 bps` on ATM weekly options** (rendering delta-hedged weekly straddles structurally cost-dominated).
5. **Margin deleveraging failure:** Any live VIX-scaled margin shortfall (`margin_utilization > 85%`) forcing position liquidation at `<= 2` lots.
6. **Persistent sub-T-bill return:** After full evaluation window (`>= 30` trades), Collateralized CAGR fails to beat `6.5%` T-bill risk-free yield by at least `+1.0%` net of taxes/slippage (risk premium too thin vs `-11%` overnight gap exposure).
