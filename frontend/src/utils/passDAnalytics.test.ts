import { describe, expect, it } from "vitest";
import type { EquityPoint, GreekAttributionItem } from "../api/types";
import {
  computeDrawdownPctSeries,
  computeResidualShare,
  normalizeComparisonEquity,
  reconcileWaterfall,
} from "./passDAnalytics";

function makeEquityPoint(
  trade_date: string,
  equity_net_inr: number,
  equity_gross_inr = equity_net_inr,
): EquityPoint {
  return {
    trade_date,
    underlying_spot: 24000,
    cash_inr: equity_net_inr,
    option_mtm_inr: 0,
    equity_net_inr,
    equity_gross_inr,
    drawdown_net_pct: 0,
    drawdown_gross_pct: 0,
    daily_gross_pnl_inr: 0,
    daily_net_pnl_inr: 0,
    daily_option_gross_pnl_inr: 0,
    daily_hedge_gross_pnl_inr: 0,
    daily_explicit_charges_inr: 0,
    daily_slippage_inr: 0,
    daily_total_costs_inr: 0,
    theta_pnl_inr: 0,
    vega_pnl_inr: 0,
    option_delta_pnl_inr: 0,
    option_gamma_pnl_inr: 0,
    hedged_delta_gamma_pnl_inr: 0,
    residual_higher_order_pnl_inr: 0,
    rolling_sharpe_63d: null,
    rolling_sharpe_252d: null,
    has_open_position: false,
    open_position_id: null,
    hedge_signed_lots: 0,
    net_delta_lots: 0,
    portfolio_gamma_units: 0,
    portfolio_theta_per_day_inr: 0,
    portfolio_vega_inr: 0,
    required_span_inr: 0,
    required_exposure_inr: 0,
    total_required_margin_inr: 0,
    margin_utilization_pct: 0,
    margin_approved: true,
    signal_action: null,
    entry_skip_reason: null,
    exit_reason: null,
    period_tag: "in_sample",
  };
}

describe("passDAnalytics", () => {
  it("computes underwater drawdown against a known equity array", () => {
    const dd = computeDrawdownPctSeries([100, 120, 90, 96, 120, 108]);
    const expected = [0, 0, -25, -20, 0, -10];
    expect(dd).toHaveLength(expected.length);
    expected.forEach((exp, i) => {
      expect(dd[i]).toBeCloseTo(exp, 9);
    });
  });

  it("reconciles waterfall parts to net PnL and flags mismatch", () => {
    const balanced: GreekAttributionItem[] = [
      { component: "theta", label: "Theta", value_inr: 10000 },
      { component: "vega", label: "Vega", value_inr: 1500 },
      { component: "option_delta_gamma", label: "Option Delta/Gamma", value_inr: 1000 },
      { component: "hedge", label: "Futures Hedge", value_inr: 1817.2 },
      { component: "residual", label: "Residual", value_inr: 0 },
      { component: "explicit_charges", label: "Explicit Charges", value_inr: -362 },
      { component: "slippage", label: "Slippage", value_inr: -133 },
      { component: "net_pnl", label: "Net PnL", value_inr: 13822.2 },
    ];
    const ok = reconcileWaterfall(balanced);
    expect(ok.isMismatch).toBe(false);
    expect(ok.diff).toBeCloseTo(0, 6);

    const mismatched: GreekAttributionItem[] = [
      { component: "theta", label: "Theta", value_inr: 0 },
      { component: "net_pnl", label: "Net PnL", value_inr: 1500 },
    ];
    const bad = reconcileWaterfall(mismatched);
    expect(bad.isMismatch).toBe(true);
    expect(bad.diff).toBe(-1500);
  });

  it("flags residual share warning strictly when exceeding threshold", () => {
    const under = computeResidualShare({ residual_pnl_inr: 250, gross_pnl_inr: 1000 }, 25);
    expect(under.sharePct).toBeCloseTo(25, 6);
    expect(under.exceedsThreshold).toBe(false);

    const over = computeResidualShare({ residual_pnl_inr: -260, gross_pnl_inr: 1000 }, 25);
    expect(over.sharePct).toBeCloseTo(26, 6);
    expect(over.exceedsThreshold).toBe(true);
  });

  it("normalizes comparison equity curve to primary run starting capital", () => {
    const primary = [
      makeEquityPoint("2025-01-01", 2_500_000),
      makeEquityPoint("2025-01-02", 2_550_000),
    ];
    const cmp = [
      makeEquityPoint("2025-01-01", 100_000),
      makeEquityPoint("2025-01-02", 110_000),
    ];
    const norm = normalizeComparisonEquity(primary, cmp, "net");
    expect(norm).toEqual([
      { time: "2025-01-01", value: 2_500_000 },
      { time: "2025-01-02", value: 2_750_000 },
    ]);
  });
});
