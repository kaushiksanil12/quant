import { describe, expect, it } from "vitest";
import type { KillSwitchLimits } from "../api/types";
import {
  bucketQualityCalendar,
  buildHeatmapMatrix,
  computePlateauDiagnostic,
  evaluateKillSwitches,
  findBreakevenSpread,
} from "./passEAnalytics";

describe("passEAnalytics", () => {
  it("marks chosen heatmap cell and flags cells with fewer than 30 trades", () => {
    const rows = [
      {
        iv_rank_threshold: 50,
        iv_rv_threshold: 0.01,
        stop_loss_multiple: 2.0,
        num_trades: 45,
        net_sharpe: 0.6,
        net_total_pnl_inr: 50000,
        is_best_cell: false,
      },
      {
        iv_rank_threshold: 60,
        iv_rv_threshold: 0.01,
        stop_loss_multiple: 2.0,
        num_trades: 18,
        net_sharpe: 1.4,
        net_total_pnl_inr: 90000,
        is_best_cell: true,
      },
    ];
    const mat = buildHeatmapMatrix(rows, 2.0, 30);
    expect(mat.cells).toHaveLength(2);
    const chosen = mat.cells.find((c) => c.isBestCell);
    const stable = mat.cells.find((c) => !c.isBestCell);
    expect(chosen?.ivRank).toBe(60);
    expect(chosen?.isUnreliable).toBe(true);
    expect(stable?.isUnreliable).toBe(false);

    const plateau = computePlateauDiagnostic(rows, 0.25);
    expect(plateau.isNarrowPeak).toBe(true);
    expect(plateau.sharpeGap).toBeCloseTo(0.8, 6);
  });

  it("finds exact breakeven cost multiplier crossover via linear interpolation", () => {
    const rows = [
      { cost_multiplier: 1.0, net_total_pnl_inr: 10000 },
      { cost_multiplier: 2.0, net_total_pnl_inr: -10000 },
    ];
    const be = findBreakevenSpread(rows);
    expect(be.hasCrossover).toBe(true);
    expect(be.crossoverMultiplier).toBeCloseTo(1.5, 6);
    expect(be.firstNegativeMultiplier).toBe(2.0);

    const alwaysPos = findBreakevenSpread([
      { cost_multiplier: 1.0, net_total_pnl_inr: 5000 },
      { cost_multiplier: 2.0, net_total_pnl_inr: 1000 },
    ]);
    expect(alwaysPos.hasCrossover).toBe(false);
  });

  it("buckets daily quality status into OK and DEGRADED", () => {
    const res = bucketQualityCalendar([
      {
        trade_date: "2025-01-01",
        quality_gate_passed: true,
        iv_solver_failure_rate: 0.02,
        parity_flagged: false,
        duplicate_contract_rows: 0,
        stale_settle_rows: 1,
        oi_jump_outlier_rows: 0,
      },
      {
        trade_date: "2025-01-02",
        quality_gate_passed: false,
        iv_solver_failure_rate: 0.31,
        parity_flagged: true,
        duplicate_contract_rows: 2,
        stale_settle_rows: 5,
        oi_jump_outlier_rows: 3,
      },
    ]);
    expect(res[0]?.status).toBe("OK");
    expect(res[1]?.status).toBe("DEGRADED");
    expect(res[1]?.parityFlagged).toBe(true);
    expect(res[1]?.duplicates).toBe(2);
  });

  it("evaluates kill-switch boundaries accurately as PASS, BREACH, or PENDING", () => {
    const limits: KillSwitchLimits = {
      strategy_id: "W2_TEST",
      registration_date: "2026-12-20",
      sample_status: "FORWARD_ONLY",
      min_closed_trades: 30,
      min_calendar_weeks: 26,
      max_drawdown_pct: 10.0,
      min_spread_adjusted_net_pnl_inr: 0.0,
      max_consecutive_stop_losses: 5,
      max_forced_margin_shortfalls: 0,
      max_p75_fut_spread_bps: 5.0,
      max_p75_opt_spread_bps: 60.0,
    };

    // Exact safe boundary values with 30 trades
    const passRes = evaluateKillSwitches(limits, {
      closedTrades: 30,
      calendarWeeks: 26,
      maxDrawdownPct: 10.0,
      netPnlInr: 1.0,
      consecutiveStopLosses: 4,
      forcedMarginShortfalls: 0,
      p75FutSpreadBps: 5.0,
      p75OptSpreadBps: 60.0,
    });
    expect(passRes.every((r) => r.status === "PASS")).toBe(true);

    // Exact breach boundary values
    const breachRes = evaluateKillSwitches(limits, {
      closedTrades: 30,
      calendarWeeks: 26,
      maxDrawdownPct: 10.01,
      netPnlInr: 0.0,
      consecutiveStopLosses: 5,
      forcedMarginShortfalls: 1,
      p75FutSpreadBps: 5.1,
      p75OptSpreadBps: 60.1,
    });
    const byName = new Map(breachRes.map((r) => [r.criterion, r.status]));
    expect(byName.get("Maximum drawdown %")).toBe("BREACH");
    expect(byName.get("Spread-adjusted net PnL")).toBe("BREACH");
    expect(byName.get("Consecutive stop losses")).toBe("BREACH");
    expect(byName.get("Forced margin shortfalls")).toBe("BREACH");
    expect(byName.get("Calibrated P75 futures spread")).toBe("BREACH");
    expect(byName.get("Calibrated P75 ATM option spread")).toBe("BREACH");
  });
});
