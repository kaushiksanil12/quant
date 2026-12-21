import { describe, expect, it } from "vitest";
import type { ForecastPoint, LegCostRow, TradeSummaryRow } from "../api/types";
import {
  alignForecastsAtMadeDate,
  buildForecastErrorAtOutcomeDate,
  buildTradeBands,
  buildTradeMarkers,
  downsampleMinMaxPoints,
  getExitReasonColor,
} from "./strategyCharts";

const SAMPLE_TRADE: TradeSummaryRow = {
  position_id: "POS-0001",
  structure_type: "SHORT_STRADDLE",
  entry_signal_date: "2024-07-15",
  entry_date: "2024-07-16",
  exit_date: "2024-08-01",
  exit_reason: "PROFIT_TARGET",
  target_expiry: "2024-08-29",
  atm_strike: 24500,
  lots: 1,
  lot_size: 50,
  initial_credit_ref_inr: 16000,
  initial_credit_exec_inr: 15940,
  gross_option_pnl_inr: 8000,
  gross_hedge_pnl_inr: 400,
  explicit_charges_inr: 320,
  slippage_inr: 120,
  total_costs_inr: 440,
  net_pnl_inr: 7960,
  holding_trading_days: 12,
  hedge_rebalance_count: 1,
  is_closed: true,
  period_tag: "in_sample",
};

const SAMPLE_HEDGE_FILL: LegCostRow = {
  fill_id: "FILL-0003",
  leg_id: "POS-0001-HEDGE_REBAL",
  trade_tag: "HEDGE_REBAL",
  signal_date: "2024-07-23",
  fill_date: "2024-07-24",
  quote_date: "2024-07-24",
  contract_symbol: "NIFTYFUT",
  instrument_type: "FUTIDX",
  side: "BUY",
  execution_channel: "MARKET_ORDER",
  quantity_lots: 1,
  lot_size: 50,
  quantity_units: 50,
  reference_price: 24600,
  effective_fill_price: 24600.25,
  turnover_inr: 1230000,
  slippage_per_unit_inr: 0.25,
  slippage_inr: 12.5,
  brokerage_inr: 20,
  stt_inr: 0,
  exchange_txn_inr: 15,
  sebi_turnover_inr: 1.2,
  stamp_duty_inr: 24,
  gst_inr: 6.5,
  total_charges_inr: 66.7,
  total_cost_with_slippage_inr: 79.2,
  cost_schedule_version: "v2",
  is_placeholder_schedule: true,
};

describe("strategyCharts utilities", () => {
  it("places entry marker strictly at fill date (t+1), never signal date", () => {
    const markers = buildTradeMarkers({
      trades: [SAMPLE_TRADE],
      fills: [SAMPLE_HEDGE_FILL],
      showHedges: true,
      palette: "colorblind",
    });

    const entry = markers.find((m) => m.kind === "entry");
    const exit = markers.find((m) => m.kind === "exit");
    const hedge = markers.find((m) => m.kind === "hedge");

    expect(entry).toBeDefined();
    expect(entry?.time).toBe("2024-07-16");
    expect(entry?.time).not.toBe(SAMPLE_TRADE.entry_signal_date);
    expect(entry?.signalDate).toBe("2024-07-15");
    expect(exit?.time).toBe("2024-08-01");
    expect(exit?.netPnlInr).toBe(7960);
    expect(hedge?.time).toBe("2024-07-24");
    expect(hedge?.itemizedCharges?.brokerage).toBe(20);
  });

  it("maps distinct exit-reason colors for colorblind-safe and default palettes", () => {
    const cbColors = new Set([
      getExitReasonColor("PROFIT_TARGET", "colorblind"),
      getExitReasonColor("STOP_LOSS", "colorblind"),
      getExitReasonColor("EXIT_DTE", "colorblind"),
      getExitReasonColor("EXPIRY", "colorblind"),
      getExitReasonColor("MARGIN_SHORTFALL", "colorblind"),
    ]);
    expect(cbColors.size).toBe(5);
    expect(getExitReasonColor("PROFIT_TARGET", "default")).not.toBe(
      getExitReasonColor("STOP_LOSS", "default"),
    );
  });

  it("keeps forecasts anchored at date MADE and scores errors at outcome_known_date", () => {
    const points: ForecastPoint[] = [
      {
        date: "2024-07-01",
        rv_forecast: 0.16,
        fold_id: 1,
        y_true: 0.14,
        forecast_error: -0.02,
        forecast_minus_realized: 0.02,
        outcome_known_date: "2024-07-30",
      },
      {
        date: "2024-07-02",
        rv_forecast: 0.18,
        fold_id: 1,
        y_true: 0.21,
        forecast_error: 0.03,
        forecast_minus_realized: -0.03,
        outcome_known_date: "2024-07-31",
      },
    ];

    const made = alignForecastsAtMadeDate(points);
    expect(made.map((p) => p.time)).toEqual(["2024-07-01", "2024-07-02"]);

    const errs = buildForecastErrorAtOutcomeDate(points, 2);
    expect(errs.map((e) => e.time)).toEqual(["2024-07-30", "2024-07-31"]);
    expect(errs[0]?.forecastMinusRealized).toBeCloseTo(0.02, 6);
    expect(errs[1]?.rollingRmse).toBeCloseTo(Math.sqrt((0.0004 + 0.0009) / 2), 6);
    expect(errs[1]?.rollingQlike).not.toBeNull();
  });

  it("builds one trade band per trade and preserves min/max during downsampling", () => {
    const bands = buildTradeBands([SAMPLE_TRADE], "colorblind");
    expect(bands).toHaveLength(1);
    expect(bands[0]?.startDate).toBe("2024-07-16");
    expect(bands[0]?.endDate).toBe("2024-08-01");

    const n = 20_000;
    const series = Array.from({ length: n }, (_, i) => ({
      time: `d-${i}`,
      value: i === 4_321 ? -777.5 : i === 15_678 ? 999.25 : Math.sin(i / 50),
    }));
    const sampled = downsampleMinMaxPoints(series, 400);
    expect(sampled.length).toBeLessThanOrEqual(400);
    expect(sampled[0]?.time).toBe("d-0");
    expect(sampled[sampled.length - 1]?.time).toBe(`d-${n - 1}`);
    expect(Math.min(...sampled.map((p) => p.value))).toBeCloseTo(-777.5);
    expect(Math.max(...sampled.map((p) => p.value))).toBeCloseTo(999.25);
  });
});
