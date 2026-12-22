import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { RunListItem, TradeDetailResponse, TradeSummaryRow } from "../api/types";
import { TradeInspectorPage } from "./TradeInspectorPage";

const mockTrade: TradeSummaryRow = {
  position_id: "POS-0001",
  structure_type: "SHORT_STRADDLE",
  entry_signal_date: "2024-07-15",
  entry_date: "2024-07-16",
  exit_date: "2024-07-31",
  exit_reason: "PROFIT_TARGET",
  target_expiry: "2024-08-07",
  atm_strike: 23700,
  lots: 1,
  lot_size: 50,
  initial_credit_ref_inr: 16000,
  initial_credit_exec_inr: 15940,
  gross_option_pnl_inr: 12500,
  gross_hedge_pnl_inr: 1817.2,
  explicit_charges_inr: 362,
  slippage_inr: 133,
  total_costs_inr: 495,
  net_pnl_inr: 13822.2,
  holding_trading_days: 12,
  hedge_rebalance_count: 1,
  is_closed: true,
  period_tag: "in_sample",
};

const mockDetailFull: TradeDetailResponse = {
  run_id: "fixture_standard",
  trade: mockTrade,
  timeline_source: "open_position_id",
  timeline: [
    {
      trade_date: "2024-07-16",
      underlying_spot: 23700,
      daily_gross_pnl_inr: 5000,
      daily_net_pnl_inr: 4800,
      cumulative_net_pnl_inr: 4800,
      net_delta_lots: 0.05,
      hedge_signed_lots: 0,
      margin_utilization_pct: 12,
      theta_pnl_inr: 5000,
      vega_pnl_inr: 0,
      hedged_delta_gamma_pnl_inr: 0,
      daily_hedge_gross_pnl_inr: 0,
      residual_higher_order_pnl_inr: 0,
      daily_total_costs_inr: 200,
    },
  ],
  legs_and_hedges: [
    {
      fill_id: "FILL-001",
      leg_id: "LEG-1",
      trade_tag: "ENTRY_CE",
      signal_date: "2024-07-15",
      fill_date: "2024-07-16",
      quote_date: "2024-07-16",
      contract_symbol: "NIFTY23700CE",
      instrument_type: "OPTIDX",
      side: "SELL",
      execution_channel: "MARKET_ORDER",
      quantity_lots: 1,
      lot_size: 50,
      quantity_units: 50,
      reference_price: 165,
      effective_fill_price: 164.6,
      turnover_inr: 8250,
      slippage_per_unit_inr: 0.4,
      slippage_inr: 30,
      brokerage_inr: 20,
      stt_inr: 35,
      exchange_txn_inr: 16,
      sebi_turnover_inr: 1,
      stamp_duty_inr: 0,
      gst_inr: 11,
      total_charges_inr: 83,
      total_cost_with_slippage_inr: 113,
      cost_schedule_version: "v2-placeholder-fixture",
      is_placeholder_schedule: true,
    },
    {
      fill_id: "FILL-002",
      leg_id: "LEG-2",
      trade_tag: "EXIT_CE",
      signal_date: "2024-07-30",
      fill_date: "2024-07-31",
      quote_date: "2024-07-31",
      contract_symbol: "NIFTY23700CE",
      instrument_type: "OPTIDX",
      side: "BUY",
      execution_channel: "MARKET_ORDER",
      quantity_lots: 1,
      lot_size: 50,
      quantity_units: 50,
      reference_price: 40,
      effective_fill_price: 40.2,
      turnover_inr: 2000,
      slippage_per_unit_inr: 0.2,
      slippage_inr: 10,
      brokerage_inr: 20,
      stt_inr: 0,
      exchange_txn_inr: 4,
      sebi_turnover_inr: 0,
      stamp_duty_inr: 1,
      gst_inr: 4,
      total_charges_inr: 29,
      total_cost_with_slippage_inr: 39,
      cost_schedule_version: "v2-placeholder-fixture",
      is_placeholder_schedule: true,
    },
  ],
  cost_totals: { total_cost_with_slippage_inr: 152 },
  greek_attribution: [
    { component: "theta", label: "Theta", value_inr: 12500 },
    { component: "vega", label: "Vega", value_inr: 0 },
    { component: "option_delta_gamma", label: "Option Delta/Gamma", value_inr: 0 },
    { component: "hedge", label: "Futures Hedge", value_inr: 1817.2 },
    { component: "residual", label: "Residual", value_inr: 0 },
    { component: "explicit_charges", label: "Explicit Charges", value_inr: -362 },
    { component: "slippage", label: "Slippage", value_inr: -133 },
    { component: "net_pnl", label: "Net PnL", value_inr: 13822.2 },
  ],
  signal_vs_fill: [],
  banners: [],
  footer_disclaimer: "Research tool",
};

const activeRun: RunListItem = {
  id: "fixture_standard",
  name: "Fixture Standard",
  description: "",
  kind: "backtest",
  available: true,
  is_synthetic: true,
  is_placeholder_costs: true,
  sample_status: "SYNTHETIC_FIXTURE",
  period_start: "2024-07-01",
  period_end: "2025-03-31",
  holdout_start: null,
  holdout_end: null,
  num_trading_days: 190,
  num_trades: 1,
  banners: [],
  available_sources: {},
  empty_state_message: null,
  equity_curve_matches_trade_log: true,
};

let currentDetail: TradeDetailResponse = mockDetailFull;
let currentTradeRow: TradeSummaryRow = mockTrade;

vi.mock("../components/ChartFrame", () => ({
  ChartFrame: ({ title }: { title: string }) => <div data-testid="chart-mock">{title}</div>,
}));

vi.mock("../components/EChartFrame", () => ({
  EChartFrame: ({ title }: { title: string }) => <div data-testid="echart-mock">{title}</div>,
}));

vi.mock("../api/hooks", () => ({
  useRunSummaryQuery: () => ({
    data: {
      period_start: "2024-07-01",
      period_end: "2025-03-31",
      holdout_start: null,
      holdout_end: null,
      sample_size: { num_trades: 1, num_trading_days: 190, low_sample_warning: true, threshold: 100 },
    },
    isError: false,
  }),
  useRunTradesQuery: () => ({
    data: { trades: [currentTradeRow], empty_state_message: null },
    isLoading: false,
    isError: false,
  }),
  useTradeDetailQuery: () => ({
    data: currentDetail,
    isLoading: false,
    isError: false,
  }),
}));

describe("TradeInspectorPage", () => {
  beforeEach(() => {
    currentTradeRow = mockTrade;
    currentDetail = mockDetailFull;
  });

  it("renders itemized cost sum matching legs and placeholder schedule badge", () => {
    render(<TradeInspectorPage activeRun={activeRun} />);
    expect(screen.getByTestId("inspector-trade-id")).toHaveTextContent("POS-0001");
    expect(screen.getByText("PLACEHOLDER COST SCHEDULE")).toBeInTheDocument();
    // 113 + 39 = 152
    expect(screen.getByTestId("inspector-total-cost")).toHaveTextContent("₹152");
    expect(screen.queryByTestId("waterfall-mismatch-warning")).not.toBeInTheDocument();
  });

  it("handles missing optional columns and shows waterfall mismatch warning", () => {
    currentTradeRow = {
      ...mockTrade,
      position_id: "MIN-0001",
      target_expiry: null,
      atm_strike: null,
      lots: null,
      lot_size: null,
      initial_credit_exec_inr: null,
      initial_credit_ref_inr: null,
      exit_date: null,
      exit_reason: null,
      is_closed: false,
      net_pnl_inr: 1500,
    };
    currentDetail = {
      ...mockDetailFull,
      trade: currentTradeRow,
      timeline_source: "date_range_fallback",
      timeline: [],
      legs_and_hedges: [],
      greek_attribution: [
        { component: "theta", label: "Theta", value_inr: 0 },
        { component: "net_pnl", label: "Net PnL", value_inr: 1500 },
      ],
    };
    render(<TradeInspectorPage activeRun={activeRun} />);
    expect(screen.getByTestId("inspector-trade-id")).toHaveTextContent("MIN-0001");
    expect(screen.getByTestId("waterfall-mismatch-warning")).toBeInTheDocument();
    expect(
      screen.getByText(/No itemized fill cost rows found in cost_breakdown.parquet/i),
    ).toBeInTheDocument();
  });
});
