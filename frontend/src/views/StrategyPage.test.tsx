import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { RunListItem, TradeSummaryRow } from "../api/types";
import { StrategyPage } from "./StrategyPage";

const MOCK_TRADES: TradeSummaryRow[] = [
  {
    position_id: "POS-0001",
    structure_type: "SHORT_STRADDLE",
    entry_signal_date: "2024-07-15",
    entry_date: "2024-07-16",
    exit_date: "2024-07-30",
    exit_reason: "PROFIT_TARGET",
    target_expiry: "2024-08-29",
    atm_strike: 24500,
    lots: 1,
    lot_size: 50,
    initial_credit_ref_inr: 16000,
    initial_credit_exec_inr: 15940,
    gross_option_pnl_inr: 8000,
    gross_hedge_pnl_inr: 200,
    explicit_charges_inr: 300,
    slippage_inr: 100,
    total_costs_inr: 400,
    net_pnl_inr: 7800,
    holding_trading_days: 10,
    hedge_rebalance_count: 1,
    is_closed: true,
    period_tag: "in_sample",
  },
  {
    position_id: "POS-0002",
    structure_type: "SHORT_STRADDLE",
    entry_signal_date: "2024-08-12",
    entry_date: "2024-08-13",
    exit_date: "2024-08-28",
    exit_reason: "STOP_LOSS",
    target_expiry: "2024-09-26",
    atm_strike: 24700,
    lots: 1,
    lot_size: 50,
    initial_credit_ref_inr: 15000,
    initial_credit_exec_inr: 14940,
    gross_option_pnl_inr: -15000,
    gross_hedge_pnl_inr: -200,
    explicit_charges_inr: 300,
    slippage_inr: 100,
    total_costs_inr: 400,
    net_pnl_inr: -15600,
    holding_trading_days: 11,
    hedge_rebalance_count: 0,
    is_closed: true,
    period_tag: "in_sample",
  },
];

vi.mock("../api/hooks", () => ({
  useRunSummaryQuery: () => ({
    data: {
      period_start: "2024-07-01",
      period_end: "2024-09-30",
      holdout_start: null,
      holdout_end: null,
    },
    isError: false,
  }),
  useRunEquityQuery: () => ({
    data: {
      downsampled: false,
      points: [
        {
          trade_date: "2024-07-15",
          underlying_spot: 24500,
          signal_action: "ENTER_SHORT_STRADDLE",
          entry_skip_reason: null,
          exit_reason: null,
          has_open_position: false,
          open_position_id: null,
          net_delta_lots: 0,
          margin_utilization_pct: 0,
        },
        {
          trade_date: "2024-07-16",
          underlying_spot: 24520,
          signal_action: null,
          entry_skip_reason: null,
          exit_reason: null,
          has_open_position: true,
          open_position_id: "POS-0001",
          net_delta_lots: 0.05,
          margin_utilization_pct: 9.5,
        },
      ],
    },
    isError: false,
    refetch: vi.fn(),
  }),
  useRunTradesQuery: () => ({ data: { trades: MOCK_TRADES } }),
  useRunFillsQuery: () => ({ data: { fills: [] } }),
  useRunFeaturesQuery: () => ({ data: { available: false, available_columns: [], rows: [] } }),
  useRunForecastsQuery: () => ({ data: { points: [] } }),
}));

vi.mock("../components/ChartFrame", () => ({
  ChartFrame: (props: {
    title: string;
    markers?: { id: string }[];
    customShadeBands?: { key: string }[];
  }) => (
    <div
      data-testid={`mock-chart-${props.title.toLowerCase().replace(/\s+/g, "-")}`}
      data-marker-count={props.markers?.length ?? 0}
      data-band-count={props.customShadeBands?.length ?? 0}
    >
      {props.title}
    </div>
  ),
}));

const MOCK_RUN: RunListItem = {
  id: "fixture_standard",
  name: "Fixture Standard",
  description: "",
  kind: "backtest",
  available: true,
  is_synthetic: true,
  is_placeholder_costs: true,
  sample_status: "SYNTHETIC_FIXTURE",
  period_start: "2024-07-01",
  period_end: "2024-09-30",
  holdout_start: null,
  holdout_end: null,
  num_trading_days: 60,
  num_trades: 2,
  banners: [],
  available_sources: {},
  empty_state_message: null,
  equity_curve_matches_trade_log: true,
};

describe("StrategyPage", () => {
  it("matches trade band count and entry/exit marker count to the trade log", () => {
    render(<StrategyPage activeRun={MOCK_RUN} />);
    const mainChart = screen.getByTestId("mock-chart-nifty-spot-&-trade-markers");
    // 2 closed trades -> 2 shaded bands and 4 entry/exit markers (2 entries + 2 exits).
    expect(mainChart).toHaveAttribute("data-band-count", "2");
    expect(mainChart).toHaveAttribute("data-marker-count", "4");
    expect(screen.getByText("2 / 2 trades shown")).toBeInTheDocument();
  });
});
