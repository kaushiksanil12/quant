import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { RunListItem } from "../api/types";
import { DataQualityPage } from "./DataQualityPage";
import { PaperTradingPage } from "./PaperTradingPage";
import { RobustnessPage } from "./RobustnessPage";

vi.mock("../components/ChartFrame", () => ({
  ChartFrame: ({ title }: { title: string }) => <div data-testid="chart-mock">{title}</div>,
}));

vi.mock("../components/EChartFrame", () => ({
  EChartFrame: ({ title }: { title: string }) => <div data-testid="echart-mock">{title}</div>,
}));

vi.mock("../api/hooks", () => ({
  useAuthStatusQuery: () => ({
    data: { auth_enabled: false, authenticated: false },
    isLoading: false,
    isError: false,
    refetch: async () => undefined,
  }),
  useLiveCollectorStream: () => ({
    streamState: "disabled",
    health: null,
    market: null,
    volatility: null,
  }),
  useRunSummaryQuery: () => ({
    data: {
      period_start: "2024-07-01",
      period_end: "2025-03-31",
      holdout_start: null,
      holdout_end: null,
      sample_size: { num_trades: 20, num_trading_days: 180, low_sample_warning: true, threshold: 100 },
      dsr_table: [],
      bootstrap_cis: [],
      available_reports: [],
    },
    isError: false,
  }),
  useParameterGridQuery: () => ({
    data: {
      available: true,
      is_in_sample: true,
      rows: [
        {
          iv_rank_threshold: 50,
          iv_rv_threshold: 0.01,
          stop_loss_multiple: 2.0,
          num_trades: 40,
          net_sharpe: 0.2,
          net_total_pnl_inr: 10000,
          is_best_cell: false,
        },
        {
          iv_rank_threshold: 60,
          iv_rv_threshold: 0.01,
          stop_loss_multiple: 2.0,
          num_trades: 18,
          net_sharpe: 1.5,
          net_total_pnl_inr: 90000,
          is_best_cell: true,
        },
      ],
    },
    isError: false,
    isLoading: false,
  }),
  useCostSensitivityQuery: () => ({ data: { available: false, rows: [] }, isError: false }),
  useStressQuery: () => ({ data: { available: false, rows: [] }, isError: false }),
  useRunReportQuery: () => ({ data: null, isError: false }),
  useQualityQuery: () => ({
    data: {
      available: true,
      summary: {
        total_days: 2,
        passed_days: 1,
        failed_days: 1,
        parity_flagged_days: 1,
        mean_iv_solver_failure_rate: 0.16,
        max_iv_solver_failure_rate: 0.3,
      },
      rows: [
        {
          trade_date: "2024-07-01",
          quality_gate_passed: true,
          iv_solver_failure_rate: 0.02,
          duplicate_contract_rows: 0,
          stale_settle_rows: 0,
          oi_jump_outlier_rows: 0,
          parity_violation_rows: 0,
        },
        {
          trade_date: "2024-07-02",
          quality_gate_passed: false,
          iv_solver_failure_rate: 0.3,
          duplicate_contract_rows: 1,
          stale_settle_rows: 2,
          oi_jump_outlier_rows: 0,
          parity_violation_rows: 1,
          parity_flagged: true,
        },
      ],
      cache_freshness: null,
    },
    isError: false,
    isLoading: false,
  }),
  useRunEquityQuery: () => ({ data: { available: true, points: [] }, isError: false }),
  useQualityAnomaliesQuery: () => ({
    data: { available: false, total_anomalies: 0, check_counts: {}, rows: [] },
    isError: false,
  }),
  usePaperStatusQuery: () => ({
    data: undefined,
    isError: false,
    isLoading: false,
  }),
  useRunTradesQuery: () => ({
    data: { trades: [], paper_fills: [] },
    isError: false,
    isLoading: false,
  }),
  useRunFillsQuery: () => ({
    data: { fills: [] },
    isError: false,
    isLoading: false,
  }),
}));

const btRun: RunListItem = {
  id: "fixture_bt",
  name: "Fixture BT",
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
  num_trading_days: 180,
  num_trades: 20,
  banners: [],
  available_sources: {},
  empty_state_message: null,
  equity_curve_matches_trade_log: true,
};

describe("Pass E views", () => {
  it("shows plateau warning on Robustness page when chosen cell is a narrow peak", () => {
    render(<RobustnessPage activeRun={btRun} />);
    expect(screen.getByTestId("plateau-warning")).toBeInTheDocument();
    expect(screen.getByText(/NARROW ISOLATED PEAK WARNING/i)).toBeInTheDocument();
  });

  it("shows Paper Trading empty state with instructions when no paper run exists", () => {
    render(<PaperTradingPage activeRun={btRun} runs={[btRun]} />);
    expect(screen.getByTestId("paper-empty-state")).toBeInTheDocument();
    expect(screen.getByText(/configs\/dashboard\/runs\.yaml/i)).toBeInTheDocument();
  });

  it("displays DEGRADED days badge on Data Quality page", () => {
    render(<DataQualityPage activeRun={btRun} />);
    expect(screen.getByTestId("degraded-days-badge")).toHaveTextContent("1 DEGRADED day(s)");
  });
});
