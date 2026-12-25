import { act, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useLiveCollectorStream } from "../api/hooks";
import type { LiveHealthResponse, LiveMarketResponse, LiveVolatilityResponse } from "../api/types";
import { LiveHealthPanel } from "./LiveHealthPanel";
import { LiveStatusStrip } from "./LiveStatusStrip";
import { LiveStreamProvider, isLiveHealthStale } from "./LiveStreamContext";
import { LiveMarketPage } from "../views/LiveMarketPage";

vi.mock("./EChartFrame", () => ({
  EChartFrame: ({ title, isEmpty, emptyMessage }: { title: string; isEmpty?: boolean; emptyMessage?: string }) => (
    <div data-testid="mock-echart">
      <span>{title}</span>
      {isEmpty && <span>{emptyMessage}</span>}
    </div>
  ),
}));

const BASE_HEALTH: LiveHealthResponse = {
  status: "healthy",
  updated_at_ist: "2026-12-24T15:40:12+05:30",
  trade_date: "2026-12-24",
  collector_data_dir: "/data",
  day_dir_exists: true,
  parts_seen_count: 100,
  last_part_name: "part-0100.parquet",
  last_part_age_seconds: 12.5,
  flush_lag_ms: 400,
  rows_ingested: 250000,
  new_rows_last_poll: 500,
  stale_rows: 25,
  stale_rate: 0.0001,
  market_is_open: true,
  market_session_label: "OPEN",
  market_is_expiry_day: false,
  market_open_ist: "09:15",
  market_close_ist: "15:45",
  gaps_today_count: 2,
  gaps_today_seconds: 42.5,
  gaps_today: [
    {
      gap_start_ist: "2026-12-24T10:15:00",
      gap_end_ist: "2026-12-24T10:15:30",
      duration_ms: 30000,
      reason: "tick_silence",
    },
  ],
  quality_report_status: "PASS",
  quality_report: { status: "PASS", reasons: ["gap_check_warn_only"] },
  compacted_fallback_used: false,
  compacted_fallback_count: 0,
  last_bar_close_ist: "2026-12-24T15:40:00",
  bars_emitted_last_poll: 1,
  disk_free_gb: 25.0,
  mem_available_mb: 512.0,
  model_status: "no_model",
  last_error: null,
};

const BASE_MARKET: LiveMarketResponse = {
  updated_at_ist: "2026-12-24T15:40:12+05:30",
  trade_date: "2026-12-24",
  last_epoch_ms: 1700000000000,
  spot: { ltp: 25526.0, received_at_ist: "2026-12-24T15:40:12" },
  future: { ltp: 25560.5, basis_pts: 34.5 },
  vix: { ltp: 13.05, received_at_ist: "2026-12-24T15:40:12" },
  basis_pts: 34.5,
  bars_closed_count: 77,
  last_bar_close_ist: "2026-12-24T15:40:00",
  closed_bars_session_label: "PREVIOUS_SESSION",
  closed_bars_trade_date: "2026-12-24",
  closed_spot_5m: [
    {
      trade_date: "2026-12-24",
      bar_start_ist: "2026-12-24T09:15:00",
      bar_close_ist: "2026-12-24T09:20:00",
      open: 25450,
      high: 25480,
      low: 25440,
      close: 25470,
      tick_count: 100,
      emitted_at_ist: null,
    },
  ],
  options_snapshot: [
    {
      trading_symbol: "NIFTY26DEC25500CE",
      option_type: "CE",
      strike_price: 25500,
      expiry_date: "2026-12-29",
      bid: 139.5,
      ask: 140.0,
      spread_pts: 0.5,
      full_spread_bps: 35.8,
      iv: 0.105,
      delta: 0.52,
      theta_per_day: -10.5,
      received_at_ist: "2026-12-24T15:40:12",
    },
  ],
  model_status: "no_model",
};

const BASE_VOL: LiveVolatilityResponse = {
  updated_at_ist: "2026-12-24T15:40:12+05:30",
  trade_date: "2026-12-24",
  closed_bars_count: 77,
  return_intervals_count: 76,
  realized_var_intraday_so_far: 0.00004,
  realized_vol_intraday_pace_ann: 0.10,
  realized_vol_reason: null,
  spot_ltp: 25526.0,
  india_vix_level: 13.05,
  basis_pts: 34.5,
  atm_expiry_date: "2026-12-29",
  atm_strike: 25500,
  atm_iv_ce: 0.105,
  atm_iv_pe: 0.101,
  atm_iv_mid: 0.103,
  atm_iv_reason: null,
  next_expiry_date: "2027-01-05",
  next_atm_iv_mid: 0.118,
  iv_term_slope: 0.015,
  rv_to_atm_iv_ratio: 0.97,
  vol_regime: "LOW_VOL",
  vol_regime_source: "atm_iv_mid",
  vol_regime_thresholds: { low_below: 0.12, high_above: 0.2 },
  hmm_status: "disabled_pending_positive_oos_ev",
  model_status: "no_model",
  model_version: null,
  trained_cutoff: null,
  har_rv_h1_forecast_ann: null,
  har_rv_h1_forecast_source: null,
  cheapness_allow_entry: null,
  cheapness_ratio: null,
  cheapness_reason: "no_model",
};

class MockEventSource {
  static instances: MockEventSource[] = [];
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  listeners: Record<string, Array<(ev: MessageEvent<string>) => void>> = {};
  closed = false;

  constructor(public url: string) {
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, cb: (ev: MessageEvent<string>) => void) {
    (this.listeners[type] ??= []).push(cb);
  }

  emit(type: string, data: unknown) {
    const ev = { data: JSON.stringify(data) } as MessageEvent<string>;
    for (const cb of this.listeners[type] ?? []) {
      cb(ev);
    }
  }

  close() {
    this.closed = true;
  }
}

function StreamProbe({ enabled }: { enabled: boolean }) {
  const { streamState, health } = useLiveCollectorStream(enabled);
  return (
    <div>
      <span data-testid="probe-state">{streamState}</span>
      <span data-testid="probe-status">{health?.status ?? "none"}</span>
    </div>
  );
}

describe("Live frontend/backend integration", () => {
  afterEach(() => {
    MockEventSource.instances = [];
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("detects stale health when status is stale or age exceeds 60s during open market", () => {
    expect(isLiveHealthStale(BASE_HEALTH)).toBe(false);
    expect(isLiveHealthStale({ ...BASE_HEALTH, status: "stale" })).toBe(true);
    expect(isLiveHealthStale({ ...BASE_HEALTH, last_part_age_seconds: 75, market_is_open: true })).toBe(
      true,
    );
    expect(
      isLiveHealthStale({ ...BASE_HEALTH, last_part_age_seconds: 500, market_is_open: false }),
    ).toBe(false);
  });

  it("reconnects SSE with backoff after error and returns to live", () => {
    vi.useFakeTimers();
    vi.stubGlobal("EventSource", MockEventSource);

    render(<StreamProbe enabled={true} />);
    expect(screen.getByTestId("probe-state")).toHaveTextContent("connecting");
    const first = MockEventSource.instances[0]!;

    act(() => {
      first.onopen?.();
    });
    expect(screen.getByTestId("probe-state")).toHaveTextContent("live");

    act(() => {
      first.onerror?.();
    });
    expect(first.closed).toBe(true);
    expect(screen.getByTestId("probe-state")).toHaveTextContent("reconnecting");

    act(() => {
      vi.advanceTimersByTime(2100);
    });
    expect(MockEventSource.instances.length).toBe(2);
    const second = MockEventSource.instances[1]!;
    act(() => {
      second.emit("health", BASE_HEALTH);
    });
    expect(screen.getByTestId("probe-state")).toHaveTextContent("live");
    expect(screen.getByTestId("probe-status")).toHaveTextContent("healthy");
  });

  it("renders status strip, LiveMarketPage, gaps, stale/closed banners, and no order buttons", async () => {
    vi.stubGlobal("EventSource", MockEventSource);
    const staleHealth: LiveHealthResponse = {
      ...BASE_HEALTH,
      status: "stale",
      market_is_open: false,
      market_session_label: "HOLIDAY",
      last_part_age_seconds: 120,
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/auth/status")) {
          return new Response(JSON.stringify({ auth_enabled: true, authenticated: true }), {
            status: 200,
          });
        }
        if (url.includes("/live/health")) {
          return new Response(JSON.stringify(staleHealth), { status: 200 });
        }
        if (url.includes("/live/market")) {
          return new Response(JSON.stringify(BASE_MARKET), { status: 200 });
        }
        if (url.includes("/live/volatility")) {
          return new Response(JSON.stringify(BASE_VOL), { status: 200 });
        }
        return new Response("{}", { status: 404 });
      }),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <LiveStreamProvider>
          <LiveStatusStrip />
          <LiveMarketPage />
          <LiveHealthPanel />
        </LiveStreamProvider>
      </QueryClientProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId("live-stale-banner")).toBeInTheDocument();
    });
    expect(screen.getByTestId("status-strip-paper-mode")).toHaveTextContent("PAPER MODE");
    expect(screen.getByTestId("status-strip-collector")).toHaveTextContent("▲ STALE");
    expect(screen.getByTestId("status-strip-market")).toHaveTextContent("HOLIDAY");
    expect(screen.getByTestId("status-strip-data-ts")).toHaveTextContent("15:40:12 IST");
    expect(screen.getByTestId("live-market-closed-banner")).toBeInTheDocument();
    expect(screen.getAllByText(/PREVIOUS SESSION \(2026-12-24\)/).length).toBeGreaterThanOrEqual(
      1,
    );
    expect(screen.getByText("NIFTY26DEC25500CE")).toBeInTheDocument();
    expect(screen.getByTestId("live-gaps-today")).toHaveTextContent("tick_silence");
    expect(screen.getByTestId("live-quality-reasons")).toHaveTextContent("gap_check_warn_only");
    // Strictly read-only UI: no order buttons anywhere.
    expect(screen.queryByRole("button", { name: /buy|sell|place order/i })).toBeNull();
    // Single shared SSE connection across strip + live page + health panel + volatility panel.
    expect(MockEventSource.instances.length).toBe(1);
  });
});
