import { describe, expect, it } from "vitest";
import {
  DEFAULT_DASHBOARD_STATE,
  decodeDashboardUrlState,
  encodeDashboardUrlState,
} from "./urlState";

describe("URL state encode/decode", () => {
  it("round-trips complete dashboard state", () => {
    const state = {
      view: "overview" as const,
      runId: "fixture_standard",
      compareEnabled: true,
      compareRunId: "fixture_single_trade",
      datePreset: "6M" as const,
      palette: "default" as const,
      tradeId: "POS-0001",
      zoomFrom: "2024-08-01",
      zoomTo: "2024-11-30",
    };
    const encoded = encodeDashboardUrlState(state);
    expect(encoded).toContain("view=overview");
    expect(encoded).toContain("run=fixture_standard");
    expect(encoded).toContain("compare=1");
    expect(encoded).toContain("cmp=fixture_single_trade");
    expect(encoded).toContain("range=6M");
    expect(encoded).toContain("palette=default");
    expect(encoded).toContain("trade=POS-0001");
    expect(encoded).toContain("zfrom=2024-08-01");
    expect(encoded).toContain("zto=2024-11-30");
    expect(decodeDashboardUrlState(encoded)).toEqual(state);
  });

  it("falls back safely on missing or invalid query values", () => {
    expect(decodeDashboardUrlState("")).toEqual(DEFAULT_DASHBOARD_STATE);
    expect(
      decodeDashboardUrlState("?view=hacked&range=99Y&palette=neon&compare=0&run=%20%20"),
    ).toEqual(DEFAULT_DASHBOARD_STATE);
  });

  it("omits comparison run when compare is disabled", () => {
    const encoded = encodeDashboardUrlState({
      ...DEFAULT_DASHBOARD_STATE,
      runId: "monthly_baseline",
      compareEnabled: false,
      compareRunId: "w1_weekly",
    });
    expect(encoded).not.toContain("compare=1");
    expect(encoded).not.toContain("cmp=");
  });
});
