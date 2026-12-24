import type { DatePreset } from "../utils/dateRange";

export type DashboardViewId =
  | "overview"
  | "live"
  | "strategy"
  | "volatility"
  | "equity"
  | "trades"
  | "attribution"
  | "structure"
  | "robustness"
  | "quality"
  | "paper";

export type PaletteMode = "default" | "colorblind";

export interface DashboardUrlState {
  view: DashboardViewId;
  runId: string | null;
  compareEnabled: boolean;
  compareRunId: string | null;
  datePreset: DatePreset;
  palette: PaletteMode;
  tradeId: string | null;
  zoomFrom: string | null;
  zoomTo: string | null;
}

const VALID_VIEWS: ReadonlySet<string> = new Set<DashboardViewId>([
  "overview",
  "live",
  "strategy",
  "volatility",
  "equity",
  "trades",
  "attribution",
  "structure",
  "robustness",
  "quality",
  "paper",
]);

const VALID_PRESETS: ReadonlySet<string> = new Set<DatePreset>([
  "1M",
  "6M",
  "1Y",
  "All",
  "Holdout",
]);

const VALID_PALETTES: ReadonlySet<string> = new Set<PaletteMode>(["default", "colorblind"]);

export const DEFAULT_DASHBOARD_STATE: DashboardUrlState = {
  view: "overview",
  runId: null,
  compareEnabled: false,
  compareRunId: null,
  datePreset: "All",
  palette: "colorblind",
  tradeId: null,
  zoomFrom: null,
  zoomTo: null,
};

export function encodeDashboardUrlState(state: DashboardUrlState): string {
  const qs = new URLSearchParams();
  qs.set("view", state.view);
  if (state.runId) {
    qs.set("run", state.runId);
  }
  if (state.compareEnabled) {
    qs.set("compare", "1");
    if (state.compareRunId) {
      qs.set("cmp", state.compareRunId);
    }
  }
  qs.set("range", state.datePreset);
  if (state.palette !== DEFAULT_DASHBOARD_STATE.palette) {
    qs.set("palette", state.palette);
  }
  if (state.tradeId) {
    qs.set("trade", state.tradeId);
  }
  if (state.zoomFrom) {
    qs.set("zfrom", state.zoomFrom);
  }
  if (state.zoomTo) {
    qs.set("zto", state.zoomTo);
  }
  return `?${qs.toString()}`;
}

export function decodeDashboardUrlState(search: string): DashboardUrlState {
  const qs = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search);
  const rawView = qs.get("view") ?? "";
  const rawRange = qs.get("range") ?? "";
  const rawPalette = qs.get("palette") ?? "";
  const rawRun = qs.get("run");
  const rawCmp = qs.get("cmp");
  const rawTrade = qs.get("trade");
  const rawZFrom = qs.get("zfrom");
  const rawZTo = qs.get("zto");
  const isoRe = /^\d{4}-\d{2}-\d{2}$/;

  return {
    view: VALID_VIEWS.has(rawView) ? (rawView as DashboardViewId) : DEFAULT_DASHBOARD_STATE.view,
    runId: rawRun && rawRun.trim() ? rawRun.trim() : null,
    compareEnabled: qs.get("compare") === "1",
    compareRunId: rawCmp && rawCmp.trim() ? rawCmp.trim() : null,
    datePreset: VALID_PRESETS.has(rawRange)
      ? (rawRange as DatePreset)
      : DEFAULT_DASHBOARD_STATE.datePreset,
    palette: VALID_PALETTES.has(rawPalette)
      ? (rawPalette as PaletteMode)
      : DEFAULT_DASHBOARD_STATE.palette,
    tradeId: rawTrade && rawTrade.trim() ? rawTrade.trim() : null,
    zoomFrom: rawZFrom && isoRe.test(rawZFrom) ? rawZFrom : null,
    zoomTo: rawZTo && isoRe.test(rawZTo) ? rawZTo : null,
  };
}
