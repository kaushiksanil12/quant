import { create } from "zustand";
import type { DatePreset } from "../utils/dateRange";
import {
  DEFAULT_DASHBOARD_STATE,
  decodeDashboardUrlState,
  encodeDashboardUrlState,
  type DashboardUrlState,
  type DashboardViewId,
  type PaletteMode,
} from "./urlState";

interface DashboardStore extends DashboardUrlState {
  setView: (view: DashboardViewId) => void;
  setRunId: (runId: string | null) => void;
  setCompareEnabled: (enabled: boolean) => void;
  setCompareRunId: (runId: string | null) => void;
  setDatePreset: (preset: DatePreset) => void;
  setPalette: (palette: PaletteMode) => void;
  setTradeId: (tradeId: string | null) => void;
  setZoomRange: (zoomFrom: string | null, zoomTo: string | null) => void;
  openTradePlaceholder: (tradeId: string) => void;
  syncFromWindowUrl: () => void;
}

function readInitialState(): DashboardUrlState {
  if (typeof window === "undefined") {
    return { ...DEFAULT_DASHBOARD_STATE };
  }
  return decodeDashboardUrlState(window.location.search);
}

function pushStateToUrl(state: DashboardUrlState): void {
  if (typeof window === "undefined") {
    return;
  }
  const encoded = encodeDashboardUrlState(state);
  if (window.location.search !== encoded) {
    const nextUrl = `${window.location.pathname}${encoded}${window.location.hash}`;
    window.history.replaceState(null, "", nextUrl);
  }
  document.documentElement.dataset.palette = state.palette;
}

export const useDashboardStore = create<DashboardStore>((set, get) => {
  const apply = (patch: Partial<DashboardUrlState>): void => {
    set(patch);
    const curr = get();
    pushStateToUrl({
      view: curr.view,
      runId: curr.runId,
      compareEnabled: curr.compareEnabled,
      compareRunId: curr.compareRunId,
      datePreset: curr.datePreset,
      palette: curr.palette,
      tradeId: curr.tradeId,
      zoomFrom: curr.zoomFrom,
      zoomTo: curr.zoomTo,
    });
  };

  const initial = readInitialState();
  if (typeof document !== "undefined") {
    document.documentElement.dataset.palette = initial.palette;
  }

  return {
    ...initial,
    setView: (view) => apply({ view }),
    setRunId: (runId) => apply({ runId, tradeId: null, zoomFrom: null, zoomTo: null }),
    setCompareEnabled: (compareEnabled) => apply({ compareEnabled }),
    setCompareRunId: (compareRunId) => apply({ compareRunId }),
    setDatePreset: (datePreset) => apply({ datePreset, zoomFrom: null, zoomTo: null }),
    setPalette: (palette) => apply({ palette }),
    setTradeId: (tradeId) => apply({ tradeId }),
    setZoomRange: (zoomFrom, zoomTo) => apply({ zoomFrom, zoomTo }),
    openTradePlaceholder: (tradeId) => apply({ view: "trades", tradeId }),
    syncFromWindowUrl: () => {
      const parsed = readInitialState();
      if (typeof document !== "undefined") {
        document.documentElement.dataset.palette = parsed.palette;
      }
      set(parsed);
    },
  };
});
