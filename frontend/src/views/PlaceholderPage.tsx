import { useDashboardStore } from "../store/useDashboardStore";
import type { DashboardViewId } from "../store/urlState";

const VIEW_DESCRIPTIONS: Record<Exclude<DashboardViewId, "overview">, { title: string; pass: string; detail: string }> = {
  live: {
    title: "Live market",
    pass: "Stage 1",
    detail: "Live NIFTY 5m chart, India VIX, and selected option contracts (awaiting wireframe approval).",
  },
  strategy: {
    title: "Strategy chart",
    pass: "Pass C",
    detail: "Nifty spot series with t+1 ENTRY/EXIT markers, hedge ticks, and ATM IV/IVR overlays.",
  },
  volatility: {
    title: "Volatility pane",
    pass: "Pass C",
    detail: "ATM IV vs trailing RV vs HAR-RV forecast (plotted strictly at date MADE) and fold shading.",
  },
  equity: {
    title: "Equity & risk",
    pass: "Pass D",
    detail: "Daily PnL histogram (skew/kurtosis), rolling Sharpe, margin utilization, and shortfalls.",
  },
  trades: {
    title: "Trade inspector",
    pass: "Pass D",
    detail: "Per-trade PnL/delta timeline, Greek attribution waterfall, and itemized cost breakdown.",
  },
  attribution: {
    title: "Attribution",
    pass: "Pass D",
    detail: "Cumulative PnL split by theta, vega, delta/gamma, hedge, residual, and costs by year.",
  },
  structure: {
    title: "Market structure",
    pass: "Pass E",
    detail: "Skew, term slope, basis, PCR, OI buildup regime, and India VIX agreement diagnostics.",
  },
  robustness: {
    title: "Robustness",
    pass: "Pass E",
    detail: "IN-SAMPLE parameter grid heatmaps, spread/cost sensitivity, stress bars, and bootstrap CIs.",
  },
  quality: {
    title: "Data quality",
    pass: "Pass E",
    detail: "Daily quality gate calendar heatmap, IV solver failure rate, and skipped-day reasons.",
  },
  paper: {
    title: "Paper trading",
    pass: "Pass E",
    detail: "Forward paper run summary with PAPER badge and signal-vs-fill slippage table.",
  },
};

export interface PlaceholderPageProps {
  viewId: Exclude<DashboardViewId, "overview">;
}

export function PlaceholderPage({ viewId }: PlaceholderPageProps) {
  const tradeId = useDashboardStore((s) => s.tradeId);
  const setView = useDashboardStore((s) => s.setView);
  const info = VIEW_DESCRIPTIONS[viewId];

  return (
    <div data-testid={`placeholder-${viewId}`}>
      <div className="page-header">
        <h1 className="page-title">{info.title}</h1>
        <span className="pill">{info.pass} placeholder</span>
      </div>
      <div className="empty-state">
        <h3>Scheduled for {info.pass}</h3>
        <p style={{ margin: "0 0 8px" }}>{info.detail}</p>
        {viewId === "trades" && tradeId && (
          <p className="tabular" style={{ margin: "0 0 8px" }}>
            Selected trade ID queued for Pass D inspector: <strong>{tradeId}</strong>
          </p>
        )}
        <button type="button" className="btn" onClick={() => setView("overview")}>
          Return to Overview
        </button>
      </div>
    </div>
  );
}
