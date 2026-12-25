import { Suspense, lazy, useEffect, useMemo } from "react";
import { useRunSummaryQuery, useRunsQuery } from "./api/hooks";
import { AppShell } from "./components/AppShell";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ErrorPanel } from "./components/ErrorPanel";
import { LiveStreamProvider } from "./components/LiveStreamContext";
import { PageSkeleton } from "./components/Skeleton";
import { useDashboardStore } from "./store/useDashboardStore";
import { OverviewPage } from "./views/OverviewPage";
import { PlaceholderPage } from "./views/PlaceholderPage";

const LiveMarketPage = lazy(() =>
  import("./views/LiveMarketPage").then((m) => ({ default: m.LiveMarketPage })),
);

const StrategyPage = lazy(() =>
  import("./views/StrategyPage").then((m) => ({ default: m.StrategyPage })),
);
const VolatilityPage = lazy(() =>
  import("./views/VolatilityPage").then((m) => ({ default: m.VolatilityPage })),
);
const EquityRiskPage = lazy(() =>
  import("./views/EquityRiskPage").then((m) => ({ default: m.EquityRiskPage })),
);
const TradeInspectorPage = lazy(() =>
  import("./views/TradeInspectorPage").then((m) => ({ default: m.TradeInspectorPage })),
);
const AttributionPage = lazy(() =>
  import("./views/AttributionPage").then((m) => ({ default: m.AttributionPage })),
);
const MarketStructurePage = lazy(() =>
  import("./views/MarketStructurePage").then((m) => ({ default: m.MarketStructurePage })),
);
const RobustnessPage = lazy(() =>
  import("./views/RobustnessPage").then((m) => ({ default: m.RobustnessPage })),
);
const DataQualityPage = lazy(() =>
  import("./views/DataQualityPage").then((m) => ({ default: m.DataQualityPage })),
);
const PaperTradingPage = lazy(() =>
  import("./views/PaperTradingPage").then((m) => ({ default: m.PaperTradingPage })),
);

export function App() {
  const view = useDashboardStore((s) => s.view);
  const runId = useDashboardStore((s) => s.runId);
  const setRunId = useDashboardStore((s) => s.setRunId);

  const runsQ = useRunsQuery();
  const runs = useMemo(() => runsQ.data?.runs ?? [], [runsQ.data?.runs]);

  const activeRun = useMemo(() => {
    if (runs.length === 0) {
      return null;
    }
    if (runId) {
      const found = runs.find((r) => r.id === runId);
      if (found) {
        return found;
      }
    }
    return runs[0] ?? null;
  }, [runs, runId]);

  useEffect(() => {
    if (activeRun && runId !== activeRun.id) {
      setRunId(activeRun.id);
    }
  }, [activeRun, runId, setRunId]);

  const summaryQ = useRunSummaryQuery(activeRun?.id ?? null);
  const banners = summaryQ.data?.banners ?? activeRun?.banners ?? [];
  const isSynthetic = summaryQ.data?.is_synthetic ?? activeRun?.is_synthetic ?? false;
  const isPlaceholderCosts =
    summaryQ.data?.is_placeholder_costs ?? activeRun?.is_placeholder_costs ?? false;

  return (
    <LiveStreamProvider>
      <AppShell
        runs={runs}
        activeRun={activeRun}
        banners={banners}
        isSynthetic={isSynthetic}
        isPlaceholderCosts={isPlaceholderCosts}
      >
        {view === "live" ? (
          <ErrorBoundary key="live" scope="page" title="live">
            <Suspense fallback={<PageSkeleton label="Loading live market view…" />}>
              <LiveMarketPage />
            </Suspense>
          </ErrorBoundary>
        ) : (
          <>
            {runsQ.isLoading && <PageSkeleton label="Connecting to read-only dashboard API…" />}

            {runsQ.isError && (
              <ErrorPanel
                title="Could not load configured runs"
                error={runsQ.error}
                onRetry={() => void runsQ.refetch()}
              />
            )}

            {!runsQ.isLoading && !runsQ.isError && !activeRun && (
              <div className="empty-state">
                <h3>No runs configured</h3>
                <p style={{ margin: 0 }}>
                  Add a run entry in <code>configs/dashboard/runs.yaml</code> and restart the API.
                </p>
              </div>
            )}

            {activeRun && (
              <ErrorBoundary key={`${view}:${activeRun.id}`} scope="page" title={view}>
                <Suspense fallback={<PageSkeleton label={`Loading ${view} view…`} />}>
                  {view === "overview" ? (
                    <OverviewPage activeRun={activeRun} runs={runs} />
                  ) : view === "strategy" ? (
                    <StrategyPage activeRun={activeRun} />
                  ) : view === "volatility" ? (
                    <VolatilityPage activeRun={activeRun} />
                  ) : view === "equity" ? (
                    <EquityRiskPage activeRun={activeRun} runs={runs} />
                  ) : view === "trades" ? (
                    <TradeInspectorPage activeRun={activeRun} />
                  ) : view === "attribution" ? (
                    <AttributionPage activeRun={activeRun} />
                  ) : view === "structure" ? (
                    <MarketStructurePage activeRun={activeRun} />
                  ) : view === "robustness" ? (
                    <RobustnessPage activeRun={activeRun} />
                  ) : view === "quality" ? (
                    <DataQualityPage activeRun={activeRun} />
                  ) : view === "paper" ? (
                    <PaperTradingPage activeRun={activeRun} runs={runs} />
                  ) : (
                    <PlaceholderPage viewId={view} />
                  )}
                </Suspense>
              </ErrorBoundary>
            )}
          </>
        )}
      </AppShell>
    </LiveStreamProvider>
  );
}

export default App;
