import { Suspense, lazy, useEffect, useMemo } from "react";
import { useRunSummaryQuery, useRunsQuery } from "./api/hooks";
import { AppShell } from "./components/AppShell";
import { ErrorPanel } from "./components/ErrorPanel";
import { useDashboardStore } from "./store/useDashboardStore";
import { OverviewPage } from "./views/OverviewPage";
import { PlaceholderPage } from "./views/PlaceholderPage";

const StrategyPage = lazy(() =>
  import("./views/StrategyPage").then((m) => ({ default: m.StrategyPage })),
);
const VolatilityPage = lazy(() =>
  import("./views/VolatilityPage").then((m) => ({ default: m.VolatilityPage })),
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
    <AppShell
      runs={runs}
      activeRun={activeRun}
      banners={banners}
      isSynthetic={isSynthetic}
      isPlaceholderCosts={isPlaceholderCosts}
    >
      {runsQ.isLoading && (
        <div className="empty-state">Connecting to read-only dashboard API…</div>
      )}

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
            Add a run entry in <code>dashboard_api/configs/runs.yaml</code> and restart the API.
          </p>
        </div>
      )}

      {activeRun && (
        <Suspense fallback={<div className="empty-state">Loading pane…</div>}>
          {view === "overview" ? (
            <OverviewPage activeRun={activeRun} runs={runs} />
          ) : view === "strategy" ? (
            <StrategyPage activeRun={activeRun} />
          ) : view === "volatility" ? (
            <VolatilityPage activeRun={activeRun} />
          ) : (
            <PlaceholderPage viewId={view} />
          )}
        </Suspense>
      )}
    </AppShell>
  );
}

export default App;
