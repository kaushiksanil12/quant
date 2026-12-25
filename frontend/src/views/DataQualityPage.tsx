import { useMemo, useState } from "react";
import {
  useQualityAnomaliesQuery,
  useQualityQuery,
  useRunEquityQuery,
  useRunSummaryQuery,
} from "../api/hooks";
import type { RunListItem } from "../api/types";
import { ChartFrame } from "../components/ChartFrame";
import { EChartFrame } from "../components/EChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { LiveHealthPanel } from "../components/LiveHealthPanel";
import { MetricCard } from "../components/MetricCard";
import { useDashboardStore } from "../store/useDashboardStore";
import { CHART_TOKENS, getSemanticSeriesColors } from "../utils/chartTheme";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import { formatCount, formatPct } from "../utils/format";
import { bucketQualityCalendar, computeSkippedDayBuckets, toNum } from "../utils/passEAnalytics";

export interface DataQualityPageProps {
  activeRun: RunListItem;
}

export function DataQualityPage({ activeRun }: DataQualityPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);
  const [checkFilter, setCheckFilter] = useState<string>("");

  const summaryQ = useRunSummaryQuery(activeRun.id);
  const summary = summaryQ.data;
  const dateFilter = useMemo(
    () =>
      resolveDateFilterForPreset(datePreset, {
        periodStart: summary?.period_start ?? activeRun.period_start,
        periodEnd: summary?.period_end ?? activeRun.period_end,
        holdoutStart: summary?.holdout_start ?? activeRun.holdout_start,
        holdoutEnd: summary?.holdout_end ?? activeRun.holdout_end,
      }),
    [datePreset, summary, activeRun],
  );

  const qualityQ = useQualityQuery(activeRun.id, dateFilter);
  const equityQ = useRunEquityQuery(activeRun.id, dateFilter, true, 5000);
  const anomaliesQ = useQualityAnomaliesQuery(activeRun.id, dateFilter, checkFilter || null);

  const qRows = useMemo(() => qualityQ.data?.rows ?? [], [qualityQ.data?.rows]);
  const calendar = useMemo(() => bucketQualityCalendar(qRows), [qRows]);
  const degradedCount = useMemo(
    () => calendar.filter((c) => c.status === "DEGRADED").length,
    [calendar],
  );
  const skipStats = useMemo(
    () => computeSkippedDayBuckets(equityQ.data?.points ?? []),
    [equityQ.data?.points],
  );

  const totals = useMemo(() => {
    let dupes = 0;
    let stale = 0;
    let parity = 0;
    let oiJumps = 0;
    for (const r of qRows) {
      dupes += toNum(r.duplicate_contract_rows) ?? 0;
      stale += toNum(r.stale_settle_rows) ?? 0;
      parity += toNum(r.parity_violation_rows) ?? 0;
      oiJumps += toNum(r.oi_jump_outlier_rows) ?? 0;
    }
    return { dupes, stale, parity, oiJumps };
  }, [qRows]);

  const stressCoverage = useMemo(() => {
    const dates = calendar.map((c) => c.date);
    const hasMar2020 = dates.some((d) => d >= "2020-03-01" && d <= "2020-03-31");
    const has2022 = dates.some((d) => d >= "2022-01-01" && d <= "2022-12-31");
    return {
      first: dates[0] ?? null,
      last: dates[dates.length - 1] ?? null,
      hasMar2020,
      has2022,
    };
  }, [calendar]);

  const semanticColors = getSemanticSeriesColors(palette);

  const calendarOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        formatter: (p: unknown) => {
          const item = p as { name?: string; value?: number };
          const st = item.value === 1 ? "OK" : "DEGRADED";
          return `${item.name ?? ""}: ${st}`;
        },
      },
      grid: { left: 40, right: 16, top: 18, bottom: 26 },
      xAxis: {
        type: "category",
        data: calendar.map((c) => c.date),
        axisLabel: { color: CHART_TOKENS.axisLabel, fontSize: 9 },
        axisLine: { lineStyle: { color: CHART_TOKENS.axisLine } },
      },
      yAxis: { type: "value", max: 1, show: false },
      series: [
        {
          name: "Status",
          type: "bar",
          barCategoryGap: "0%",
          data: calendar.map((c) => ({
            value: 1,
            name: c.date,
            itemStyle: { color: c.status === "OK" ? semanticColors.gain : semanticColors.loss },
          })),
        },
      ],
    }),
    [calendar, semanticColors.gain, semanticColors.loss],
  );

  const skippedOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 2, textStyle: { color: CHART_TOKENS.axisLabelBright, fontSize: 10 } },
      grid: { left: 48, right: 16, top: 34, bottom: 32 },
      xAxis: {
        type: "category",
        data: skipStats.buckets.map((b) => b.period),
        axisLabel: { color: CHART_TOKENS.axisLabel, fontSize: 9, rotate: 25 },
        axisLine: { lineStyle: { color: CHART_TOKENS.axisLine } },
      },
      yAxis: {
        type: "value",
        name: "Days",
        nameTextStyle: { color: CHART_TOKENS.axisLabel, fontSize: 10 },
        axisLabel: { color: CHART_TOKENS.axisLabel, fontSize: 10 },
        splitLine: { lineStyle: { color: CHART_TOKENS.splitLine } },
      },
      series: skipStats.reasons.map((rsn, idx) => ({
        name: rsn,
        type: "bar",
        stack: "skip",
        itemStyle: {
          color: ["#d4a24c", "#6ca6e8", "#a894e6", "#35b887", "#e0636a", "#7e8691"][idx % 6],
        },
        data: skipStats.buckets.map((b) => b.counts[rsn] ?? 0),
      })),
    }),
    [skipStats],
  );

  const qSum = qualityQ.data?.summary ?? null;
  const cacheInfo = qualityQ.data?.cache_freshness ?? null;
  const nTrades = summary?.sample_size?.num_trades ?? 0;
  const nDays = qSum?.total_days ?? qRows.length;
  const anomalyRows = anomaliesQ.data?.rows ?? [];
  const checkCounts = anomaliesQ.data?.check_counts ?? {};

  if (qualityQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load data quality report"
        error={qualityQ.error}
        onRetry={() => void qualityQ.refetch()}
      />
    );
  }

  return (
    <div data-testid="data-quality-page">
      <div className="page-header">
        <h1 className="page-title">Data Quality</h1>
        <div className="page-meta">
          <span className="tabular">
            {stressCoverage.first ?? "—"} → {stressCoverage.last ?? "—"} ({nDays} days)
          </span>
          {degradedCount > 0 && (
            <span className="pill pill-warn" data-testid="degraded-days-badge">
              {degradedCount} DEGRADED day(s)
            </span>
          )}
        </div>
      </div>

      <LiveHealthPanel />

      <div className="metric-grid">
        <MetricCard
          label="Quality Gate Passed"
          value={qSum ? `${formatCount(qSum.passed_days)} / ${formatCount(qSum.total_days)}` : "—"}
          tone={degradedCount > 0 ? "loss" : "gain"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Degraded: ${degradedCount}`}
        />
        <MetricCard
          label="Mean IV Solver Failure"
          value={
            qSum?.mean_iv_solver_failure_rate != null
              ? formatPct(qSum.mean_iv_solver_failure_rate * 100, { decimals: 2 })
              : "—"
          }
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={
            qSum?.max_iv_solver_failure_rate != null
              ? `Max: ${formatPct(qSum.max_iv_solver_failure_rate * 100, { decimals: 1 })}`
              : null
          }
        />
        <MetricCard
          label="Parity-Flagged Days"
          value={formatCount(qSum?.parity_flagged_days ?? 0)}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Violations: ${formatCount(totals.parity)}`}
        />
        <MetricCard
          label="Dupes / Stale Settles"
          value={`${formatCount(totals.dupes)} / ${formatCount(totals.stale)}`}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`OI jumps: ${formatCount(totals.oiJumps)}`}
        />
        <MetricCard
          label="Stress Coverage"
          value={`${stressCoverage.hasMar2020 ? "Mar20 ✓" : "Mar20 —"} · ${stressCoverage.has2022 ? "2022 ✓" : "2022 —"}`}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={
            cacheInfo && cacheInfo.manifest_present === true
              ? `Cache: ${String(cacheInfo.cached_file_count ?? "?")} files`
              : "Cache manifest: N/A"
          }
        />
      </div>

      {qualityQ.isLoading ? (
        <div className="empty-state">Loading daily quality report…</div>
      ) : !qualityQ.data?.available || qRows.length === 0 ? (
        <div className="empty-state">
          <h3>No data-quality report available</h3>
          <p style={{ margin: 0 }}>
            {qualityQ.data?.empty_state_message ??
              "This run does not have daily_quality_report.parquet configured."}
          </p>
        </div>
      ) : (
        <div className="chart-stack">
          <EChartFrame
            title="Daily Quality Status Strip (OK / DEGRADED)"
            subtitle="Green = quality_gate_passed=true · Coral = DEGRADED (colorblind-safe swaps to teal/amber)."
            height={120}
            option={calendarOption}
            isEmpty={calendar.length === 0}
            csvFilename={`${activeRun.id}_quality_status.csv`}
            csvRows={calendar.map((c) => ({
              trade_date: c.date,
              status: c.status,
              iv_failure_rate: c.ivFailureRate,
              parity_flagged: c.parityFlagged,
              duplicates: c.duplicates,
              stale_settle: c.staleSettle,
              oi_jump_outliers: c.oiJumpOutliers,
            }))}
          />

          <ChartFrame
            title="Daily IV Solver Failure Rate (%)"
            height={200}
            series={[
              {
                id: "iv_fail_rate",
                label: "IV Fail Rate %",
                color: semanticColors.accent,
                lineWidth: 2,
                data: calendar.map((c) => ({ time: c.date, value: c.ivFailureRate * 100 })),
                formatValue: (v) => formatPct(v, { decimals: 2 }),
              },
            ]}
            horizontalLines={[{ value: 25, color: semanticColors.loss, label: "25% gate" }]}
            palette={palette}
            csvFilename={`${activeRun.id}_iv_failure_rate.csv`}
            csvRows={calendar.map((c) => ({
              trade_date: c.date,
              iv_failure_rate_pct: c.ivFailureRate * 100,
            }))}
          />

          <EChartFrame
            title="Skipped-Day Reasons Over Time"
            subtitle="Monthly stacked counts of entry_skip_reason from equity_curve.parquet."
            height={240}
            option={skippedOption}
            isEmpty={skipStats.buckets.length === 0}
            emptyMessage="No skipped-day reasons recorded in equity_curve.parquet."
            csvFilename={`${activeRun.id}_skipped_days.csv`}
            csvRows={skipStats.buckets.map((b) => ({ period: b.period, total: b.total, ...b.counts }))}
          />

          <section className="panel" aria-label="Anomalies table">
            <div className="panel-header">
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <h2 className="panel-title">Quality Anomalies Log</h2>
                <span className="pill tabular">
                  {formatCount(anomaliesQ.data?.total_anomalies ?? 0)} rows
                </span>
              </div>
              <select
                aria-label="Filter anomalies by check name"
                className="select-input"
                value={checkFilter}
                onChange={(e) => setCheckFilter(e.target.value)}
              >
                <option value="">All checks</option>
                {Object.keys(checkCounts)
                  .sort()
                  .map((k) => (
                    <option key={k} value={k}>
                      {k} ({formatCount(checkCounts[k] ?? 0)})
                    </option>
                  ))}
              </select>
            </div>
            {!anomaliesQ.data?.available ? (
              <div className="empty-state" style={{ margin: 12 }}>
                {anomaliesQ.data?.empty_state_message ??
                  "No quality_anomalies.parquet sidecar found for this run."}
              </div>
            ) : anomalyRows.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No anomalies matched the selected filter.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Check</th>
                      <th>Contract</th>
                      <th>Reason</th>
                      <th>Detail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {anomalyRows.map((a, i) => (
                      <tr key={`${String(a.trade_date)}-${String(a.contract_symbol)}-${i}`}>
                        <td className="tabular">{String(a.trade_date ?? "")}</td>
                        <td className="tabular">{String(a.check_name ?? "")}</td>
                        <td className="tabular">{String(a.contract_symbol ?? "")}</td>
                        <td>{String(a.reason ?? "")}</td>
                        <td className="tabular text-muted">{String(a.detail ?? "")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
