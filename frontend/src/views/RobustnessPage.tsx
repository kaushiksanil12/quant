import { useMemo, useState } from "react";
import {
  useCostSensitivityQuery,
  useParameterGridQuery,
  useRunReportQuery,
  useRunSummaryQuery,
  useStressQuery,
} from "../api/hooks";
import type { RunListItem } from "../api/types";
import { EChartFrame } from "../components/EChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { MetricCard } from "../components/MetricCard";
import { formatCount, formatInr, formatSampleSize, formatSharpe } from "../utils/format";
import {
  buildHeatmapMatrix,
  computePlateauDiagnostic,
  findBreakevenSpread,
  parseMarkdownTables,
  toNum,
} from "../utils/passEAnalytics";

export interface RobustnessPageProps {
  activeRun: RunListItem;
}

export function RobustnessPage({ activeRun }: RobustnessPageProps) {
  const [metricKey, setMetricKey] = useState<"netSharpe" | "netPnlInr" | "numTrades">("netSharpe");

  const summaryQ = useRunSummaryQuery(activeRun.id);
  const gridQ = useParameterGridQuery(activeRun.id);
  const costQ = useCostSensitivityQuery(activeRun.id);
  const stressQ = useStressQuery(activeRun.id);
  const hasAuditReport = Boolean(
    summaryQ.data?.available_reports?.includes("full_audit_report.md"),
  );
  const auditReportQ = useRunReportQuery(activeRun.id, "full_audit_report.md", hasAuditReport);

  const summary = summaryQ.data;
  const gridRows = useMemo(() => gridQ.data?.rows ?? [], [gridQ.data?.rows]);
  const costRows = useMemo(() => costQ.data?.rows ?? [], [costQ.data?.rows]);
  const stressRows = useMemo(() => stressQ.data?.rows ?? [], [stressQ.data?.rows]);

  const stopMultiples = useMemo(() => {
    const s = new Set<number>();
    for (const r of gridRows) {
      const m = toNum(r.stop_loss_multiple);
      if (m !== null) {
        s.add(m);
      }
    }
    return Array.from(s).sort((a, b) => a - b);
  }, [gridRows]);

  const plateau = useMemo(() => computePlateauDiagnostic(gridRows, 0.25), [gridRows]);
  const breakeven = useMemo(() => findBreakevenSpread(costRows), [costRows]);

  const auditTables = useMemo(
    () =>
      auditReportQ.data?.content_markdown
        ? parseMarkdownTables(auditReportQ.data.content_markdown)
        : [],
    [auditReportQ.data?.content_markdown],
  );

  const costLineOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: { top: 2, textStyle: { color: "#c2c7cf", fontSize: 10 } },
      grid: { left: 68, right: 56, top: 34, bottom: 28 },
      xAxis: {
        type: "category",
        data: costRows.map((r) => `${toNum(r.cost_multiplier) ?? 0}x`),
        axisLabel: { color: "#c2c7cf", fontSize: 10 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      yAxis: [
        {
          type: "value",
          name: "Net PnL (₹)",
          nameTextStyle: { color: "#8f96a0", fontSize: 10 },
          axisLabel: { color: "#8f96a0", fontSize: 10 },
          splitLine: { lineStyle: { color: "#242830" } },
        },
        {
          type: "value",
          name: "Sharpe",
          nameTextStyle: { color: "#8f96a0", fontSize: 10 },
          axisLabel: { color: "#8f96a0", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Net PnL",
          type: "line",
          yAxisIndex: 0,
          itemStyle: { color: "#6ca6e8" },
          lineStyle: { width: 2 },
          data: costRows.map((r) => Number((toNum(r.net_total_pnl_inr) ?? 0).toFixed(0))),
        },
        {
          name: "Net Sharpe",
          type: "line",
          yAxisIndex: 1,
          itemStyle: { color: "#2cb5b0" },
          lineStyle: { width: 2, type: "dashed" },
          data: costRows.map((r) => Number((toNum(r.net_sharpe) ?? 0).toFixed(3))),
        },
      ],
    }),
    [costRows],
  );

  const stressBarOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 160, right: 24, top: 16, bottom: 28 },
      xAxis: {
        type: "value",
        name: "Loss % of Capital",
        nameTextStyle: { color: "#8f96a0", fontSize: 10 },
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242830" } },
      },
      yAxis: {
        type: "category",
        data: stressRows.map((r) => String(r.scenario_name ?? "")),
        axisLabel: { color: "#c2c7cf", fontSize: 10 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      series: [
        {
          name: "Loss % Capital",
          type: "bar",
          data: stressRows.map((r) => ({
            value: Math.abs(toNum(r.loss_pct_of_capital) ?? 0),
            itemStyle: {
              color: r.post_shock_margin_approved === false ? "#e0636a" : "#e3913b",
            },
          })),
        },
      ],
    }),
    [stressRows],
  );

  const nTrades = summary?.sample_size?.num_trades ?? 0;
  const nDays = summary?.sample_size?.num_trading_days ?? 0;
  const dsrRows = summary?.dsr_table ?? [];
  const bootstrapCis = summary?.bootstrap_cis ?? [];

  if (gridQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load robustness data"
        error={gridQ.error}
        onRetry={() => void gridQ.refetch()}
      />
    );
  }

  return (
    <div data-testid="robustness-page">
      <div className="page-header">
        <h1 className="page-title">Robustness &amp; Sensitivity</h1>
        <div className="page-meta">
          <span className="pill pill-warn">IN-SAMPLE parameter grid</span>
          <span className="tabular">{formatSampleSize(nTrades, nDays)}</span>
        </div>
      </div>

      <div className="notice-bar" role="note">
        <strong>In-Sample &amp; Spent-Holdout Notice:</strong> Selected grid parameters are{" "}
        <strong>IN-SAMPLE only</strong>. Grid cells share overlapping trades, which understates
        cross-trial Sharpe variance in DSR. Historical archive results should not be treated as
        untouched out-of-sample evidence.
      </div>

      {plateau.hasChosenCell && (
        <div
          className={plateau.isNarrowPeak ? "notice-bar" : "panel"}
          role={plateau.isNarrowPeak ? "alert" : "status"}
          data-testid={plateau.isNarrowPeak ? "plateau-warning" : "plateau-ok"}
          style={!plateau.isNarrowPeak ? { padding: "8px 12px", marginBottom: 12 } : undefined}
        >
          <strong>Plateau Diagnostic:</strong>{" "}
          {plateau.isNarrowPeak ? "NARROW ISOLATED PEAK WARNING — " : "Broad neighborhood — "}
          Chosen cell (IVR={plateau.chosenIvRank}, IV-RV={plateau.chosenIvRv}, Stop=
          {plateau.chosenStop}x, n={plateau.chosenTrades} trades) Sharpe{" "}
          <span className="tabular">{formatSharpe(plateau.chosenSharpe)}</span> vs neighbor mean{" "}
          <span className="tabular">{formatSharpe(plateau.neighborMeanSharpe)}</span> (gap{" "}
          <span className="tabular">
            {plateau.sharpeGap !== null
              ? `${plateau.sharpeGap >= 0 ? "+" : ""}${plateau.sharpeGap.toFixed(3)}`
              : "—"}
          </span>{" "}
          across {plateau.neighborCount} neighbors).
        </div>
      )}

      <div className="metric-grid">
        <MetricCard
          label="Cost Breakeven Multiplier"
          value={
            breakeven.hasCrossover && breakeven.crossoverMultiplier !== null
              ? `${breakeven.crossoverMultiplier.toFixed(2)}x`
              : costRows.length > 0
                ? "None in range"
                : "—"
          }
          tone={breakeven.hasCrossover ? "loss" : "gain"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={
            breakeven.firstNegativeMultiplier !== null
              ? `First negative: ${breakeven.firstNegativeMultiplier}x`
              : null
          }
        />
        <MetricCard
          label="Grid Cells Loaded"
          value={formatCount(gridRows.length)}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Unreliable (<30t): ${gridRows.filter((r) => (toNum(r.num_trades) ?? 0) < 30).length}`}
        />
        <MetricCard
          label="Stress Scenarios"
          value={formatCount(stressRows.length)}
          numTrades={nTrades}
          numTradingDays={nDays}
        />
        <MetricCard
          label="DSR Assumptions"
          value={formatCount(dsrRows.length)}
          numTrades={nTrades}
          numTradingDays={nDays}
        />
      </div>

      <div className="chart-stack">
        <section className="panel" aria-label="Parameter sensitivity heatmaps">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Parameter Grid Heatmaps (IN-SAMPLE)</h2>
              <div className="text-muted" style={{ fontSize: 11 }}>
                ★ marks in-sample chosen cell · cells with &lt; 30 trades are flagged unreliable
              </div>
            </div>
            <div className="preset-strip" role="group" aria-label="Heatmap metric">
              {(
                [
                  ["netSharpe", "Sharpe"],
                  ["netPnlInr", "Net PnL"],
                  ["numTrades", "Trades"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  className={`preset-btn ${metricKey === k ? "active" : ""}`}
                  onClick={() => setMetricKey(k)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {gridRows.length === 0 ? (
            <div className="empty-state" style={{ margin: 12 }}>
              {gridQ.data?.empty_state_message ??
                "No parameter grid Parquet found for this run."}
            </div>
          ) : (
            <div className="heatmap-grid">
              {stopMultiples.map((stopM) => {
                const mat = buildHeatmapMatrix(gridRows, stopM, 30);
                return (
                  <div key={stopM} className="panel" style={{ padding: 10 }}>
                    <div className="panel-title" style={{ marginBottom: 8 }}>
                      Stop {stopM}× credit
                    </div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>IV−RV \ IVR</th>
                          {mat.ivRankAxis.map((ivr) => (
                            <th key={ivr} className="num">
                              {ivr}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {mat.ivRvAxis.map((ivrv, yIdx) => (
                          <tr key={ivrv}>
                            <td className="tabular">{ivrv}</td>
                            {mat.ivRankAxis.map((ivr, xIdx) => {
                              const cell = mat.cells.find(
                                (c) => c.xIdx === xIdx && c.yIdx === yIdx,
                              );
                              if (!cell) {
                                return (
                                  <td key={ivr} className="num text-muted">
                                    —
                                  </td>
                                );
                              }
                              const display =
                                metricKey === "netSharpe"
                                  ? formatSharpe(cell.netSharpe)
                                  : metricKey === "netPnlInr"
                                    ? formatInr(cell.netPnlInr)
                                    : formatCount(cell.numTrades);
                              return (
                                <td
                                  key={ivr}
                                  className={`num ${cell.isBestCell ? "cell-chosen" : ""} ${
                                    cell.isUnreliable ? "cell-unreliable" : ""
                                  }`}
                                  title={`IVR=${cell.ivRank} IV-RV=${cell.ivRv} | n=${cell.numTrades} | SR=${cell.netSharpe.toFixed(3)}`}
                                >
                                  {cell.isBestCell ? "★ " : ""}
                                  {display}
                                  {cell.isUnreliable ? " !" : ""}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <div className="two-col">
          <EChartFrame
            title="Cost & Slippage Multiplier Sensitivity"
            subtitle={
              breakeven.hasCrossover
                ? `Turns negative near ${breakeven.crossoverMultiplier?.toFixed(2)}x costs.`
                : "Net PnL and Sharpe across 0x–2x cost multipliers."
            }
            height={250}
            option={costLineOption}
            isEmpty={costRows.length === 0}
            emptyMessage="No cost_sensitivity.parquet found for this run."
            csvFilename={`${activeRun.id}_cost_sensitivity.csv`}
            csvRows={costRows}
          />

          <EChartFrame
            title="Stress Scenarios (Loss % of Capital)"
            subtitle="Red bars denote post-shock margin shortfall (post_shock_margin_approved=false)."
            height={250}
            option={stressBarOption}
            isEmpty={stressRows.length === 0}
            emptyMessage="No stress_scenarios.parquet found for this run."
            csvFilename={`${activeRun.id}_stress_scenarios.csv`}
            csvRows={stressRows}
          />
        </div>

        <section className="panel" aria-label="Deflated Sharpe Ratio table">
          <div className="panel-header">
            <h2 className="panel-title">Deflated Sharpe Ratio (DSR) Sensitivity</h2>
            <span className="text-muted" style={{ fontSize: 11 }}>
              Grid cells share overlapping trades — empirical dispersion may be understated
            </span>
          </div>
          {dsrRows.length === 0 ? (
            <div className="empty-state" style={{ margin: 12 }}>
              DSR table unavailable for this run.
            </div>
          ) : (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="num">Trials</th>
                    <th>Variance Assumption</th>
                    <th className="num">SR Std</th>
                    <th className="num">Obs SR</th>
                    <th className="num">Bench SR</th>
                    <th className="num">DSR</th>
                    <th className="num">z</th>
                  </tr>
                </thead>
                <tbody>
                  {dsrRows.map((d, idx) => (
                    <tr key={`${d.trials}-${d.trial_sr_std_label}-${idx}`}>
                      <td className="num">{d.trials}</td>
                      <td className="tabular">{d.trial_sr_std_label}</td>
                      <td className="num">{d.trial_sr_std.toFixed(3)}</td>
                      <td className="num">{formatSharpe(d.observed_sharpe)}</td>
                      <td className="num">{formatSharpe(d.benchmark_sharpe)}</td>
                      <td className="num">{d.dsr.toFixed(4)}</td>
                      <td className="num">{d.z_score.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {bootstrapCis.some((b) => (b.histogram_bins ?? []).length > 0) && (
          <div className="two-col">
            {bootstrapCis
              .filter((b) => (b.histogram_bins ?? []).length > 0)
              .map((b) => {
                const bins = b.histogram_bins ?? [];
                const opt = {
                  backgroundColor: "transparent",
                  tooltip: { trigger: "axis" },
                  grid: { left: 48, right: 16, top: 20, bottom: 38 },
                  xAxis: {
                    type: "category",
                    data: bins.map((x) => x.label),
                    axisLabel: { color: "#8f96a0", fontSize: 9, rotate: 25 },
                    axisLine: { lineStyle: { color: "#363b45" } },
                  },
                  yAxis: {
                    type: "value",
                    axisLabel: { color: "#8f96a0", fontSize: 10 },
                    splitLine: { lineStyle: { color: "#242830" } },
                  },
                  series: [
                    {
                      name: "Bootstrap count",
                      type: "bar",
                      itemStyle: { color: "#6ca6e8" },
                      data: bins.map((x) => x.count),
                    },
                  ],
                };
                return (
                  <EChartFrame
                    key={b.metric}
                    title={`Bootstrap Distribution: ${b.metric}`}
                    subtitle={`Obs=${b.point_estimate?.toFixed(3) ?? "—"} | 95% CI=[${b.ci_lower?.toFixed(3) ?? "—"}, ${b.ci_upper?.toFixed(3) ?? "—"}] | ${b.n_bootstrap} resamples`}
                    height={220}
                    option={opt}
                    csvFilename={`${activeRun.id}_bootstrap_${b.metric}.csv`}
                    csvRows={bins.map((x) => ({
                      label: x.label,
                      bin_min: x.bin_min,
                      bin_max: x.bin_max,
                      count: x.count,
                    }))}
                  />
                );
              })}
          </div>
        )}

        {auditTables.length > 0 && (
          <section className="panel" aria-label="Lot scaling and spread sweeps from audit report">
            <div className="panel-header">
              <h2 className="panel-title">Audit Report Tables (Spread Sweeps &amp; Lot Scaling)</h2>
              <span className="pill">Parsed from full_audit_report.md</span>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 12, padding: 12 }}>
              {auditTables
                .filter(
                  (t) =>
                    /spread|lot scaling|margin|cost/i.test(t.heading),
                )
                .slice(0, 3)
                .map((tbl, i) => (
                  <div key={`${tbl.heading}-${i}`} className="data-table-wrap">
                    <div className="panel-title" style={{ marginBottom: 6 }}>
                      {tbl.heading}
                    </div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          {tbl.headers.map((h) => (
                            <th key={h}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {tbl.rows.map((row, ri) => (
                          <tr key={ri}>
                            {row.map((cell, ci) => (
                              <td key={ci} className="tabular">
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
