import { useMemo, useState } from "react";
import { useRunEquityQuery, useRunSummaryQuery, useRunTradesQuery } from "../api/hooks";
import type { EquityPoint, RunListItem } from "../api/types";
import { ChartFrame, type ChartSeriesSpec, type PeriodSegment } from "../components/ChartFrame";
import { EChartFrame } from "../components/EChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { MetricCard } from "../components/MetricCard";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import {
  formatCiInterval,
  formatCount,
  formatInr,
  formatPct,
  formatSampleSize,
  formatSharpe,
} from "../utils/format";
import {
  buildDailyPnlHistogram,
  computeDailyReturnsFromEquity,
  computeDrawdownPctSeries,
  computeRollingMaxDrawdownPct,
  computeRollingSharpe,
  getExtremePnlDays,
  normalizeComparisonEquity,
} from "../utils/passDAnalytics";
import type { StrategyMarker } from "../utils/strategyCharts";

export interface EquityRiskPageProps {
  activeRun: RunListItem;
  runs: RunListItem[];
}

const PALETTE_COLORS = {
  default: {
    net: "#d4a24c",
    gross: "#35b887",
    loss: "#e0636a",
    compare: "#6ca6e8",
    amber: "#a894e6",
    gain: "#35b887",
  },
  colorblind: {
    net: "#d4a24c",
    gross: "#2cb5b0",
    loss: "#e3913b",
    compare: "#6ca6e8",
    amber: "#a894e6",
    gain: "#2cb5b0",
  },
} as const;

function buildPeriodSegments(points: EquityPoint[]): PeriodSegment[] {
  const first = points[0];
  if (!first) {
    return [];
  }
  const segments: PeriodSegment[] = [];
  let start = first.trade_date;
  let end = first.trade_date;
  let tag = first.period_tag;
  for (let i = 1; i < points.length; i += 1) {
    const pt = points[i];
    if (!pt) {
      continue;
    }
    if (pt.period_tag === tag) {
      end = pt.trade_date;
    } else {
      segments.push({ startDate: start, endDate: end, tag });
      start = pt.trade_date;
      end = pt.trade_date;
      tag = pt.period_tag;
    }
  }
  segments.push({ startDate: start, endDate: end, tag });
  return segments;
}

export function EquityRiskPage({ activeRun, runs }: EquityRiskPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const compareEnabled = useDashboardStore((s) => s.compareEnabled);
  const compareRunId = useDashboardStore((s) => s.compareRunId);
  const palette = useDashboardStore((s) => s.palette);
  const openTradePlaceholder = useDashboardStore((s) => s.openTradePlaceholder);

  const [pnlMode, setPnlMode] = useState<"net" | "gross">("net");
  const [rollingWindow, setRollingWindow] = useState<number>(63);
  const [syncDate, setSyncDate] = useState<string | null>(null);

  const colors = PALETTE_COLORS[palette];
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

  const equityQ = useRunEquityQuery(activeRun.id, dateFilter, true, 5000);
  const compareQ = useRunEquityQuery(
    compareEnabled && compareRunId && compareRunId !== activeRun.id ? compareRunId : null,
    dateFilter,
    compareEnabled && Boolean(compareRunId) && compareRunId !== activeRun.id,
    5000,
  );
  const tradesQ = useRunTradesQuery(activeRun.id, dateFilter, 1000);

  const points = useMemo(() => equityQ.data?.points ?? [], [equityQ.data?.points]);
  const comparePoints = useMemo(() => compareQ.data?.points ?? [], [compareQ.data?.points]);
  const trades = useMemo(() => tradesQ.data?.trades ?? [], [tradesQ.data?.trades]);

  const compareRunName = useMemo(
    () => runs.find((r) => r.id === compareRunId)?.name ?? compareRunId ?? "Comparison",
    [runs, compareRunId],
  );

  const periodSegments = useMemo(() => buildPeriodSegments(points), [points]);

  const lotsByPositionId = useMemo(() => {
    const map = new Map<string, number>();
    for (const t of trades) {
      if (t.lots !== null) {
        map.set(t.position_id, t.lots);
      }
    }
    return map;
  }, [trades]);

  const primarySeries = useMemo<ChartSeriesSpec[]>(() => {
    const vals: { time: string; value: number }[] = [];
    for (const pt of points) {
      const v = pnlMode === "net" ? pt.equity_net_inr : pt.equity_gross_inr;
      if (v !== null && Number.isFinite(v)) {
        vals.push({ time: pt.trade_date, value: v });
      }
    }
    const list: ChartSeriesSpec[] = [
      {
        id: "primary_eq",
        label: pnlMode === "net" ? `${activeRun.name} (Net)` : `${activeRun.name} (Gross)`,
        color: pnlMode === "net" ? colors.net : colors.gross,
        lineWidth: 2,
        data: vals,
        formatValue: (v) => formatInr(v),
      },
    ];
    if (compareEnabled && comparePoints.length > 0) {
      const norm = normalizeComparisonEquity(points, comparePoints, pnlMode);
      if (norm.length > 0) {
        list.push({
          id: "compare_eq",
          label: `${compareRunName} (normalized)`,
          color: colors.compare,
          lineWidth: 2,
          lineStyle: "dashed",
          data: norm,
          formatValue: (v) => formatInr(v),
        });
      }
    }
    return list;
  }, [
    points,
    comparePoints,
    pnlMode,
    activeRun.name,
    colors.net,
    colors.gross,
    colors.compare,
    compareEnabled,
    compareRunName,
  ]);

  const drawdownSeries = useMemo<ChartSeriesSpec[]>(() => {
    const eqRaw: number[] = [];
    const dates: string[] = [];
    for (const pt of points) {
      const v = pnlMode === "net" ? pt.equity_net_inr : pt.equity_gross_inr;
      if (v !== null && Number.isFinite(v)) {
        eqRaw.push(v);
        dates.push(pt.trade_date);
      }
    }
    const dd = computeDrawdownPctSeries(eqRaw);
    return [
      {
        id: "dd_underwater",
        label: `Drawdown (${pnlMode})`,
        color: colors.loss,
        lineWidth: 2,
        data: dates.map((time, i) => ({ time, value: dd[i] ?? 0 })),
        formatValue: (v) => formatPct(v, { decimals: 2 }),
      },
    ];
  }, [points, pnlMode, colors.loss]);

  const rollingData = useMemo(() => {
    const daily = computeDailyReturnsFromEquity(points, pnlMode);
    const rSharpe = computeRollingSharpe(
      daily.map((d) => d.ret),
      rollingWindow,
    );
    const rDd = computeRollingMaxDrawdownPct(
      daily.map((d) => d.equity),
      rollingWindow,
    );
    const sharpePts: { time: string; value: number }[] = [];
    const ddPts: { time: string; value: number }[] = [];
    for (let i = 0; i < daily.length; i += 1) {
      const d = daily[i];
      if (!d) {
        continue;
      }
      const s = rSharpe[i];
      if (s !== null && s !== undefined && Number.isFinite(s)) {
        sharpePts.push({ time: d.trade_date, value: s });
      }
      const dd = rDd[i];
      if (dd !== null && dd !== undefined && Number.isFinite(dd)) {
        ddPts.push({ time: d.trade_date, value: dd });
      }
    }
    return { sharpePts, ddPts };
  }, [points, pnlMode, rollingWindow]);

  const exposureData = useMemo(() => {
    const marginPts: { time: string; value: number }[] = [];
    const lotsPts: { time: string; value: number }[] = [];
    const hedgePts: { time: string; value: number }[] = [];
    for (const pt of points) {
      if (pt.margin_utilization_pct !== null) {
        marginPts.push({ time: pt.trade_date, value: pt.margin_utilization_pct });
      }
      const straddleLots = pt.open_position_id
        ? (lotsByPositionId.get(pt.open_position_id) ?? (pt.has_open_position ? 1 : 0))
        : pt.has_open_position
          ? 1
          : 0;
      lotsPts.push({ time: pt.trade_date, value: straddleLots });
      if (pt.hedge_signed_lots !== null) {
        hedgePts.push({ time: pt.trade_date, value: pt.hedge_signed_lots });
      }
    }
    return { marginPts, lotsPts, hedgePts };
  }, [points, lotsByPositionId]);

  const shortfallEvents = useMemo(
    () => equityQ.data?.margin_shortfall_events ?? [],
    [equityQ.data?.margin_shortfall_events],
  );

  const shortfallMarkers = useMemo<StrategyMarker[]>(
    () =>
      shortfallEvents.map((ev, i) => ({
        id: `sf-${i}-${ev.trade_date}`,
        tradeId: ev.open_position_id ?? "MARGIN_SHORTFALL",
        time: ev.trade_date,
        position: "aboveBar" as const,
        shape: "arrowDown" as const,
        color: colors.loss,
        text: "SF",
        size: 1,
        kind: "exit" as const,
        tradeTag: "MARGIN_SHORTFALL",
        signalDate: ev.trade_date,
        fillDate: ev.trade_date,
        fillPrice: ev.margin_utilization_pct,
        slippageInr: null,
        totalChargesInr: null,
        netPnlInr: null,
        exitReason: ev.exit_reason ?? "MARGIN_SHORTFALL",
        strike: null,
        creditInr: null,
        itemizedCharges: null,
      })),
    [shortfallEvents, colors.loss],
  );

  const histBins = useMemo(
    () => buildDailyPnlHistogram(points, pnlMode, 24),
    [points, pnlMode],
  );
  const extremes = useMemo(() => getExtremePnlDays(points, pnlMode, 5), [points, pnlMode]);

  const histogramOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
      },
      grid: { left: 48, right: 16, top: 18, bottom: 52 },
      xAxis: {
        type: "category",
        data: histBins.map((b) => b.label),
        axisLabel: { color: "#8f96a0", fontSize: 10, rotate: 30 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      yAxis: {
        type: "value",
        name: "Days",
        nameTextStyle: { color: "#8f96a0", fontSize: 10 },
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242830" } },
      },
      series: [
        {
          name: "Days",
          type: "bar",
          data: histBins.map((b) => ({
            value: b.count,
            itemStyle: { color: b.isGain ? colors.gain : colors.loss },
          })),
        },
      ],
    }),
    [histBins, colors.gain, colors.loss],
  );

  const bootstrapCis = useMemo(() => summary?.bootstrap_cis ?? [], [summary?.bootstrap_cis]);
  const ciOption = useMemo(() => {
    const labels = bootstrapCis.map((c) =>
      c.metric === "sharpe_ratio" ? "Sharpe Ratio (95% CI)" : "Max Drawdown % (95% CI)",
    );
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "item" },
      grid: { left: 155, right: 24, top: 18, bottom: 32 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242830" } },
      },
      yAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#c2c7cf", fontSize: 11 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      series: [
        {
          name: "CI Lower",
          type: "bar",
          stack: "ci",
          silent: true,
          itemStyle: { color: "transparent" },
          data: bootstrapCis.map((c) => c.ci_lower ?? 0),
        },
        {
          name: "95% CI Range",
          type: "bar",
          stack: "ci",
          barWidth: 14,
          itemStyle: { color: "rgba(91, 156, 245, 0.45)", borderColor: colors.net },
          data: bootstrapCis.map((c) => Math.max(0, (c.ci_upper ?? 0) - (c.ci_lower ?? 0))),
        },
        {
          name: "Point Estimate",
          type: "scatter",
          symbolSize: 10,
          itemStyle: { color: colors.amber },
          data: bootstrapCis.map((c, idx) => [c.point_estimate ?? 0, idx]),
        },
      ],
    };
  }, [bootstrapCis, colors.net, colors.amber]);

  const metricsNet = summary?.metrics_net ?? null;
  const metricsGross = summary?.metrics_gross ?? null;
  const activeMetrics = pnlMode === "net" ? metricsNet : metricsGross;
  const nTrades = summary?.sample_size?.num_trades ?? trades.length;
  const nDays = summary?.sample_size?.num_trading_days ?? points.length;
  const sampleText = formatSampleSize(nTrades, nDays);
  const sharpeCi = bootstrapCis.find((c) => c.metric === "sharpe_ratio") ?? null;
  const ddCi = bootstrapCis.find((c) => c.metric === "max_drawdown_pct") ?? null;
  const pnlStats = equityQ.data?.daily_pnl_stats ?? null;

  const winCount = activeMetrics?.winning_trades ?? trades.filter((t) => (t.net_pnl_inr ?? 0) > 0).length;
  const lossCount = activeMetrics?.losing_trades ?? trades.filter((t) => (t.net_pnl_inr ?? 0) < 0).length;

  if (equityQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load Equity & Risk series"
        error={equityQ.error}
        onRetry={() => void equityQ.refetch()}
      />
    );
  }

  return (
    <div data-testid="equity-risk-page">
      <div className="page-header">
        <h1 className="page-title">Equity &amp; Risk</h1>
        <div className="page-meta">
          <div className="preset-strip" role="group" aria-label="Equity curve PnL mode">
            <button
              type="button"
              className={`preset-btn ${pnlMode === "net" ? "active" : ""}`}
              aria-pressed={pnlMode === "net"}
              onClick={() => setPnlMode("net")}
            >
              Net of costs
            </button>
            <button
              type="button"
              className={`preset-btn ${pnlMode === "gross" ? "active" : ""}`}
              aria-pressed={pnlMode === "gross"}
              onClick={() => setPnlMode("gross")}
            >
              Gross
            </button>
          </div>
          <label className="control-group">
            <span className="control-label">Rolling window</span>
            <select
              aria-label="Rolling Sharpe window"
              className="select-input tabular"
              value={rollingWindow}
              onChange={(e) => setRollingWindow(Number(e.target.value))}
            >
              {[21, 63, 126, 252].map((w) => (
                <option key={w} value={w}>
                  {w}d
                </option>
              ))}
            </select>
          </label>
          <span className="tabular">{sampleText}</span>
        </div>
      </div>

      {!activeRun.equity_curve_matches_trade_log && (
        <div className="notice-bar">
          Equity curve file in this run folder does not match its trade log. Check run metadata.
        </div>
      )}

      {rollingWindow < 126 && (
        <div className="notice-bar" role="note">
          Short rolling window ({rollingWindow}d): rolling Sharpe estimates are noisy over brief
          windows and should not be interpreted in isolation.
        </div>
      )}

      <div className="metric-grid">
        <MetricCard
          label={`Total Return on Capital (${pnlMode})`}
          value={formatPct(activeMetrics?.total_return_pct ?? null, { decimals: 2, signed: true })}
          tone={(activeMetrics?.total_return_pct ?? 0) >= 0 ? "gain" : "loss"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Capital: ${formatInr(activeMetrics?.starting_capital_inr ?? null)}`}
        />
        <MetricCard
          label="Collateralized CAGR"
          value={formatPct(activeMetrics?.collateralized_cagr_pct ?? null, {
            decimals: 2,
            signed: true,
          })}
          tone={(activeMetrics?.collateralized_cagr_pct ?? 0) >= 0 ? "gain" : "loss"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Deriv CAGR: ${formatPct(activeMetrics?.cagr_pct ?? null, { decimals: 2, signed: true })}`}
        />
        <MetricCard
          label={`Sharpe Ratio (${pnlMode})`}
          value={formatSharpe(activeMetrics?.sharpe_ratio ?? null)}
          ciText={
            sharpeCi
              ? formatCiInterval(sharpeCi.ci_lower, sharpeCi.ci_upper, (v) => formatSharpe(v))
              : null
          }
          numTrades={nTrades}
          numTradingDays={nDays}
        />
        <MetricCard
          label={`Max Drawdown (${pnlMode})`}
          value={formatPct(activeMetrics?.max_drawdown_pct ?? null, { decimals: 2 })}
          tone="loss"
          ciText={
            ddCi
              ? formatCiInterval(ddCi.ci_lower, ddCi.ci_upper, (v) =>
                  formatPct(v, { decimals: 2 }),
                )
              : null
          }
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Duration: ${activeMetrics?.max_drawdown_duration_days ?? "—"}d`}
        />
        <MetricCard
          label="Time in Market"
          value={formatPct(activeMetrics?.time_in_market_pct ?? null, { decimals: 1 })}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Shortfalls: ${formatCount(shortfallEvents.length)}`}
        />
        <MetricCard
          label="Avg Win / Avg Loss"
          value={`${formatInr(activeMetrics?.avg_win_inr ?? null)} / ${formatInr(activeMetrics?.avg_loss_inr ?? null)}`}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`${formatCount(winCount)}W · ${formatCount(lossCount)}L`}
        />
      </div>

      {equityQ.isLoading ? (
        <div className="empty-state">Loading equity &amp; risk curve…</div>
      ) : !equityQ.data?.available || points.length === 0 ? (
        <div className="empty-state">
          <h3>No equity curve available</h3>
          <p style={{ margin: 0 }}>
            {activeRun.empty_state_message ??
              "This run does not contain equity_curve.parquet rows for the selected range."}
          </p>
        </div>
      ) : (
        <div className="chart-stack">
          <ChartFrame
            title={`Equity Curve (${pnlMode === "net" ? "Net of Costs" : "Gross"})`}
            subtitle={
              compareEnabled && compareRunId
                ? `Normalized comparison overlay active vs ${compareRunName} (scaled to starting capital).`
                : "Total capital curve with in-sample / holdout / paper shading."
            }
            height={270}
            series={primarySeries}
            periodSegments={periodSegments}
            palette={palette}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            formatAxisValue={(v) => formatInr(v)}
            csvFilename={`${activeRun.id}_equity_${pnlMode}.csv`}
            csvRows={points.map((p) => ({
              trade_date: p.trade_date,
              equity_net_inr: p.equity_net_inr,
              equity_gross_inr: p.equity_gross_inr,
              daily_net_pnl_inr: p.daily_net_pnl_inr,
              daily_gross_pnl_inr: p.daily_gross_pnl_inr,
              period_tag: p.period_tag,
            }))}
          />

          <ChartFrame
            title={`Underwater Drawdown (${pnlMode})`}
            height={190}
            series={drawdownSeries}
            periodSegments={periodSegments}
            palette={palette}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            formatAxisValue={(v) => `${v.toFixed(1)}%`}
            csvFilename={`${activeRun.id}_drawdown_${pnlMode}.csv`}
            csvRows={points.map((p) => ({
              trade_date: p.trade_date,
              drawdown_net_pct: p.drawdown_net_pct,
              drawdown_gross_pct: p.drawdown_gross_pct,
            }))}
          />

          <div className="two-col">
            <ChartFrame
              title={`Rolling ${rollingWindow}d Sharpe (${pnlMode})`}
              subtitle={
                rollingWindow < 126
                  ? "Short window — estimates are highly noisy."
                  : "Annualized rolling sample Sharpe (ddof=1)."
              }
              height={200}
              series={[
                {
                  id: "rolling_sharpe",
                  label: `${rollingWindow}d Sharpe`,
                  color: colors.net,
                  lineWidth: 2,
                  data: rollingData.sharpePts,
                  formatValue: (v) => formatSharpe(v),
                },
              ]}
              horizontalLines={[{ value: 0, color: "#8f96a0", label: "0" }]}
              periodSegments={periodSegments}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              csvFilename={`${activeRun.id}_rolling_sharpe_${rollingWindow}d.csv`}
              csvRows={rollingData.sharpePts.map((p) => ({
                trade_date: p.time,
                rolling_sharpe: Number(p.value.toFixed(4)),
              }))}
            />
            <ChartFrame
              title={`Rolling ${rollingWindow}d Max Drawdown (${pnlMode})`}
              height={200}
              series={[
                {
                  id: "rolling_dd",
                  label: `${rollingWindow}d MaxDD`,
                  color: colors.loss,
                  lineWidth: 2,
                  data: rollingData.ddPts,
                  formatValue: (v) => formatPct(v, { decimals: 2 }),
                },
              ]}
              periodSegments={periodSegments}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              formatAxisValue={(v) => `${v.toFixed(1)}%`}
              csvFilename={`${activeRun.id}_rolling_dd_${rollingWindow}d.csv`}
              csvRows={rollingData.ddPts.map((p) => ({
                trade_date: p.time,
                rolling_max_dd_pct: Number(p.value.toFixed(3)),
              }))}
            />
          </div>

          <ChartFrame
            title="Exposure & Margin Utilization"
            subtitle={`Margin utilization %, straddle lots held, hedge lots, and ${shortfallEvents.length} margin-shortfall marker(s).`}
            height={210}
            series={[
              {
                id: "margin_util",
                label: "Margin Util %",
                color: colors.amber,
                lineWidth: 2,
                data: exposureData.marginPts,
                formatValue: (v) => `${v.toFixed(1)}%`,
              },
              {
                id: "straddle_lots",
                label: "Straddle Lots",
                color: colors.gross,
                lineWidth: 1,
                lineStyle: "dashed",
                data: exposureData.lotsPts,
                formatValue: (v) => `${v.toFixed(0)} lots`,
              },
              {
                id: "hedge_lots",
                label: "Hedge Lots",
                color: colors.net,
                lineWidth: 1,
                lineStyle: "dotted",
                data: exposureData.hedgePts,
                formatValue: (v) => `${v.toFixed(0)} lots`,
              },
            ]}
            markers={shortfallMarkers}
            periodSegments={periodSegments}
            palette={palette}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            csvFilename={`${activeRun.id}_exposure.csv`}
            csvRows={points.map((p) => ({
              trade_date: p.trade_date,
              margin_utilization_pct: p.margin_utilization_pct,
              has_open_position: p.has_open_position,
              open_position_id: p.open_position_id ?? "",
              hedge_signed_lots: p.hedge_signed_lots ?? "",
              margin_approved: p.margin_approved ?? "",
            }))}
          />

          <div className="two-col">
            <EChartFrame
              title={`Daily PnL Distribution (${pnlMode})`}
              subtitle={
                pnlStats
                  ? `n=${pnlStats.count}d | mean=${formatInr(pnlStats.mean_inr)} | std=${formatInr(pnlStats.std_inr)} | skew=${pnlStats.skewness?.toFixed(2) ?? "—"} | excess kurt=${pnlStats.excess_kurtosis?.toFixed(2) ?? "—"}`
                  : "Histogram of daily PnL."
              }
              height={250}
              option={histogramOption}
              isEmpty={histBins.length === 0}
              csvFilename={`${activeRun.id}_daily_pnl_hist.csv`}
              csvRows={histBins.map((b) => ({
                bin_label: b.label,
                min_inr: Math.round(b.min),
                max_inr: Math.round(b.max),
                days: b.count,
              }))}
            />

            <EChartFrame
              title="Bootstrap 95% Confidence Intervals"
              subtitle={
                bootstrapCis.length > 0
                  ? `${bootstrapCis[0]?.n_bootstrap ?? 0} daily block-bootstrap resamples (block=${bootstrapCis[0]?.block_length ?? 0}d).`
                  : "Insufficient history for block bootstrap intervals."
              }
              height={250}
              option={ciOption}
              isEmpty={bootstrapCis.length === 0}
              csvFilename={`${activeRun.id}_bootstrap_cis.csv`}
              csvRows={bootstrapCis.map((c) => ({
                metric: c.metric,
                point_estimate: c.point_estimate,
                ci_lower: c.ci_lower,
                ci_upper: c.ci_upper,
                n_bootstrap: c.n_bootstrap,
                block_length: c.block_length,
              }))}
            />
          </div>

          <div className="two-col">
            <section className="panel" aria-label="Five largest gain days">
              <div className="panel-header">
                <h2 className="panel-title">5 Largest Gain Days ({pnlMode})</h2>
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th className="num">Spot</th>
                      <th className="num">Daily PnL</th>
                      <th>Open Trade</th>
                    </tr>
                  </thead>
                  <tbody>
                    {extremes.best.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="text-muted">
                          No positive PnL days in range.
                        </td>
                      </tr>
                    ) : (
                      extremes.best.map((d) => (
                        <tr key={`g-${d.trade_date}`}>
                          <td className="tabular">{d.trade_date}</td>
                          <td className="num">
                            {d.underlying_spot !== null
                              ? d.underlying_spot.toLocaleString("en-IN")
                              : "—"}
                          </td>
                          <td className="num text-gain">{formatInr(d.pnl_inr, { signed: true })}</td>
                          <td>
                            {d.open_position_id ? (
                              <button
                                type="button"
                                className="btn"
                                onClick={() => openTradePlaceholder(d.open_position_id ?? "")}
                              >
                                {d.open_position_id}
                              </button>
                            ) : (
                              <span className="text-muted">Flat</span>
                            )}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="panel" aria-label="Five largest loss days">
              <div className="panel-header">
                <h2 className="panel-title">5 Largest Loss Days ({pnlMode})</h2>
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th className="num">Spot</th>
                      <th className="num">Daily PnL</th>
                      <th>Open Trade</th>
                    </tr>
                  </thead>
                  <tbody>
                    {extremes.worst.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="text-muted">
                          No negative PnL days in range.
                        </td>
                      </tr>
                    ) : (
                      extremes.worst.map((d) => (
                        <tr key={`l-${d.trade_date}`}>
                          <td className="tabular">{d.trade_date}</td>
                          <td className="num">
                            {d.underlying_spot !== null
                              ? d.underlying_spot.toLocaleString("en-IN")
                              : "—"}
                          </td>
                          <td className="num text-loss">{formatInr(d.pnl_inr, { signed: true })}</td>
                          <td>
                            {d.open_position_id ? (
                              <button
                                type="button"
                                className="btn"
                                onClick={() => openTradePlaceholder(d.open_position_id ?? "")}
                              >
                                {d.open_position_id}
                              </button>
                            ) : (
                              <span className="text-muted">Flat</span>
                            )}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
