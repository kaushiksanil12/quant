import { useMemo, useState } from "react";
import { useRunAttributionQuery, useRunSummaryQuery } from "../api/hooks";
import type { RunListItem } from "../api/types";
import { EChartFrame } from "../components/EChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { MetricCard } from "../components/MetricCard";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import { formatInr, formatPct, formatSampleSize } from "../utils/format";
import { computeResidualShare } from "../utils/passDAnalytics";

export interface AttributionPageProps {
  activeRun: RunListItem;
}

const PALETTE_STACK = {
  default: {
    theta: "#35b887",
    vega: "#6ca6e8",
    optDg: "#a894e6",
    hedge: "#d4a24c",
    residual: "#94a3b8",
    charges: "#e0636a",
    slippage: "#b93f4a",
    net: "#eef0f2",
  },
  colorblind: {
    theta: "#2cb5b0",
    vega: "#6ca6e8",
    optDg: "#a894e6",
    hedge: "#f0c26b",
    residual: "#94a3b8",
    charges: "#e3913b",
    slippage: "#b5691d",
    net: "#eef0f2",
  },
} as const;

export function AttributionPage({ activeRun }: AttributionPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);
  const [residualThresholdPct, setResidualThresholdPct] = useState<number>(25);

  const colors = PALETTE_STACK[palette];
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

  const attrQ = useRunAttributionQuery(activeRun.id, dateFilter, true, 5000);
  const data = attrQ.data;

  const series = useMemo(() => data?.series ?? [], [data?.series]);
  const yearly = useMemo(() => data?.yearly ?? [], [data?.yearly]);
  const totals = useMemo(() => data?.totals ?? {}, [data?.totals]);
  const costByType = useMemo(() => data?.cost_by_type ?? {}, [data?.cost_by_type]);
  const costYearly = useMemo(
    () => data?.cost_by_type_yearly ?? [],
    [data?.cost_by_type_yearly],
  );

  const resCheck = useMemo(
    () => computeResidualShare(totals, residualThresholdPct),
    [totals, residualThresholdPct],
  );

  const cumAreaOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: {
        top: 2,
        textStyle: { color: "#c2c7cf", fontSize: 10 },
      },
      grid: { left: 68, right: 20, top: 36, bottom: 32 },
      xAxis: {
        type: "category",
        data: series.map((s) => s.trade_date),
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242830" } },
      },
      // Stack option_delta_gamma (= hedged_dg - hedge) separately from hedge to avoid double-counting.
      series: [
        {
          name: "Theta",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.theta },
          data: series.map((s) => Number(s.cum_theta_pnl_inr.toFixed(2))),
        },
        {
          name: "Vega",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.vega },
          data: series.map((s) => Number(s.cum_vega_pnl_inr.toFixed(2))),
        },
        {
          name: "Opt Delta/Gamma",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.optDg },
          data: series.map((s) =>
            Number((s.cum_hedged_delta_gamma_pnl_inr - s.cum_hedge_pnl_inr).toFixed(2)),
          ),
        },
        {
          name: "Futures Hedge",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.hedge },
          data: series.map((s) => Number(s.cum_hedge_pnl_inr.toFixed(2))),
        },
        {
          name: "Residual",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.residual },
          data: series.map((s) => Number(s.cum_residual_pnl_inr.toFixed(2))),
        },
        {
          name: "Explicit Charges",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.charges },
          data: series.map((s) => Number(s.cum_explicit_charges_inr.toFixed(2))),
        },
        {
          name: "Slippage",
          type: "line",
          stack: "pnl",
          areaStyle: { opacity: 0.45 },
          showSymbol: false,
          lineStyle: { width: 1 },
          itemStyle: { color: colors.slippage },
          data: series.map((s) => Number(s.cum_slippage_inr.toFixed(2))),
        },
        {
          name: "Net PnL",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 2, type: "dashed", color: colors.net },
          itemStyle: { color: colors.net },
          data: series.map((s) => Number(s.cum_net_pnl_inr.toFixed(2))),
        },
      ],
    }),
    [series, colors],
  );

  const yearlyBarOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 2, textStyle: { color: "#c2c7cf", fontSize: 10 } },
      grid: { left: 68, right: 20, top: 36, bottom: 32 },
      xAxis: {
        type: "category",
        data: yearly.map((y) => String(y.year)),
        axisLabel: { color: "#c2c7cf", fontSize: 10 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242830" } },
      },
      series: [
        {
          name: "Theta",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.theta },
          data: yearly.map((y) => Number(y.theta_pnl_inr.toFixed(2))),
        },
        {
          name: "Vega",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.vega },
          data: yearly.map((y) => Number(y.vega_pnl_inr.toFixed(2))),
        },
        {
          name: "Opt Delta/Gamma",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.optDg },
          data: yearly.map((y) =>
            Number(
              (
                y.option_delta_gamma_pnl_inr ??
                y.hedged_delta_gamma_pnl_inr - y.hedge_pnl_inr
              ).toFixed(2),
            ),
          ),
        },
        {
          name: "Futures Hedge",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.hedge },
          data: yearly.map((y) => Number(y.hedge_pnl_inr.toFixed(2))),
        },
        {
          name: "Residual",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.residual },
          data: yearly.map((y) => Number(y.residual_pnl_inr.toFixed(2))),
        },
        {
          name: "Explicit Charges",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.charges },
          data: yearly.map((y) => Number(y.explicit_charges_inr.toFixed(2))),
        },
        {
          name: "Slippage",
          type: "bar",
          stack: "yr",
          itemStyle: { color: colors.slippage },
          data: yearly.map((y) => Number(y.slippage_inr.toFixed(2))),
        },
        {
          name: "Net PnL",
          type: "line",
          symbolSize: 6,
          lineStyle: { width: 2, color: colors.net },
          itemStyle: { color: colors.net },
          data: yearly.map((y) => Number(y.net_pnl_inr.toFixed(2))),
        },
      ],
    }),
    [yearly, colors],
  );

  const costItems = useMemo(
    () => [
      { key: "Brokerage", value: costByType.brokerage_inr ?? 0 },
      { key: "STT", value: costByType.stt_inr ?? 0 },
      { key: "Exchange Txn", value: costByType.exchange_txn_inr ?? 0 },
      { key: "SEBI Fee", value: costByType.sebi_turnover_inr ?? 0 },
      { key: "Stamp Duty", value: costByType.stamp_duty_inr ?? 0 },
      { key: "GST", value: costByType.gst_inr ?? 0 },
      { key: "Slippage", value: costByType.slippage_inr ?? 0 },
    ],
    [costByType],
  );

  const costBarOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 95, right: 24, top: 16, bottom: 28 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#8f96a0", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242830" } },
      },
      yAxis: {
        type: "category",
        data: costItems.map((c) => c.key),
        axisLabel: { color: "#c2c7cf", fontSize: 11 },
        axisLine: { lineStyle: { color: "#363b45" } },
      },
      series: [
        {
          name: "Cost INR",
          type: "bar",
          data: costItems.map((c) => ({
            value: Number(c.value.toFixed(2)),
            itemStyle: { color: c.key === "Slippage" ? colors.slippage : colors.charges },
          })),
        },
      ],
    }),
    [costItems, colors.slippage, colors.charges],
  );

  const nTrades = summary?.sample_size?.num_trades ?? 0;
  const nDays = summary?.sample_size?.num_trading_days ?? series.length;
  const sampleText = formatSampleSize(nTrades, nDays);

  if (attrQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load PnL attribution"
        error={attrQ.error}
        onRetry={() => void attrQ.refetch()}
      />
    );
  }

  return (
    <div data-testid="attribution-page">
      <div className="page-header">
        <h1 className="page-title">PnL Attribution</h1>
        <div className="page-meta">
          <label className="control-group">
            <span className="control-label">Residual threshold %</span>
            <input
              aria-label="Residual share warning threshold percent"
              type="number"
              min={1}
              max={100}
              step={1}
              className="num-input"
              value={residualThresholdPct}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v) && v >= 1 && v <= 100) {
                  setResidualThresholdPct(v);
                }
              }}
            />
          </label>
          <span className="tabular">{sampleText}</span>
        </div>
      </div>

      {data && data.has_attribution_columns === false && (
        <div className="notice-bar" role="alert">
          Optional Greek attribution columns are missing in equity_curve.parquet; Greek components
          default to zero. Missing columns:{" "}
          {(data.missing_optional_columns ?? []).join(", ") || "attribution fields"}.
        </div>
      )}

      {resCheck.exceedsThreshold && (
        <div className="notice-bar" role="alert" data-testid="residual-threshold-warning">
          <strong>High Residual Share Warning:</strong> |Residual| is{" "}
          <span className="tabular">{formatPct(resCheck.sharePct, { decimals: 1 })}</span> of |Gross PnL| (
          <span className="tabular">{formatInr(resCheck.residualInr, { signed: true })}</span> vs{" "}
          <span className="tabular">{formatInr(resCheck.grossInr, { signed: true })}</span>),
          exceeding the configured {residualThresholdPct}% threshold. Investigate IV/Greek
          consistency, stale settles, or forward-source switches before trusting the Greek split.
        </div>
      )}

      <div className="metric-grid">
        <MetricCard
          label="Residual Share of |Gross|"
          value={formatPct(resCheck.sharePct, { decimals: 1 })}
          tone={resCheck.exceedsThreshold ? "loss" : "neutral"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={`Threshold: ${residualThresholdPct}%`}
        />
        <MetricCard
          label="Theta PnL"
          value={formatInr(totals.theta_pnl_inr ?? 0, { signed: true })}
          tone={(totals.theta_pnl_inr ?? 0) >= 0 ? "gain" : "loss"}
          numTrades={nTrades}
          numTradingDays={nDays}
        />
        <MetricCard
          label="Vega PnL"
          value={formatInr(totals.vega_pnl_inr ?? 0, { signed: true })}
          tone={(totals.vega_pnl_inr ?? 0) >= 0 ? "gain" : "loss"}
          numTrades={nTrades}
          numTradingDays={nDays}
        />
        <MetricCard
          label="Opt Delta/Gamma"
          value={formatInr(
            totals.option_delta_gamma_pnl_inr ??
              (totals.hedged_delta_gamma_pnl_inr ?? 0) - (totals.hedge_pnl_inr ?? 0),
            { signed: true },
          )}
          numTrades={nTrades}
          numTradingDays={nDays}
        />
        <MetricCard
          label="Futures Hedge PnL"
          value={formatInr(totals.hedge_pnl_inr ?? 0, { signed: true })}
          numTrades={nTrades}
          numTradingDays={nDays}
        />
        <MetricCard
          label="Total Costs (Charges + Slip)"
          value={formatInr(
            (totals.explicit_charges_inr ?? 0) + (totals.slippage_inr ?? 0),
            { signed: true },
          )}
          tone="loss"
          numTrades={nTrades}
          numTradingDays={nDays}
        />
      </div>

      {attrQ.isLoading ? (
        <div className="empty-state">Loading attribution series…</div>
      ) : !data?.available || series.length === 0 ? (
        <div className="empty-state">
          <h3>No attribution data available</h3>
          <p style={{ margin: 0 }}>
            {activeRun.empty_state_message ??
              "This run does not contain equity_curve.parquet attribution rows."}
          </p>
        </div>
      ) : (
        <div className="chart-stack">
          <div className="panel" style={{ padding: "8px 12px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 4 }}>
              <span className="text-muted">|Residual| / |Gross PnL| gauge</span>
              <span className="tabular">
                {formatPct(resCheck.sharePct, { decimals: 1 })} vs {residualThresholdPct}% threshold
              </span>
            </div>
            <div className="threshold-bar">
              <div
                className={`threshold-bar-fill ${resCheck.exceedsThreshold ? "over" : ""}`}
                style={{ width: `${Math.min(100, resCheck.sharePct ?? 0)}%` }}
              />
              <div
                className="threshold-bar-marker"
                style={{ left: `${Math.min(100, residualThresholdPct)}%` }}
                title={`Threshold ${residualThresholdPct}%`}
              />
            </div>
          </div>

          <EChartFrame
            title="Cumulative PnL Decomposition"
            subtitle="Stacked area separating Theta, Vega, Opt Delta/Gamma, Futures Hedge, Residual, Explicit Charges, and Slippage (zero double-counting)."
            height={300}
            option={cumAreaOption}
            isEmpty={series.length === 0}
            csvFilename={`${activeRun.id}_attribution_cum.csv`}
            csvRows={series.map((s) => ({
              trade_date: s.trade_date,
              cum_theta_pnl_inr: s.cum_theta_pnl_inr,
              cum_vega_pnl_inr: s.cum_vega_pnl_inr,
              cum_opt_delta_gamma_inr: s.cum_hedged_delta_gamma_pnl_inr - s.cum_hedge_pnl_inr,
              cum_hedge_pnl_inr: s.cum_hedge_pnl_inr,
              cum_residual_pnl_inr: s.cum_residual_pnl_inr,
              cum_explicit_charges_inr: s.cum_explicit_charges_inr,
              cum_slippage_inr: s.cum_slippage_inr,
              cum_net_pnl_inr: s.cum_net_pnl_inr,
            }))}
          />

          <EChartFrame
            title="Yearly PnL Attribution (Stacked Bar)"
            height={280}
            option={yearlyBarOption}
            isEmpty={yearly.length === 0}
            csvFilename={`${activeRun.id}_attribution_yearly.csv`}
            csvRows={yearly.map((y) => ({
              year: y.year,
              theta_pnl_inr: y.theta_pnl_inr,
              vega_pnl_inr: y.vega_pnl_inr,
              opt_delta_gamma_inr:
                y.option_delta_gamma_pnl_inr ?? y.hedged_delta_gamma_pnl_inr - y.hedge_pnl_inr,
              hedge_pnl_inr: y.hedge_pnl_inr,
              residual_pnl_inr: y.residual_pnl_inr,
              explicit_charges_inr: y.explicit_charges_inr,
              slippage_inr: y.slippage_inr,
              net_pnl_inr: y.net_pnl_inr,
            }))}
          />

          <div className="two-col">
            <EChartFrame
              title="Cost Breakdown by Type"
              subtitle="Totals aggregated from cost_breakdown.parquet across selected range."
              height={240}
              option={costBarOption}
              isEmpty={costYearly.length === 0}
              emptyMessage="No cost_breakdown.parquet rows available for this run."
              csvFilename={`${activeRun.id}_cost_by_type.csv`}
              csvRows={costItems.map((c) => ({ cost_type: c.key, total_inr: c.value }))}
            />

            <section className="panel" aria-label="Costs as percentage of gross PnL by year">
              <div className="panel-header">
                <h2 className="panel-title">Costs by Type &amp; % of |Gross PnL| by Year</h2>
              </div>
              {costYearly.length === 0 ? (
                <div className="empty-state" style={{ margin: 12 }}>
                  No yearly fill costs available.
                </div>
              ) : (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Year</th>
                        <th className="num">Charges</th>
                        <th className="num">Slippage</th>
                        <th className="num">Total Cost</th>
                        <th className="num">Gross PnL</th>
                        <th className="num">Cost / |Gross|</th>
                      </tr>
                    </thead>
                    <tbody>
                      {costYearly.map((cy) => (
                        <tr key={cy.year}>
                          <td className="tabular">{cy.year}</td>
                          <td className="num">{formatInr(cy.total_charges_inr)}</td>
                          <td className="num">{formatInr(cy.slippage_inr)}</td>
                          <td className="num text-loss">
                            {formatInr(cy.total_cost_with_slippage_inr)}
                          </td>
                          <td className="num">{formatInr(cy.gross_pnl_inr, { signed: true })}</td>
                          <td className="num">
                            {cy.cost_pct_of_gross !== null
                              ? formatPct(cy.cost_pct_of_gross, { decimals: 1 })
                              : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
