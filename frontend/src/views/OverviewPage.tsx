import { useMemo, useState } from "react";
import { useRunEquityQuery, useRunSummaryQuery, useRunTradesQuery } from "../api/hooks";
import type { EquityPoint, RunListItem } from "../api/types";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import {
  formatCiInterval,
  formatCount,
  formatInr,
  formatPct,
  formatRatio,
  formatSampleSize,
  formatSharpe,
} from "../utils/format";
import { ChartFrame, type ChartSeriesSpec, type PeriodSegment } from "../components/ChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { MetricCard, SMALL_SAMPLE_THRESHOLD } from "../components/MetricCard";

export interface OverviewPageProps {
  activeRun: RunListItem;
  runs: RunListItem[];
}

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

const PALETTE_SERIES_COLORS = {
  default: {
    accent: "#5b9cf5",
    compare: "#b491f8",
    loss: "#e05d67",
  },
  colorblind: {
    accent: "#5b9cf5",
    compare: "#c4a0f5",
    loss: "#e08d38",
  },
} as const;

function normalizeEquityReturnPct(points: EquityPoint[]): { time: string; value: number }[] {
  const basePt = points.find((p) => p.equity_net_inr !== null && p.equity_net_inr > 0);
  if (!basePt || basePt.equity_net_inr === null) {
    return [];
  }
  const base = basePt.equity_net_inr;
  const out: { time: string; value: number }[] = [];
  for (const pt of points) {
    if (pt.equity_net_inr !== null) {
      out.push({ time: pt.trade_date, value: 100 * (pt.equity_net_inr / base - 1) });
    }
  }
  return out;
}

export function OverviewPage({ activeRun, runs }: OverviewPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const compareEnabled = useDashboardStore((s) => s.compareEnabled);
  const compareRunId = useDashboardStore((s) => s.compareRunId);
  const palette = useDashboardStore((s) => s.palette);
  const openTradePlaceholder = useDashboardStore((s) => s.openTradePlaceholder);

  const [recentCount, setRecentCount] = useState<number>(10);
  const [syncDate, setSyncDate] = useState<string | null>(null);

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

  const equityQ = useRunEquityQuery(activeRun.id, dateFilter);
  const compareActive = Boolean(compareEnabled && compareRunId && compareRunId !== activeRun.id);
  const compareQ = useRunEquityQuery(compareRunId, dateFilter, compareActive);
  const tradesQ = useRunTradesQuery(activeRun.id, dateFilter, 500);

  const compareRunMeta = runs.find((r) => r.id === compareRunId) ?? null;

  const equityPoints = useMemo(() => equityQ.data?.points ?? [], [equityQ.data?.points]);
  const comparePoints = useMemo(() => compareQ.data?.points ?? [], [compareQ.data?.points]);
  const periodSegments = useMemo(() => buildPeriodSegments(equityPoints), [equityPoints]);

  const equitySeries: ChartSeriesSpec[] = useMemo(() => {
    const colors = PALETTE_SERIES_COLORS[palette];

    if (compareActive && comparePoints.length > 0) {
      return [
        {
          id: "primary",
          label: `${activeRun.name} (%)`,
          color: colors.accent,
          lineWidth: 2,
          data: normalizeEquityReturnPct(equityPoints),
          formatValue: (v) => formatPct(v, { signed: true }),
        },
        {
          id: "compare",
          label: `${compareRunMeta?.name ?? compareRunId ?? "Compare"} (%)`,
          color: colors.compare,
          lineWidth: 2,
          lineStyle: "dashed",
          data: normalizeEquityReturnPct(comparePoints),
          formatValue: (v) => formatPct(v, { signed: true }),
        },
      ];
    }

    return [
      {
        id: "equity_net",
        label: "Net equity",
        color: colors.accent,
        lineWidth: 2,
        data: equityPoints
          .filter((p) => p.equity_net_inr !== null)
          .map((p) => ({ time: p.trade_date, value: p.equity_net_inr as number })),
        formatValue: (v) => formatInr(v),
      },
    ];
  }, [activeRun.name, compareActive, comparePoints, compareRunId, compareRunMeta?.name, equityPoints, palette]);

  const drawdownSeries: ChartSeriesSpec[] = useMemo(() => {
    const colors = PALETTE_SERIES_COLORS[palette];
    return [
      {
        id: "dd_net",
        label: "Drawdown %",
        color: colors.loss,
        lineWidth: 2,
        data: equityPoints
          .filter((p) => p.drawdown_net_pct !== null)
          .map((p) => ({ time: p.trade_date, value: p.drawdown_net_pct as number })),
        formatValue: (v) => formatPct(v, { signed: true }),
      },
    ];
  }, [equityPoints, palette]);

  if (summaryQ.isLoading) {
    return (
      <div className="empty-state" data-testid="overview-loading">
        Loading run summary for <strong>{activeRun.name}</strong>…
      </div>
    );
  }

  if (summaryQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load run summary"
        error={summaryQ.error}
        onRetry={() => void summaryQ.refetch()}
      />
    );
  }

  if (!summary) {
    return null;
  }

  const net = summary.metrics_net;
  const gross = summary.metrics_gross;
  const nTrades = summary.sample_size?.num_trades ?? net?.num_trades ?? 0;
  const nDays = summary.sample_size?.num_trading_days ?? net?.num_trading_days ?? 0;

  const sharpeCi = summary.bootstrap_cis.find((c) => c.metric === "sharpe_ratio");
  const ddCi = summary.bootstrap_cis.find((c) => c.metric === "max_drawdown_pct");

  const allTrades = tradesQ.data?.trades ?? [];
  const recentTrades =
    recentCount > 0 ? allTrades.slice(-recentCount).reverse() : [...allTrades].reverse();

  return (
    <div data-testid="overview-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">{summary.name}</h1>
          {summary.description && (
            <div className="text-muted" style={{ fontSize: 12 }}>
              {summary.description}
            </div>
          )}
        </div>
        <div className="page-meta">
          <span>
            Period: {summary.period_start ?? "—"} to {summary.period_end ?? "—"}
          </span>
          {summary.holdout_start && summary.holdout_end && (
            <span>
              Holdout: {summary.holdout_start} to {summary.holdout_end}
            </span>
          )}
          <span className="pill">{summary.sample_status}</span>
        </div>
      </div>

      {summary.in_sample_note && (
        <div className="notice-bar" style={{ marginBottom: 10 }}>
          {summary.in_sample_note}
        </div>
      )}

      {!summary.equity_curve_matches_trade_log && (
        <div className="notice-bar" role="alert">
          Note: this run shares an artifact folder with the monthly baseline. Its trade log is
          run-specific, while the folder&apos;s equity curve belongs to the monthly baseline.
        </div>
      )}

      {nTrades < SMALL_SAMPLE_THRESHOLD && (
        <div className="notice-bar" role="alert" data-testid="overview-small-sample-alert">
          Small sample warning: {formatSampleSize(nTrades, nDays)} is below the{" "}
          {SMALL_SAMPLE_THRESHOLD}-trade guideline. Interpret ratios and drawdowns with caution.
        </div>
      )}

      {summary.empty_state_message && !net && (
        <div className="empty-state" style={{ marginBottom: 14 }}>
          <h3>No headline metrics yet</h3>
          <p style={{ margin: 0 }}>{summary.empty_state_message}</p>
        </div>
      )}

      {equityQ.isError && (
        <ErrorPanel
          title="Failed to load equity curve"
          error={equityQ.error}
          onRetry={() => void equityQ.refetch()}
        />
      )}

      {tradesQ.isError && (
        <ErrorPanel
          title="Failed to load trades"
          error={tradesQ.error}
          onRetry={() => void tradesQ.refetch()}
        />
      )}

      <div className="metric-grid" aria-label="Headline performance metrics">
        <MetricCard
          label="Net PnL"
          value={formatInr(net?.total_pnl_inr, { signed: true })}
          tone={(net?.total_pnl_inr ?? 0) > 0 ? "gain" : (net?.total_pnl_inr ?? 0) < 0 ? "loss" : "neutral"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={gross ? `Gross ${formatInr(gross.total_pnl_inr, { signed: true })}` : null}
        />
        <MetricCard
          label="Return on total capital"
          value={formatPct(net?.total_return_pct, { signed: true })}
          tone={(net?.total_return_pct ?? 0) > 0 ? "gain" : (net?.total_return_pct ?? 0) < 0 ? "loss" : "neutral"}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={net?.starting_capital_inr ? `Cap ${formatInr(net.starting_capital_inr)}` : null}
        />
        <MetricCard
          label="Collateralized CAGR"
          value={formatPct(net?.collateralized_cagr_pct, { signed: true })}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={net?.cagr_pct !== null && net?.cagr_pct !== undefined ? `Raw ${formatPct(net.cagr_pct, { signed: true })}` : null}
        />
        <MetricCard
          label="Sharpe ratio"
          value={formatSharpe(net?.sharpe_ratio, { signed: true })}
          tone={(net?.sharpe_ratio ?? 0) > 0 ? "gain" : (net?.sharpe_ratio ?? 0) < 0 ? "loss" : "neutral"}
          numTrades={nTrades}
          numTradingDays={nDays}
          ciText={
            sharpeCi
              ? `95% boot CI ${formatCiInterval(sharpeCi.ci_lower, sharpeCi.ci_upper, (v) => formatSharpe(v, { signed: true }))}`
              : "95% CI unavailable"
          }
          secondary={sharpeCi ? `n=${sharpeCi.n_bootstrap}, b=${sharpeCi.block_length}d` : null}
        />
        <MetricCard
          label="Funded excess Sharpe"
          value={formatSharpe(net?.excess_sharpe_ratio, { signed: true })}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={
            net?.excess_risk_free_rate_annual != null
              ? `Rf ${formatPct(net.excess_risk_free_rate_annual * 100, { decimals: 1 })}`
              : null
          }
        />
        <MetricCard
          label="Max drawdown"
          value={formatPct(net?.max_drawdown_pct)}
          tone={(net?.max_drawdown_pct ?? 0) > 0 ? "loss" : "neutral"}
          numTrades={nTrades}
          numTradingDays={nDays}
          ciText={
            ddCi
              ? `95% boot CI ${formatCiInterval(ddCi.ci_lower, ddCi.ci_upper, (v) => formatPct(v))}`
              : "95% CI unavailable"
          }
          secondary={
            net?.max_drawdown_duration_days != null
              ? `Dur ${formatCount(net.max_drawdown_duration_days)}d`
              : null
          }
        />
        <MetricCard
          label="Win rate"
          value={formatPct(net?.win_rate_pct, { decimals: 1 })}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={
            net?.winning_trades != null && net?.losing_trades != null
              ? `${net.winning_trades}W / ${net.losing_trades}L`
              : null
          }
        />
        <MetricCard
          label="Profit factor"
          value={formatRatio(net?.profit_factor)}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={net?.expectancy_inr != null ? `Exp ${formatInr(net.expectancy_inr, { signed: true })}` : null}
        />
        <MetricCard
          label="Time in market"
          value={formatPct(net?.time_in_market_pct, { decimals: 1 })}
          numTrades={nTrades}
          numTradingDays={nDays}
          secondary={
            net?.avg_active_margin_utilization_pct != null
              ? `Active margin ${formatPct(net.avg_active_margin_utilization_pct, { decimals: 1 })}`
              : null
          }
        />
      </div>

      <div className="two-col">
        <div className="chart-stack">
          <ChartFrame
            title={compareActive ? "Equity curve comparison (% return)" : "Net equity curve (INR)"}
            subtitle={`Filter: ${dateFilter.from ?? summary.period_start ?? "start"} → ${dateFilter.to ?? summary.period_end ?? "end"}${equityQ.data?.downsampled ? " (min-max downsampled)" : ""}`}
            height={230}
            series={equitySeries}
            periodSegments={periodSegments}
            palette={palette}
            csvFilename={`${activeRun.id}_equity_${datePreset}.csv`}
            csvRows={equityPoints.map((p) => ({
              trade_date: p.trade_date,
              period_tag: p.period_tag,
              equity_net_inr: p.equity_net_inr,
              equity_gross_inr: p.equity_gross_inr,
              drawdown_net_pct: p.drawdown_net_pct,
              daily_net_pnl_inr: p.daily_net_pnl_inr,
            }))}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            formatAxisValue={
              compareActive ? (v) => formatPct(v, { decimals: 1, signed: true }) : (v) => formatInr(v)
            }
            emptyMessage="No equity curve points exist for this run and date range."
          />

          <ChartFrame
            title="Underwater drawdown (%)"
            subtitle="Synced crosshair with equity curve · plotted at exact trading date"
            height={170}
            series={drawdownSeries}
            periodSegments={periodSegments}
            palette={palette}
            csvFilename={`${activeRun.id}_drawdown_${datePreset}.csv`}
            csvRows={equityPoints.map((p) => ({
              trade_date: p.trade_date,
              period_tag: p.period_tag,
              drawdown_net_pct: p.drawdown_net_pct,
            }))}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            formatAxisValue={(v) => formatPct(v, { decimals: 1 })}
            emptyMessage="No drawdown series available for this run."
          />
        </div>

        <section className="panel" aria-label="Deflated Sharpe ratio assumptions">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Deflated Sharpe Ratio (DSR)</h2>
              <div className="text-muted" style={{ fontSize: 11 }}>
                Sensitivity across trial counts &amp; Sharpe dispersion ({formatSampleSize(nTrades, nDays)})
              </div>
            </div>
          </div>
          {summary.dsr_table.length === 0 ? (
            <div className="empty-state" style={{ margin: 12 }}>
              DSR unavailable (insufficient daily returns or zero variance).
            </div>
          ) : (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Dispersion assumption</th>
                    <th className="num">Trials</th>
                    <th className="num">Std(SR)</th>
                    <th className="num">Bench SR</th>
                    <th className="num">DSR</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.dsr_table.map((row) => (
                    <tr key={`${row.trials}-${row.trial_sr_std_label}`}>
                      <td>{row.trial_sr_std_label}</td>
                      <td className="num">{row.trials}</td>
                      <td className="num">{formatRatio(row.trial_sr_std, 2)}</td>
                      <td className="num">{formatSharpe(row.benchmark_sharpe, { signed: true })}</td>
                      <td
                        className={`num ${row.dsr >= 0.95 ? "text-gain" : row.dsr < 0.5 ? "text-loss" : ""}`}
                      >
                        {formatPct(row.dsr * 100, { decimals: 1 })}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="panel-header" style={{ borderTop: "1px solid var(--border-hairline)" }}>
            <h2 className="panel-title">Optional metadata &amp; reports</h2>
          </div>
          <div style={{ padding: "8px 12px", fontSize: 11 }} className="text-muted">
            <div>Model role: {summary.model_role_label}</div>
            <div style={{ marginTop: 4 }}>
              Reports: {summary.available_reports.length > 0 ? summary.available_reports.join(", ") : "none"}
            </div>
            {Object.keys(summary.missing_optional_columns).length > 0 && (
              <div style={{ marginTop: 4 }}>
                Missing optional columns:{" "}
                {Object.entries(summary.missing_optional_columns)
                  .map(([tbl, cols]) => `${tbl} (${cols.length})`)
                  .join(", ")}
              </div>
            )}
          </div>
        </section>
      </div>

      <section className="panel" aria-label="Recent trades">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Recent trades</h2>
            <div className="text-muted" style={{ fontSize: 11 }}>
              Entry dates reflect actual fill date (not signal date) · showing {recentTrades.length} of{" "}
              {allTrades.length}
            </div>
          </div>
          <div className="panel-actions">
            <label className="control-group">
              <span className="control-label">Show last</span>
              <select
                aria-label="Recent trade count"
                className="select-input tabular"
                value={recentCount}
                onChange={(ev) => setRecentCount(Number(ev.target.value))}
              >
                <option value={10}>10</option>
                <option value={25}>25</option>
                <option value={0}>All</option>
              </select>
            </label>
          </div>
        </div>

        {tradesQ.isLoading ? (
          <div style={{ padding: 14 }} className="text-muted">
            Loading trades…
          </div>
        ) : recentTrades.length === 0 ? (
          <div className="empty-state" style={{ margin: 12 }} data-testid="empty-trades-state">
            No trades recorded for this run and date range.
          </div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Entry fill date</th>
                  <th>Exit date</th>
                  <th>Exit reason</th>
                  <th className="num">Net PnL</th>
                  <th>Period</th>
                  <th>Inspector</th>
                </tr>
              </thead>
              <tbody>
                {recentTrades.map((t) => (
                  <tr key={t.position_id}>
                    <td className="tabular">{t.position_id}</td>
                    <td
                      className="tabular"
                      title={`Signal date: ${t.entry_signal_date} → Fill date: ${t.entry_date}`}
                    >
                      {t.entry_date}
                      {t.entry_signal_date !== t.entry_date && (
                        <span className="text-muted" style={{ marginLeft: 6, fontSize: 10 }}>
                          (sig {t.entry_signal_date})
                        </span>
                      )}
                    </td>
                    <td className="tabular">{t.exit_date ?? "Open"}</td>
                    <td>{t.exit_reason ?? "—"}</td>
                    <td
                      className={`num ${(t.net_pnl_inr ?? 0) > 0 ? "text-gain" : (t.net_pnl_inr ?? 0) < 0 ? "text-loss" : ""}`}
                    >
                      {formatInr(t.net_pnl_inr, { signed: true })}
                    </td>
                    <td>
                      <span className="pill">{t.period_tag}</span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => openTradePlaceholder(t.position_id)}
                      >
                        Inspect trade
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
