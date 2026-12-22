import { useMemo } from "react";
import {
  usePaperStatusQuery,
  useRunFillsQuery,
  useRunSummaryQuery,
  useRunTradesQuery,
} from "../api/hooks";
import type { RunListItem } from "../api/types";
import { ChartFrame } from "../components/ChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { MetricCard } from "../components/MetricCard";
import { useDashboardStore } from "../store/useDashboardStore";
import { formatInr, formatPct } from "../utils/format";
import { evaluateKillSwitches, toNum } from "../utils/passEAnalytics";

export interface PaperTradingPageProps {
  activeRun: RunListItem;
  runs: RunListItem[];
}

export function PaperTradingPage({ activeRun, runs }: PaperTradingPageProps) {
  const palette = useDashboardStore((s) => s.palette);
  const compareRunId = useDashboardStore((s) => s.compareRunId);
  const setRunId = useDashboardStore((s) => s.setRunId);

  const paperRuns = useMemo(() => runs.filter((r) => r.kind === "paper"), [runs]);
  const targetPaperRun = activeRun.kind === "paper" ? activeRun : (paperRuns[0] ?? null);
  const defaultBtId =
    compareRunId && compareRunId !== targetPaperRun?.id
      ? compareRunId
      : (runs.find((r) => r.kind === "backtest" && !r.is_synthetic)?.id ??
        runs.find((r) => r.kind === "backtest")?.id ??
        null);

  const statusQ = usePaperStatusQuery(targetPaperRun?.id ?? null, defaultBtId);
  const summaryQ = useRunSummaryQuery(targetPaperRun?.id ?? null);
  const tradesQ = useRunTradesQuery(targetPaperRun?.id ?? null, {}, 500);
  const fillsQ = useRunFillsQuery(targetPaperRun?.id ?? null, {}, Boolean(targetPaperRun), 500);

  const status = statusQ.data;
  const summary = summaryQ.data;
  const trades = useMemo(() => tradesQ.data?.trades ?? [], [tradesQ.data?.trades]);
  const paperFills = useMemo(() => tradesQ.data?.paper_fills ?? [], [tradesQ.data?.paper_fills]);
  const costFills = useMemo(() => fillsQ.data?.fills ?? [], [fillsQ.data?.fills]);

  const killResults = useMemo(() => {
    const limits = status?.kill_switches;
    if (!limits) {
      return [];
    }
    const closed = trades.filter((t) => t.is_closed);
    let maxConsecStops = 0;
    let curStops = 0;
    for (const t of closed) {
      if ((t.exit_reason ?? "").toUpperCase().includes("STOP")) {
        curStops += 1;
        if (curStops > maxConsecStops) {
          maxConsecStops = curStops;
        }
      } else {
        curStops = 0;
      }
    }
    const forcedSf = closed.filter((t) =>
      (t.exit_reason ?? "").toUpperCase().includes("MARGIN_SHORTFALL"),
    ).length;

    const spreadRows = status?.observed_spread_summary ?? [];
    const futRow = spreadRows.find((r) => r.instrument_bucket === "FUTURE");
    const optRow = spreadRows.find((r) => r.instrument_bucket === "ATM_OPTION");
    const p75Fut = futRow ? toNum(futRow.p75_spread_bps) : null;
    const p75Opt = optRow ? toNum(optRow.p75_spread_bps) : null;

    return evaluateKillSwitches(limits, {
      closedTrades: closed.length,
      calendarWeeks: 0,
      maxDrawdownPct: Math.abs(summary?.metrics_net?.max_drawdown_pct ?? 0),
      netPnlInr: summary?.metrics_net?.total_pnl_inr ?? 0,
      consecutiveStopLosses: maxConsecStops,
      forcedMarginShortfalls: forcedSf,
      p75FutSpreadBps: p75Fut,
      p75OptSpreadBps: p75Opt,
    });
  }, [status, trades, summary]);

  if (!targetPaperRun) {
    return (
      <div data-testid="paper-empty-state" className="empty-state">
        <h3>No paper run configured</h3>
        <p style={{ margin: "6px 0 0" }}>
          Add a run entry with <code>kind: &quot;paper&quot;</code> in{" "}
          <code>configs/dashboard/runs.yaml</code> pointing at your paper trading folder (for
          example <code>${"{QUAT_DATA_ROOT}"}/gold/runs/paper_live</code>), then restart the API.
        </p>
      </div>
    );
  }

  if (statusQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load paper trading status"
        error={statusQ.error}
        onRetry={() => void statusQ.refetch()}
      />
    );
  }

  const cmpSeries = status?.paper_vs_backtest ?? [];
  const placeholder = status?.cost_placeholder_spreads ?? {};
  const spreadRows = status?.observed_spread_summary ?? [];

  return (
    <div data-testid="paper-trading-page">
      <div className="page-header">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <h1 className="page-title">Paper Trading</h1>
          <span className="pill pill-paper">PAPER</span>
          <span className="pill">DISPLAY ONLY · READ-ONLY</span>
        </div>
        <div className="page-meta">
          {activeRun.kind !== "paper" && (
            <button type="button" className="btn btn-active" onClick={() => setRunId(targetPaperRun.id)}>
              Switch active run to {targetPaperRun.name}
            </button>
          )}
          <span className="tabular">{targetPaperRun.name}</span>
        </div>
      </div>

      {!status?.has_paper_data ? (
        <div className="empty-state" data-testid="paper-no-data-state">
          <h3>No paper trading data yet in {targetPaperRun.id}</h3>
          <p style={{ margin: "6px 0 0" }}>
            {status?.empty_state_message ??
              "Run `scripts/run_kotak_paper.py --live` during NSE market hours to collect ticks and fills, or point `configs/dashboard/runs.yaml` at a populated paper export folder."}
          </p>
        </div>
      ) : (
        <div className="chart-stack">
          <div className="metric-grid">
            <MetricCard
              label="Paper Net PnL"
              value={formatInr(summary?.metrics_net?.total_pnl_inr ?? null, { signed: true })}
              tone={(summary?.metrics_net?.total_pnl_inr ?? 0) >= 0 ? "gain" : "loss"}
              numTrades={summary?.sample_size?.num_trades ?? trades.length + paperFills.length}
              numTradingDays={summary?.sample_size?.num_trading_days ?? 0}
            />
            <MetricCard
              label="Paper Max Drawdown"
              value={formatPct(summary?.metrics_net?.max_drawdown_pct ?? null, { decimals: 2 })}
              tone="loss"
              numTrades={summary?.sample_size?.num_trades ?? trades.length + paperFills.length}
              numTradingDays={summary?.sample_size?.num_trading_days ?? 0}
            />
            <MetricCard
              label="Placeholder Opt Spread Frac"
              value={
                typeof placeholder.options_spread_fraction === "number"
                  ? placeholder.options_spread_fraction.toFixed(2)
                  : "—"
              }
              numTrades={spreadRows.length}
              numTradingDays={summary?.sample_size?.num_trading_days ?? 0}
              secondary={String(placeholder.version ?? "costs.yaml")}
            />
          </div>

          <section className="panel" aria-label="Pre-registered kill-switch criteria">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">
                  Pre-Registered Kill-Switch Criteria (Display Only)
                </h2>
                <div className="text-muted" style={{ fontSize: 11 }}>
                  {status.kill_switches
                    ? `${status.kill_switches.strategy_id} · registered ${status.kill_switches.registration_date ?? "—"} · ${status.kill_switches.sample_status}`
                    : "No pre-registration file loaded."}
                </div>
              </div>
              <span className="pill">Does NOT trigger any action</span>
            </div>
            {killResults.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No kill-switch limits configured.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Criterion</th>
                      <th className="num">Limit</th>
                      <th className="num">Observed</th>
                      <th>Status</th>
                      <th>Note</th>
                    </tr>
                  </thead>
                  <tbody>
                    {killResults.map((kr) => (
                      <tr key={kr.criterion}>
                        <td>{kr.criterion}</td>
                        <td className="num">{kr.limitLabel}</td>
                        <td className="num">{kr.observedLabel}</td>
                        <td>
                          <span
                            className={`pill ${
                              kr.status === "PASS"
                                ? "pill-ok"
                                : kr.status === "BREACH"
                                  ? "pill-breach"
                                  : "pill-warn"
                            }`}
                          >
                            {kr.status}
                          </span>
                        </td>
                        <td className="text-muted">{kr.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <ChartFrame
            title="Paper vs Backtest Running Cumulative PnL"
            subtitle={
              status.compare_run_id
                ? `Aligned dates against ${status.compare_run_id}.`
                : "Select a backtest run to compare cumulative PnL."
            }
            height={220}
            series={[
              {
                id: "paper_cum",
                label: "Paper Cum PnL",
                color: "#2cb5b0",
                lineWidth: 2,
                data: cmpSeries
                  .filter((r) => toNum(r.paper_cum_pnl_inr) !== null)
                  .map((r) => ({
                    time: String(r.trade_date),
                    value: toNum(r.paper_cum_pnl_inr) ?? 0,
                  })),
                formatValue: (v) => formatInr(v, { signed: true }),
              },
              {
                id: "bt_cum",
                label: `Backtest (${status.compare_run_id ?? "none"})`,
                color: "#c4a0f5",
                lineWidth: 2,
                lineStyle: "dashed",
                data: cmpSeries
                  .filter((r) => toNum(r.backtest_cum_pnl_inr) !== null)
                  .map((r) => ({
                    time: String(r.trade_date),
                    value: toNum(r.backtest_cum_pnl_inr) ?? 0,
                  })),
                formatValue: (v) => formatInr(v, { signed: true }),
              },
            ]}
            palette={palette}
            emptyMessage="No overlapping dates between paper and backtest runs yet."
            csvFilename={`${targetPaperRun.id}_vs_backtest.csv`}
            csvRows={cmpSeries}
          />

          <section className="panel" aria-label="Realized vs placeholder spreads">
            <div className="panel-header">
              <h2 className="panel-title">Realized Spreads vs Placeholder Assumptions</h2>
              <span className="pill pill-warn">
                costs.yaml: {String(placeholder.version ?? "—")}{" "}
                {placeholder.is_placeholder ? "(PLACEHOLDER)" : ""}
              </span>
            </div>
            {spreadRows.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No live spread samples yet. Run <code>scripts/run_kotak_paper.py --live</code> and{" "}
                <code>--summarize-spreads</code> during NSE hours to populate{" "}
                <code>gold/spreads/spread_summary.parquet</code>.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Bucket</th>
                      <th>Session</th>
                      <th className="num">Valid Quotes</th>
                      <th className="num">Median bps</th>
                      <th className="num">P75 bps</th>
                      <th className="num">P90 bps</th>
                    </tr>
                  </thead>
                  <tbody>
                    {spreadRows.slice(0, 30).map((sr, i) => (
                      <tr key={i}>
                        <td className="tabular">{String(sr.trade_date ?? "")}</td>
                        <td className="tabular">{String(sr.instrument_bucket ?? "")}</td>
                        <td className="tabular">{String(sr.time_bucket_ist ?? "")}</td>
                        <td className="num">{toNum(sr.valid_quotes) ?? 0}</td>
                        <td className="num">{toNum(sr.median_spread_bps)?.toFixed(2) ?? "—"}</td>
                        <td className="num">{toNum(sr.p75_spread_bps)?.toFixed(2) ?? "—"}</td>
                        <td className="num">{toNum(sr.p90_spread_bps)?.toFixed(2) ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="panel" aria-label="Signal vs fill differences">
            <div className="panel-header">
              <h2 className="panel-title">Signal vs Paper Fill Differences</h2>
              <span className="pill tabular">
                {costFills.length || paperFills.length} rows
              </span>
            </div>
            {costFills.length === 0 && paperFills.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No fill rows recorded in this paper run yet.
              </div>
            ) : costFills.length > 0 ? (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Signal Date</th>
                      <th>Fill Date</th>
                      <th>Contract</th>
                      <th>Side</th>
                      <th className="num">Model Ref</th>
                      <th className="num">Actual Fill</th>
                      <th className="num">Slippage INR</th>
                    </tr>
                  </thead>
                  <tbody>
                    {costFills.slice(0, 100).map((f) => (
                      <tr key={f.fill_id}>
                        <td className="tabular">{f.signal_date}</td>
                        <td className="tabular">{f.fill_date}</td>
                        <td className="tabular">{f.contract_symbol}</td>
                        <td className="tabular">{f.side}</td>
                        <td className="num">{f.reference_price.toFixed(2)}</td>
                        <td className="num">{f.effective_fill_price.toFixed(2)}</td>
                        <td className="num">{formatInr(f.slippage_inr)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Symbol</th>
                      <th>Side</th>
                      <th className="num">Bid</th>
                      <th className="num">Ask</th>
                      <th className="num">Fill Price</th>
                      <th className="num">Charges</th>
                    </tr>
                  </thead>
                  <tbody>
                    {paperFills.slice(0, 100).map((pf, idx) => (
                      <tr key={String(pf.fill_id ?? idx)}>
                        <td className="tabular">{String(pf.trade_date ?? "")}</td>
                        <td className="tabular">{String(pf.trading_symbol ?? "")}</td>
                        <td className="tabular">{String(pf.side ?? "")}</td>
                        <td className="num">{toNum(pf.quote_bid)?.toFixed(2) ?? "—"}</td>
                        <td className="num">{toNum(pf.quote_ask)?.toFixed(2) ?? "—"}</td>
                        <td className="num">{toNum(pf.fill_price)?.toFixed(2) ?? "—"}</td>
                        <td className="num">{formatInr(toNum(pf.total_charges_inr))}</td>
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
