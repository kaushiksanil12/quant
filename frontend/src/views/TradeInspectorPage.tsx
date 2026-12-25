import { useEffect, useMemo, useState } from "react";
import { useRunSummaryQuery, useRunTradesQuery, useTradeDetailQuery } from "../api/hooks";
import type { GreekAttributionItem, RunListItem } from "../api/types";
import { ChartFrame, type HorizontalRefLine } from "../components/ChartFrame";
import { EChartFrame } from "../components/EChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { TradesTable } from "../components/TradesTable";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import { formatInr } from "../utils/format";
import {
  computeTradeTargets,
  deriveQuoteSourceLabel,
  extractStrikesLabel,
  reconcileWaterfall,
  sumLegCostTotals,
} from "../utils/passDAnalytics";
import type { StrategyMarker } from "../utils/strategyCharts";

export interface TradeInspectorPageProps {
  activeRun: RunListItem;
}

const PALETTE_COLORS = {
  default: { gain: "#35b887", loss: "#e0636a", net: "#6ca6e8", amber: "#d4a24c" },
  colorblind: { gain: "#2cb5b0", loss: "#e3913b", net: "#6ca6e8", amber: "#f0c26b" },
} as const;

function buildWaterfallOption(
  items: GreekAttributionItem[],
  colors: { gain: string; loss: string; net: string },
) {
  const labels = items.map((x) => x.label);
  const helpers: number[] = [];
  const barData: { value: number; itemStyle: { color: string } }[] = [];
  let running = 0;

  for (const item of items) {
    if (item.component === "net_pnl") {
      helpers.push(item.value_inr >= 0 ? 0 : item.value_inr);
      barData.push({
        value: Math.abs(item.value_inr),
        itemStyle: { color: colors.net },
      });
      continue;
    }
    const start = running;
    const end = running + item.value_inr;
    helpers.push(Math.min(start, end));
    barData.push({
      value: Math.abs(item.value_inr),
      itemStyle: { color: item.value_inr >= 0 ? colors.gain : colors.loss },
    });
    running = end;
  }

  return {
    backgroundColor: "transparent",
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      formatter: (params: unknown) => {
        const list = Array.isArray(params) ? params : [];
        const p = list[0] as { dataIndex?: number } | undefined;
        const idx = p?.dataIndex ?? 0;
        const item = items[idx];
        if (!item) {
          return "";
        }
        return `${item.label}: ${formatInr(item.value_inr, { signed: true })}`;
      },
    },
    grid: { left: 68, right: 18, top: 20, bottom: 52 },
    xAxis: {
      type: "category",
      data: labels,
      axisLabel: { color: "#c2c7cf", fontSize: 10, rotate: 20 },
      axisLine: { lineStyle: { color: "#363b45" } },
    },
    yAxis: {
      type: "value",
      axisLabel: { color: "#8f96a0", fontSize: 10 },
      splitLine: { lineStyle: { color: "#242830" } },
    },
    series: [
      {
        name: "Base",
        type: "bar",
        stack: "wf",
        silent: true,
        itemStyle: { color: "transparent" },
        data: helpers,
      },
      {
        name: "PnL INR",
        type: "bar",
        stack: "wf",
        data: barData,
      },
    ],
  };
}

export function TradeInspectorPage({ activeRun }: TradeInspectorPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);
  const tradeId = useDashboardStore((s) => s.tradeId);
  const setTradeId = useDashboardStore((s) => s.setTradeId);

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

  const tradesQ = useRunTradesQuery(activeRun.id, dateFilter, 2000);
  const trades = useMemo(() => tradesQ.data?.trades ?? [], [tradesQ.data?.trades]);

  useEffect(() => {
    if (trades.length === 0) {
      return;
    }
    const exists = tradeId ? trades.some((t) => t.position_id === tradeId) : false;
    if (!exists && trades[0]) {
      setTradeId(trades[0].position_id);
    }
  }, [trades, tradeId, setTradeId]);

  const activeTradeId =
    tradeId && trades.some((t) => t.position_id === tradeId)
      ? tradeId
      : (trades[0]?.position_id ?? null);

  const activeIdx = useMemo(
    () => (activeTradeId ? trades.findIndex((t) => t.position_id === activeTradeId) : -1),
    [trades, activeTradeId],
  );

  const prevTrade = activeIdx > 0 ? trades[activeIdx - 1] : null;
  const nextTrade = activeIdx >= 0 && activeIdx < trades.length - 1 ? trades[activeIdx + 1] : null;

  const detailQ = useTradeDetailQuery(activeRun.id, activeTradeId);
  const detail = detailQ.data;

  const waterfallCheck = useMemo(
    () => reconcileWaterfall(detail?.greek_attribution ?? [], 1.0),
    [detail?.greek_attribution],
  );

  const waterfallOption = useMemo(
    () => buildWaterfallOption(detail?.greek_attribution ?? [], colors),
    [detail?.greek_attribution, colors],
  );

  const targets = useMemo(
    () =>
      detail
        ? computeTradeTargets(detail.trade)
        : { profitTargetPnlInr: null, stopLossPnlInr: null, creditBasisInr: null },
    [detail],
  );

  const targetLines = useMemo<HorizontalRefLine[]>(() => {
    const out: HorizontalRefLine[] = [{ value: 0, color: "#8f96a0", label: "Break-even" }];
    if (targets.profitTargetPnlInr !== null) {
      out.push({
        value: targets.profitTargetPnlInr,
        color: colors.gain,
        label: "50% Profit Target",
      });
    }
    if (targets.stopLossPnlInr !== null) {
      out.push({
        value: targets.stopLossPnlInr,
        color: colors.loss,
        label: "2x Credit Stop",
      });
    }
    return out;
  }, [targets, colors.gain, colors.loss]);

  const hedgeMarkers = useMemo<StrategyMarker[]>(() => {
    if (!detail) {
      return [];
    }
    return detail.legs_and_hedges
      .filter((l) => l.instrument_type === "FUTIDX" || (l.trade_tag ?? "").includes("HEDGE"))
      .map((l) => ({
        id: `insp-h-${l.fill_id}`,
        tradeId: detail.trade.position_id,
        time: l.fill_date,
        position: l.side === "BUY" ? ("belowBar" as const) : ("aboveBar" as const),
        shape: "circle" as const,
        color: colors.amber,
        text: l.side === "BUY" ? "H+" : "H-",
        size: 1,
        kind: "hedge" as const,
        tradeTag: l.trade_tag ?? "HEDGE",
        signalDate: l.signal_date,
        fillDate: l.fill_date,
        fillPrice: l.effective_fill_price,
        slippageInr: l.slippage_inr,
        totalChargesInr: l.total_charges_inr,
        netPnlInr: null,
        exitReason: null,
        strike: null,
        creditInr: null,
        itemizedCharges: null,
      }));
  }, [detail, colors.amber]);

  const costSumCheck = useMemo(
    () => sumLegCostTotals(detail?.legs_and_hedges ?? []),
    [detail?.legs_and_hedges],
  );

  const anyPlaceholderLeg = useMemo(
    () => (detail?.legs_and_hedges ?? []).some((l) => l.is_placeholder_schedule === true),
    [detail?.legs_and_hedges],
  );

  if (tradesQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load trade log"
        error={tradesQ.error}
        onRetry={() => void tradesQ.refetch()}
      />
    );
  }

  return (
    <div data-testid="trade-inspector-page">
      <div className="page-header">
        <h1 className="page-title">Trade Inspector</h1>
        <div className="page-meta">
          <button
            type="button"
            className="btn"
            disabled={!prevTrade}
            onClick={() => prevTrade && setTradeId(prevTrade.position_id)}
          >
            ← Prev trade
          </button>
          <span className="tabular" data-testid="inspector-position-label">
            {activeIdx >= 0 ? `${activeIdx + 1} / ${trades.length}` : `0 / ${trades.length}`}
          </span>
          <button
            type="button"
            className="btn"
            disabled={!nextTrade}
            onClick={() => nextTrade && setTradeId(nextTrade.position_id)}
          >
            Next trade →
          </button>
        </div>
      </div>

      {tradesQ.isLoading ? (
        <div className="empty-state">Loading trades…</div>
      ) : trades.length === 0 ? (
        <div className="empty-state">
          <h3>No trades in selected range</h3>
          <p style={{ margin: 0 }}>
            {tradesQ.data?.empty_state_message ??
              "This run recorded zero option trades for the active date range."}
          </p>
        </div>
      ) : detailQ.isError ? (
        <ErrorPanel
          title={`Could not load trade ${activeTradeId ?? ""}`}
          error={detailQ.error}
          onRetry={() => void detailQ.refetch()}
        />
      ) : detailQ.isLoading || !detail ? (
        <div className="empty-state">Loading trade detail…</div>
      ) : (
        <div className="chart-stack">
          <section className="panel" aria-label="Trade summary header">
            <div className="panel-header">
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <h2 className="panel-title tabular" data-testid="inspector-trade-id">
                  {detail.trade.position_id}
                </h2>
                <span className="pill">{detail.trade.structure_type}</span>
                {!detail.trade.is_closed && <span className="pill pill-warn">OPEN</span>}
                {anyPlaceholderLeg && (
                  <span className="pill pill-warn">PLACEHOLDER COST SCHEDULE</span>
                )}
              </div>
              <div
                className={`metric-value tabular ${
                  (detail.trade.net_pnl_inr ?? 0) >= 0 ? "gain" : "loss"
                }`}
                style={{ fontSize: 16 }}
              >
                {formatInr(detail.trade.net_pnl_inr, { signed: true })}
              </div>
            </div>
            <div className="kv-strip">
              <div>
                <span className="kv-key">Strikes</span>
                <div className="tabular">{extractStrikesLabel(detail.trade, detail.legs_and_hedges)}</div>
              </div>
              <div>
                <span className="kv-key">Expiry</span>
                <div className="tabular">{detail.trade.target_expiry ?? "—"}</div>
              </div>
              <div>
                <span className="kv-key">Lots × PIT Lot Size</span>
                <div className="tabular">
                  {detail.trade.lots !== null && detail.trade.lot_size !== null
                    ? `${detail.trade.lots} × ${detail.trade.lot_size}`
                    : "—"}
                </div>
              </div>
              <div>
                <span className="kv-key">Entry fill (signal)</span>
                <div className="tabular">
                  {detail.trade.entry_date} (sig {detail.trade.entry_signal_date})
                </div>
              </div>
              <div>
                <span className="kv-key">Exit fill / Reason</span>
                <div className="tabular">
                  {detail.trade.exit_date ?? "OPEN"} · {detail.trade.exit_reason ?? "OPEN"}
                </div>
              </div>
              <div>
                <span className="kv-key">Credit Basis</span>
                <div className="tabular">{formatInr(targets.creditBasisInr)}</div>
              </div>
              <div>
                <span className="kv-key">Timeline Source</span>
                <div className="tabular">{detail.timeline_source}</div>
              </div>
            </div>
          </section>

          <div className="two-col">
            <ChartFrame
              title="Trade Cumulative PnL Timeline"
              subtitle="Daily net PnL during trade with 50% profit target, 2x credit stop, and futures hedge markers."
              height={240}
              series={[
                {
                  id: "trade_cum_pnl",
                  label: "Cum Net PnL",
                  color: colors.net,
                  lineWidth: 2,
                  data: detail.timeline
                    .filter((p) => p.cumulative_net_pnl_inr !== null)
                    .map((p) => ({
                      time: p.trade_date,
                      value: p.cumulative_net_pnl_inr ?? 0,
                    })),
                  formatValue: (v) => formatInr(v, { signed: true }),
                },
              ]}
              horizontalLines={targetLines}
              markers={hedgeMarkers}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              formatAxisValue={(v) => formatInr(v)}
              emptyMessage="No daily timeline rows matched this trade."
              csvFilename={`${activeRun.id}_${detail.trade.position_id}_timeline.csv`}
              csvRows={detail.timeline.map((p) => ({
                trade_date: p.trade_date,
                underlying_spot: p.underlying_spot,
                daily_net_pnl_inr: p.daily_net_pnl_inr,
                cumulative_net_pnl_inr: p.cumulative_net_pnl_inr,
                net_delta_lots: p.net_delta_lots,
                hedge_signed_lots: p.hedge_signed_lots,
              }))}
            />

            <ChartFrame
              title="Net Delta & Hedge Lots"
              subtitle="Portfolio net delta (lots) and signed futures hedge lots during trade."
              height={240}
              series={[
                {
                  id: "net_delta",
                  label: "Net Delta (lots)",
                  color: colors.gain,
                  lineWidth: 2,
                  data: detail.timeline
                    .filter((p) => p.net_delta_lots !== null)
                    .map((p) => ({ time: p.trade_date, value: p.net_delta_lots ?? 0 })),
                  formatValue: (v) => v.toFixed(3),
                },
                {
                  id: "hedge_lots",
                  label: "Hedge Signed Lots",
                  color: colors.amber,
                  lineWidth: 1,
                  lineStyle: "dashed",
                  data: detail.timeline
                    .filter((p) => p.hedge_signed_lots !== null)
                    .map((p) => ({ time: p.trade_date, value: p.hedge_signed_lots ?? 0 })),
                  formatValue: (v) => v.toFixed(0),
                },
              ]}
              horizontalLines={[{ value: 0, color: "#8f96a0", label: "0" }]}
              markers={hedgeMarkers}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              emptyMessage="Delta/hedge columns unavailable for this trade."
              csvFilename={`${activeRun.id}_${detail.trade.position_id}_delta.csv`}
              csvRows={detail.timeline.map((p) => ({
                trade_date: p.trade_date,
                net_delta_lots: p.net_delta_lots,
                hedge_signed_lots: p.hedge_signed_lots,
              }))}
            />
          </div>

          {waterfallCheck.isMismatch && (
            <div className="notice-bar" role="alert" data-testid="waterfall-mismatch-warning">
              <strong>Attribution Reconciliation Warning:</strong> Waterfall parts sum to{" "}
              <span className="tabular">{formatInr(waterfallCheck.partsSum, { signed: true })}</span>{" "}
              vs reported Net PnL{" "}
              <span className="tabular">{formatInr(waterfallCheck.netTotal, { signed: true })}</span>{" "}
              (difference:{" "}
              <span className="tabular">{formatInr(waterfallCheck.diff, { signed: true })}</span>).
              This commonly happens when optional attribution or cost columns are missing.
            </div>
          )}

          <EChartFrame
            title="Greek Attribution Waterfall"
            subtitle={`Parts sum: ${formatInr(waterfallCheck.partsSum, { signed: true })} | Net PnL: ${formatInr(waterfallCheck.netTotal, { signed: true })}`}
            height={260}
            option={waterfallOption}
            isEmpty={detail.greek_attribution.length === 0}
            csvFilename={`${activeRun.id}_${detail.trade.position_id}_waterfall.csv`}
            csvRows={detail.greek_attribution.map((g) => ({
              component: g.component,
              label: g.label,
              value_inr: Number(g.value_inr.toFixed(2)),
            }))}
          />

          <section className="panel" aria-label="Itemized cost table per fill">
            <div className="panel-header">
              <h2 className="panel-title">Itemized Cost Breakdown per Fill</h2>
              <span className="pill tabular">{detail.legs_and_hedges.length} fills</span>
            </div>
            {detail.legs_and_hedges.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No itemized fill cost rows found in cost_breakdown.parquet for this trade.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table" data-testid="inspector-costs-table">
                  <thead>
                    <tr>
                      <th>Fill / Tag</th>
                      <th>Fill Date</th>
                      <th>Contract</th>
                      <th>Schedule</th>
                      <th className="num">Brokerage</th>
                      <th className="num">STT</th>
                      <th className="num">Exchange</th>
                      <th className="num">SEBI</th>
                      <th className="num">Stamp</th>
                      <th className="num">GST</th>
                      <th className="num">Slippage</th>
                      <th className="num">Total Cost</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.legs_and_hedges.map((l) => (
                      <tr key={l.fill_id}>
                        <td className="tabular">
                          {l.fill_id} {l.trade_tag ? <span className="text-muted">({l.trade_tag})</span> : null}
                        </td>
                        <td className="tabular">{l.fill_date}</td>
                        <td className="tabular">
                          {l.side} {l.contract_symbol}
                        </td>
                        <td className="tabular">
                          {l.cost_schedule_version ?? "—"}{" "}
                          {l.is_placeholder_schedule && (
                            <span className="pill pill-warn">placeholder</span>
                          )}
                        </td>
                        <td className="num">{formatInr(l.brokerage_inr)}</td>
                        <td className="num">{formatInr(l.stt_inr)}</td>
                        <td className="num">{formatInr(l.exchange_txn_inr)}</td>
                        <td className="num">{formatInr(l.sebi_turnover_inr)}</td>
                        <td className="num">{formatInr(l.stamp_duty_inr)}</td>
                        <td className="num">{formatInr(l.gst_inr)}</td>
                        <td className="num">{formatInr(l.slippage_inr)}</td>
                        <td className="num">{formatInr(l.total_cost_with_slippage_inr)}</td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr className="totals-row">
                      <td colSpan={4}>Totals (sum across fills)</td>
                      <td className="num">{formatInr(costSumCheck.brokerage_inr)}</td>
                      <td className="num">{formatInr(costSumCheck.stt_inr)}</td>
                      <td className="num">{formatInr(costSumCheck.exchange_txn_inr)}</td>
                      <td className="num">{formatInr(costSumCheck.sebi_turnover_inr)}</td>
                      <td className="num">{formatInr(costSumCheck.stamp_duty_inr)}</td>
                      <td className="num">{formatInr(costSumCheck.gst_inr)}</td>
                      <td className="num">{formatInr(costSumCheck.slippage_inr)}</td>
                      <td className="num" data-testid="inspector-total-cost">
                        {formatInr(costSumCheck.total_cost_with_slippage_inr)}
                      </td>
                    </tr>
                  </tfoot>
                </table>
              </div>
            )}
          </section>

          <section className="panel" aria-label="Fills reference vs execution table">
            <div className="panel-header">
              <h2 className="panel-title">Fills: Signal vs Execution &amp; Quote Source</h2>
              <span className="text-muted" style={{ fontSize: 11 }}>
                Quote source derived from execution_channel and slippage_inr
              </span>
            </div>
            {detail.legs_and_hedges.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No fill rows available for this trade.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Fill ID</th>
                      <th>Signal Date</th>
                      <th>Fill Date</th>
                      <th>Side / Symbol</th>
                      <th className="num">Lots × Size</th>
                      <th className="num">Ref Price</th>
                      <th className="num">Fill Price</th>
                      <th className="num">Slippage INR</th>
                      <th>Quote Source</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.legs_and_hedges.map((l) => (
                      <tr key={`f-${l.fill_id}`}>
                        <td className="tabular">{l.fill_id}</td>
                        <td className="tabular">{l.signal_date}</td>
                        <td className="tabular">{l.fill_date}</td>
                        <td className="tabular">
                          {l.side} {l.contract_symbol}
                        </td>
                        <td className="num">
                          {l.quantity_lots} × {l.lot_size}
                        </td>
                        <td className="num">{l.reference_price.toFixed(2)}</td>
                        <td className="num">{l.effective_fill_price.toFixed(2)}</td>
                        <td className="num">{formatInr(l.slippage_inr)}</td>
                        <td className="tabular">{deriveQuoteSourceLabel(l)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}

      <div style={{ marginTop: 14 }}>
        <TradesTable
          trades={trades}
          totalRunTrades={summary?.sample_size?.num_trades ?? trades.length}
          selectedTradeId={activeTradeId}
          onSelectTrade={(id) => setTradeId(id)}
          title="All Run Trades"
          csvFilename={`${activeRun.id}_trades.csv`}
        />
      </div>
    </div>
  );
}
