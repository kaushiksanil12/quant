import { useCallback, useEffect, useMemo, useState } from "react";
import {
  useRunEquityQuery,
  useRunFeaturesQuery,
  useRunFillsQuery,
  useRunForecastsQuery,
  useRunSummaryQuery,
  useRunTradesQuery,
} from "../api/hooks";
import type { RunListItem, TradeSummaryRow } from "../api/types";
import {
  ChartFrame,
  type CandlestickPoint,
  type ChartSeriesSpec,
  type ZoomCommand,
} from "../components/ChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import { formatInr, formatPct, formatRatio } from "../utils/format";
import {
  alignForecastsAtMadeDate,
  buildSignalsVsFillsRows,
  buildTradeBands,
  buildTradeMarkers,
  computeCalendarDteSeries,
  getExitReasonColor,
  type StrategyMarker,
} from "../utils/strategyCharts";

export interface StrategyPageProps {
  activeRun: RunListItem;
}

const FEATURE_COLS = [
  "atm_iv",
  "cm_30d_atm_iv",
  "iv_rank",
  "iv_percentile",
  "rv_5d",
  "rv_21d",
  "iv_rv_spread",
];

function num(row: Record<string, string | number | boolean | null>, key: string): number | null {
  const val = row[key];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

export function StrategyPage({ activeRun }: StrategyPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);
  const zoomFrom = useDashboardStore((s) => s.zoomFrom);
  const zoomTo = useDashboardStore((s) => s.zoomTo);
  const setZoomRange = useDashboardStore((s) => s.setZoomRange);
  const openTradePlaceholder = useDashboardStore((s) => s.openTradePlaceholder);

  const [exitReasonFilter, setExitReasonFilter] = useState<string>("ALL");
  const [pnlFilter, setPnlFilter] = useState<"ALL" | "WIN" | "LOSS">("ALL");
  const [showHedges, setShowHedges] = useState<boolean>(true);
  const [showBands, setShowBands] = useState<boolean>(true);
  const [ivRankThreshold, setIvRankThreshold] = useState<number>(70);
  const [selectedTradeId, setSelectedTradeId] = useState<string | null>(null);
  const [selectedMarker, setSelectedMarker] = useState<StrategyMarker | null>(null);
  const [jumpTradeIdx, setJumpTradeIdx] = useState<string>("1");
  const [goToDateInput, setGoToDateInput] = useState<string>("");
  const [syncDate, setSyncDate] = useState<string | null>(null);
  const [zoomCmd, setZoomCmd] = useState<ZoomCommand | null>(null);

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
  const tradesQ = useRunTradesQuery(activeRun.id, dateFilter, 1000);
  const fillsQ = useRunFillsQuery(
    activeRun.id,
    dateFilter,
    activeRun.equity_curve_matches_trade_log,
    2000,
  );
  const featuresQ = useRunFeaturesQuery(activeRun.id, dateFilter, FEATURE_COLS);
  const forecastsQ = useRunForecastsQuery(activeRun.id, dateFilter);

  const allTrades = useMemo(() => tradesQ.data?.trades ?? [], [tradesQ.data?.trades]);
  const exitReasons = useMemo(
    () =>
      Array.from(
        new Set(allTrades.map((t) => t.exit_reason).filter((x): x is string => Boolean(x))),
      ).sort(),
    [allTrades],
  );

  const filteredTrades = useMemo(() => {
    return allTrades.filter((t) => {
      if (exitReasonFilter !== "ALL" && t.exit_reason !== exitReasonFilter) {
        return false;
      }
      if (pnlFilter === "WIN" && (t.net_pnl_inr ?? 0) <= 0) {
        return false;
      }
      if (pnlFilter === "LOSS" && (t.net_pnl_inr ?? 0) > 0) {
        return false;
      }
      return true;
    });
  }, [allTrades, exitReasonFilter, pnlFilter]);

  const equityPoints = useMemo(() => equityQ.data?.points ?? [], [equityQ.data?.points]);
  const fills = useMemo(() => fillsQ.data?.fills ?? [], [fillsQ.data?.fills]);
  const featureRows = useMemo(() => featuresQ.data?.rows ?? [], [featuresQ.data?.rows]);
  const forecastPoints = useMemo(() => forecastsQ.data?.points ?? [], [forecastsQ.data?.points]);

  const markers = useMemo(
    () =>
      buildTradeMarkers({
        trades: filteredTrades,
        fills: activeRun.equity_curve_matches_trade_log ? fills : [],
        showHedges: showHedges && activeRun.equity_curve_matches_trade_log,
        palette,
      }),
    [filteredTrades, fills, showHedges, palette, activeRun.equity_curve_matches_trade_log],
  );

  const tradeBands = useMemo(
    () => (showBands ? buildTradeBands(filteredTrades, palette) : []),
    [filteredTrades, showBands, palette],
  );

  const spotCandles: CandlestickPoint[] | undefined = useMemo(() => {
    if (
      featureRows.length === 0 ||
      !featuresQ.data?.available_columns.includes("open") ||
      !featuresQ.data?.available_columns.includes("high") ||
      !featuresQ.data?.available_columns.includes("low") ||
      !featuresQ.data?.available_columns.includes("close")
    ) {
      return undefined;
    }
    const out: CandlestickPoint[] = [];
    for (const r of featureRows) {
      const dt = typeof r.trade_date === "string" ? r.trade_date : null;
      const o = num(r, "open");
      const h = num(r, "high");
      const l = num(r, "low");
      const c = num(r, "close");
      if (dt && o !== null && h !== null && l !== null && c !== null) {
        out.push({ time: dt, open: o, high: h, low: l, close: c });
      }
    }
    return out.length > 0 ? out : undefined;
  }, [featureRows, featuresQ.data?.available_columns]);

  const spotSeries: ChartSeriesSpec[] = useMemo(() => {
    if (spotCandles) {
      return [];
    }
    return [
      {
        id: "spot_line",
        label: "Nifty spot",
        color: "#e4eaf2",
        lineWidth: 2,
        data: equityPoints
          .filter((p) => p.underlying_spot !== null)
          .map((p) => ({ time: p.trade_date, value: p.underlying_spot as number })),
        formatValue: (v) => v.toFixed(1),
      },
    ];
  }, [spotCandles, equityPoints]);

  const volSubSeries: ChartSeriesSpec[] = useMemo(() => {
    const madeForecasts = alignForecastsAtMadeDate(forecastPoints);
    const out: ChartSeriesSpec[] = [];
    const atm = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "atm_iv") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));
    const cm30 = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "cm_30d_atm_iv") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));
    const rv5 = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "rv_5d") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));
    const rv21 = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "rv_21d") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));

    if (atm.length > 0) {
      out.push({
        id: "atm_iv",
        label: "ATM IV (%)",
        color: "#5b9cf5",
        lineWidth: 2,
        data: atm,
        formatValue: (v) => formatPct(v, { decimals: 2 }),
      });
    }
    if (cm30.length > 0) {
      out.push({
        id: "cm_30d",
        label: "CM 30D IV (%)",
        color: "#2cb5b0",
        lineWidth: 1,
        lineStyle: "dashed",
        data: cm30,
        formatValue: (v) => formatPct(v, { decimals: 2 }),
      });
    }
    if (rv5.length > 0) {
      out.push({
        id: "rv_5d",
        label: "RV 5d (%)",
        color: "#94a3b8",
        lineWidth: 1,
        data: rv5,
        formatValue: (v) => formatPct(v, { decimals: 2 }),
      });
    }
    if (rv21.length > 0) {
      out.push({
        id: "rv_21d",
        label: "RV 21d (%)",
        color: "#e08d38",
        lineWidth: 1,
        data: rv21,
        formatValue: (v) => formatPct(v, { decimals: 2 }),
      });
    }
    if (madeForecasts.length > 0) {
      out.push({
        id: "har_fc",
        label: "HAR-RV fcst (date MADE)",
        color: "#c4a0f5",
        lineWidth: 2,
        data: madeForecasts.map((f) => ({ time: f.time, value: f.value * 100 })),
        formatValue: (v) => formatPct(v, { decimals: 2 }),
      });
    }
    return out;
  }, [featureRows, forecastPoints]);

  const ivrSeries: ChartSeriesSpec[] = useMemo(() => {
    const ivr = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "iv_rank") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v }));
    const ivp = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "iv_percentile") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v }));
    const out: ChartSeriesSpec[] = [];
    if (ivr.length > 0) {
      out.push({
        id: "iv_rank",
        label: "IV Rank",
        color: "#5b9cf5",
        lineWidth: 2,
        data: ivr,
        formatValue: (v) => v.toFixed(1),
      });
    }
    if (ivp.length > 0) {
      out.push({
        id: "iv_pct",
        label: "IV Percentile",
        color: "#2cb5b0",
        lineWidth: 1,
        lineStyle: "dashed",
        data: ivp,
        formatValue: (v) => v.toFixed(1),
      });
    }
    return out;
  }, [featureRows]);

  const positionStateSeries: ChartSeriesSpec[] = useMemo(() => {
    const netDelta = equityPoints
      .filter((p) => p.net_delta_lots !== null)
      .map((p) => ({ time: p.trade_date, value: p.net_delta_lots as number }));
    const marginUtil = equityPoints
      .filter((p) => p.margin_utilization_pct !== null)
      .map((p) => ({ time: p.trade_date, value: p.margin_utilization_pct as number }));
    const dte = computeCalendarDteSeries(equityPoints, allTrades);
    const out: ChartSeriesSpec[] = [];
    if (marginUtil.length > 0) {
      out.push({
        id: "margin_util",
        label: "Margin util (%)",
        color: "#e08d38",
        lineWidth: 2,
        data: marginUtil,
        formatValue: (v) => formatPct(v, { decimals: 1 }),
      });
    }
    if (netDelta.length > 0) {
      out.push({
        id: "net_delta",
        label: "Net delta (lots)",
        color: "#5b9cf5",
        lineWidth: 1,
        data: netDelta,
        formatValue: (v) => formatRatio(v, 2),
      });
    }
    if (dte.length > 0) {
      out.push({
        id: "dte",
        label: "Cal DTE (d)",
        color: "#2cb5b0",
        lineWidth: 1,
        lineStyle: "dotted",
        data: dte,
        formatValue: (v) => `${Math.round(v)}d`,
      });
    }
    return out;
  }, [equityPoints, allTrades]);

  const signalsRows = useMemo(
    () => buildSignalsVsFillsRows(equityPoints, filteredTrades),
    [equityPoints, filteredTrades],
  );

  const selectedTrade: TradeSummaryRow | null = useMemo(
    () => filteredTrades.find((t) => t.position_id === selectedTradeId) ?? null,
    [filteredTrades, selectedTradeId],
  );

  const handleMarkerClick = useCallback((m: StrategyMarker) => {
    setSelectedTradeId(m.tradeId);
    setSelectedMarker(m);
  }, []);

  const stepTrade = useCallback(
    (delta: number) => {
      if (filteredTrades.length === 0) return;
      const currIdx = filteredTrades.findIndex((t) => t.position_id === selectedTradeId);
      const nextIdx =
        currIdx === -1
          ? 0
          : (currIdx + delta + filteredTrades.length) % filteredTrades.length;
      const target = filteredTrades[nextIdx];
      if (!target) return;
      setSelectedTradeId(target.position_id);
      setJumpTradeIdx(String(nextIdx + 1));
      setSelectedMarker(markers.find((m) => m.tradeId === target.position_id) ?? null);
      setZoomCmd((prev) => ({
        action: "date",
        targetDate: target.entry_date,
        seq: (prev?.seq ?? 0) + 1,
      }));
    },
    [filteredTrades, selectedTradeId, markers],
  );

  const triggerZoom = useCallback((action: "in" | "out" | "reset") => {
    setZoomCmd((prev) => ({ action, seq: (prev?.seq ?? 0) + 1 }));
    if (action === "reset") {
      setZoomRange(null, null);
    }
  }, [setZoomRange]);

  const handleGoToDate = useCallback(() => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(goToDateInput.trim())) return;
    setZoomCmd((prev) => ({
      action: "date",
      targetDate: goToDateInput.trim(),
      seq: (prev?.seq ?? 0) + 1,
    }));
  }, [goToDateInput]);

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepTrade(1);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepTrade(-1);
      } else if (ev.key === "+" || ev.key === "=") {
        ev.preventDefault();
        triggerZoom("in");
      } else if (ev.key === "-") {
        ev.preventDefault();
        triggerZoom("out");
      } else if (ev.key.toLowerCase() === "g") {
        ev.preventDefault();
        const input = document.getElementById("strategy-goto-date") as HTMLInputElement | null;
        input?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [stepTrade, triggerZoom]);

  const handleVisibleRangeChange = useCallback(
    (range: { from: string; to: string } | null) => {
      if (range && (range.from !== zoomFrom || range.to !== zoomTo)) {
        setZoomRange(range.from, range.to);
      }
    },
    [zoomFrom, zoomTo, setZoomRange],
  );

  const visibleRangeObj = useMemo(
    () => (zoomFrom && zoomTo ? { from: zoomFrom, to: zoomTo } : null),
    [zoomFrom, zoomTo],
  );

  return (
    <div data-testid="strategy-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Strategy chart — {activeRun.name}</h1>
          <div className="text-muted" style={{ fontSize: 11 }}>
            Markers placed strictly at fill date (t+1 for EOD backtests), never signal date.
            VOLATILITY thresholds below are IN-SAMPLE configurable display references.
          </div>
        </div>
        <div className="page-meta">
          <span>
            {filteredTrades.length} / {allTrades.length} trades shown
          </span>
          <span>Shortcuts: ←/→ trade · +/- zoom · G go to date</span>
        </div>
      </div>

      {!activeRun.equity_curve_matches_trade_log && (
        <div className="notice-bar" role="alert">
          Spot curve belongs to the monthly baseline folder; bulk hedge markers are suppressed for
          this weekly trade log to avoid mismatched fill overlays.
        </div>
      )}

      {equityQ.isError && (
        <ErrorPanel
          title="Failed to load equity curve"
          error={equityQ.error}
          onRetry={() => void equityQ.refetch()}
        />
      )}

      <div className="filter-bar" role="region" aria-label="Strategy chart filters">
        <label className="control-group">
          <span className="control-label">Exit reason</span>
          <select
            aria-label="Filter by exit reason"
            className="select-input tabular"
            value={exitReasonFilter}
            onChange={(ev) => setExitReasonFilter(ev.target.value)}
          >
            <option value="ALL">All</option>
            {exitReasons.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </label>

        <label className="control-group">
          <span className="control-label">Outcome</span>
          <select
            aria-label="Filter winning or losing trades"
            className="select-input"
            value={pnlFilter}
            onChange={(ev) => setPnlFilter(ev.target.value as "ALL" | "WIN" | "LOSS")}
          >
            <option value="ALL">All trades</option>
            <option value="WIN">Winning only</option>
            <option value="LOSS">Losing only</option>
          </select>
        </label>

        <button
          type="button"
          className={`btn ${showHedges ? "btn-active" : ""}`}
          onClick={() => setShowHedges((v) => !v)}
        >
          Hedge fills
        </button>

        <button
          type="button"
          className={`btn ${showBands ? "btn-active" : ""}`}
          onClick={() => setShowBands((v) => !v)}
        >
          Trade bands
        </button>

        <label className="control-group">
          <span className="control-label">Jump trade #</span>
          <input
            aria-label="Jump to trade number"
            type="number"
            min={1}
            max={Math.max(1, filteredTrades.length)}
            className="num-input"
            value={jumpTradeIdx}
            onChange={(ev) => setJumpTradeIdx(ev.target.value)}
          />
          <button
            type="button"
            className="btn"
            onClick={() => {
              const idx = Math.max(0, Math.min(filteredTrades.length - 1, Number(jumpTradeIdx) - 1));
              const t = filteredTrades[idx];
              if (!t) return;
              setSelectedTradeId(t.position_id);
              setSelectedMarker(markers.find((m) => m.tradeId === t.position_id) ?? null);
              setZoomCmd((prev) => ({
                action: "date",
                targetDate: t.entry_date,
                seq: (prev?.seq ?? 0) + 1,
              }));
            }}
          >
            Go
          </button>
        </label>

        <label className="control-group">
          <span className="control-label">Date (G)</span>
          <input
            id="strategy-goto-date"
            type="date"
            className="select-input tabular"
            value={goToDateInput}
            onChange={(ev) => setGoToDateInput(ev.target.value)}
          />
          <button type="button" className="btn" onClick={handleGoToDate}>
            Jump
          </button>
        </label>

        <div className="control-group">
          <button type="button" className="btn" onClick={() => triggerZoom("in")}>
            +
          </button>
          <button type="button" className="btn" onClick={() => triggerZoom("out")}>
            -
          </button>
          <button type="button" className="btn" onClick={() => triggerZoom("reset")}>
            Reset zoom
          </button>
        </div>

        <label className="control-group">
          <span className="control-label">IVR threshold (IN-SAMPLE)</span>
          <input
            aria-label="IV Rank entry threshold"
            type="number"
            min={0}
            max={100}
            className="num-input"
            value={ivRankThreshold}
            onChange={(ev) => setIvRankThreshold(Number(ev.target.value))}
          />
        </label>
      </div>

      <div className={`strategy-layout ${selectedTrade ? "" : "no-drawer"}`}>
        <div className="chart-stack">
          <ChartFrame
            title="Nifty spot & trade markers"
            subtitle={`${spotCandles ? "OHLC candlesticks" : "Spot close line (no OHLC columns present)"} · ${markers.length} markers (${filteredTrades.length} trades)${equityQ.data?.downsampled ? " · downsampled" : ""}`}
            height={320}
            series={spotSeries}
            {...(spotCandles ? { candlesticks: spotCandles } : {})}
            markers={markers}
            onMarkerClick={handleMarkerClick}
            customShadeBands={tradeBands}
            palette={palette}
            csvFilename={`${activeRun.id}_strategy_spot.csv`}
            csvRows={equityPoints.map((p) => ({
              trade_date: p.trade_date,
              underlying_spot: p.underlying_spot,
              signal_action: p.signal_action,
              entry_skip_reason: p.entry_skip_reason,
              exit_reason: p.exit_reason,
            }))}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            visibleRange={visibleRangeObj}
            onVisibleRangeChange={handleVisibleRangeChange}
            zoomCommand={zoomCmd}
            selectedTradeId={selectedTradeId}
            emptyMessage="No spot series found for this run."
          />

          <ChartFrame
            title="Implied vs realized volatility & HAR-RV forecast"
            subtitle="VOLATILITY forecast plotted strictly at the date MADE (never shifted forward)"
            height={180}
            series={volSubSeries}
            palette={palette}
            csvFilename={`${activeRun.id}_strategy_vol_subpane.csv`}
            csvRows={featureRows}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            visibleRange={visibleRangeObj}
            onVisibleRangeChange={handleVisibleRangeChange}
            zoomCommand={zoomCmd}
            formatAxisValue={(v) => `${v.toFixed(1)}%`}
            emptyMessage={
              featuresQ.data?.available === false
                ? "Daily features Parquet not configured for this run; showing HAR-RV forecast when available."
                : "No volatility series available for the selected range."
            }
          />

          <ChartFrame
            title="IV Rank & IV percentile"
            subtitle={`Horizontal line: ${ivRankThreshold} entry threshold (baseline IN-SAMPLE reference)`}
            height={160}
            series={ivrSeries}
            horizontalLines={[
              {
                value: ivRankThreshold,
                color: "#e08d38",
                label: `Entry ${ivRankThreshold}`,
                dashed: true,
              },
            ]}
            palette={palette}
            csvFilename={`${activeRun.id}_strategy_ivr.csv`}
            csvRows={featureRows}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            visibleRange={visibleRangeObj}
            onVisibleRangeChange={handleVisibleRangeChange}
            zoomCommand={zoomCmd}
            formatAxisValue={(v) => v.toFixed(0)}
            emptyMessage="IV Rank / IV percentile require a materialized daily_features.parquet for this run."
          />

          <ChartFrame
            title="Position state: margin util, net delta & calendar DTE"
            subtitle="Calendar DTE derived from trade target_expiry minus trade_date when open"
            height={160}
            series={positionStateSeries}
            palette={palette}
            csvFilename={`${activeRun.id}_strategy_position_state.csv`}
            csvRows={equityPoints.map((p) => ({
              trade_date: p.trade_date,
              margin_utilization_pct: p.margin_utilization_pct,
              net_delta_lots: p.net_delta_lots,
              open_position_id: p.open_position_id,
            }))}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            visibleRange={visibleRangeObj}
            onVisibleRangeChange={handleVisibleRangeChange}
            zoomCommand={zoomCmd}
            emptyMessage="No position state series available."
          />
        </div>

        {selectedTrade && (
          <aside className="side-drawer" data-testid="trade-side-panel" aria-label="Selected trade summary">
            <div className="side-drawer-header">
              <strong className="tabular">{selectedTrade.position_id}</strong>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setSelectedTradeId(null);
                  setSelectedMarker(null);
                }}
              >
                Close
              </button>
            </div>
            <div className="kv-grid">
              <span className="kv-key">Structure</span>
              <span className="kv-val">{selectedTrade.structure_type}</span>
              <span className="kv-key">Signal date</span>
              <span className="kv-val">{selectedTrade.entry_signal_date}</span>
              <span className="kv-key">Entry fill (t+1)</span>
              <span className="kv-val">{selectedTrade.entry_date}</span>
              <span className="kv-key">Exit date</span>
              <span className="kv-val">{selectedTrade.exit_date ?? "Open"}</span>
              <span className="kv-key">Exit reason</span>
              <span
                className="kv-val"
                style={{ color: getExitReasonColor(selectedTrade.exit_reason, palette) }}
              >
                {selectedTrade.exit_reason ?? "—"}
              </span>
              <span className="kv-key">ATM strike</span>
              <span className="kv-val">
                {selectedTrade.atm_strike != null ? selectedTrade.atm_strike.toFixed(0) : "—"}
              </span>
              <span className="kv-key">Credit received</span>
              <span className="kv-val">
                {formatInr(
                  selectedTrade.initial_credit_exec_inr ?? selectedTrade.initial_credit_ref_inr,
                )}
              </span>
              <span className="kv-key">Slippage</span>
              <span className="kv-val">{formatInr(selectedTrade.slippage_inr)}</span>
              <span className="kv-key">Explicit charges</span>
              <span className="kv-val">{formatInr(selectedTrade.explicit_charges_inr)}</span>
              <span className="kv-key">Net PnL</span>
              <span
                className={`kv-val ${(selectedTrade.net_pnl_inr ?? 0) >= 0 ? "text-gain" : "text-loss"}`}
              >
                {formatInr(selectedTrade.net_pnl_inr, { signed: true })}
              </span>
            </div>

            {selectedMarker?.itemizedCharges && (
              <div style={{ marginBottom: 10, fontSize: 11 }} className="tabular text-muted">
                <div style={{ color: "var(--text-secondary)", marginBottom: 4 }}>
                  Marker fill charges ({selectedMarker.tradeTag})
                </div>
                <div>Brokerage: {formatInr(selectedMarker.itemizedCharges.brokerage, { decimals: 2 })}</div>
                <div>STT: {formatInr(selectedMarker.itemizedCharges.stt, { decimals: 2 })}</div>
                <div>Exchange: {formatInr(selectedMarker.itemizedCharges.exchangeTxn, { decimals: 2 })}</div>
                <div>SEBI: {formatInr(selectedMarker.itemizedCharges.sebi, { decimals: 2 })}</div>
                <div>Stamp: {formatInr(selectedMarker.itemizedCharges.stampDuty, { decimals: 2 })}</div>
                <div>GST: {formatInr(selectedMarker.itemizedCharges.gst, { decimals: 2 })}</div>
              </div>
            )}

            <button
              type="button"
              className="btn btn-active"
              style={{ width: "100%" }}
              onClick={() => openTradePlaceholder(selectedTrade.position_id)}
            >
              Open in Trade inspector (Pass D)
            </button>
          </aside>
        )}
      </div>

      <section className="panel" aria-label="Signals versus fills table" style={{ marginTop: 12 }}>
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Signals vs fills &amp; skipped days</h2>
            <div className="text-muted" style={{ fontSize: 11 }}>
              Every signal, skip reason, and exit day from equity_curve.parquet ({signalsRows.length} rows; showing latest 100)
            </div>
          </div>
        </div>
        {signalsRows.length === 0 ? (
          <div className="empty-state" style={{ margin: 12 }}>
            No signal or skip-reason rows found for this run.
          </div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Outcome</th>
                  <th>Signal action</th>
                  <th>Skip reason</th>
                  <th>Fill date</th>
                  <th>Position</th>
                  <th>Exit reason</th>
                  <th className="num">Net PnL</th>
                </tr>
              </thead>
              <tbody>
                {signalsRows.slice(-100).reverse().map((r) => (
                  <tr key={`${r.tradeDate}-${r.positionId ?? r.outcome}`}>
                    <td className="tabular">{r.tradeDate}</td>
                    <td>
                      <span className="pill">{r.outcome}</span>
                    </td>
                    <td>{r.signalAction ?? "—"}</td>
                    <td className="text-muted">{r.skipReason ?? "—"}</td>
                    <td className="tabular">{r.fillDate ?? "—"}</td>
                    <td className="tabular">{r.positionId ?? "—"}</td>
                    <td>{r.exitReason ?? "—"}</td>
                    <td className="num">
                      {r.netPnlInr !== null ? formatInr(r.netPnlInr, { signed: true }) : "—"}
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
