import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import type { PeriodTag } from "../api/types";
import type { PaletteMode } from "../store/urlState";
import type { ShadedBand, StrategyMarker } from "../utils/strategyCharts";
import { ErrorBoundary } from "./ErrorBoundary";

export interface ChartSeriesSpec {
  id: string;
  label: string;
  color: string;
  lineWidth?: 1 | 2 | 3 | 4;
  lineStyle?: "solid" | "dashed" | "dotted";
  data: { time: string; value: number }[];
  formatValue: (value: number) => string;
}

export interface CandlestickPoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
}

export interface HorizontalRefLine {
  value: number;
  color: string;
  label: string;
  dashed?: boolean;
}

export interface PeriodSegment {
  startDate: string;
  endDate: string;
  tag: PeriodTag | "out_of_sample";
}

export interface ZoomCommand {
  action: "in" | "out" | "reset" | "date";
  seq: number;
  targetDate?: string;
}

export interface ChartFrameProps {
  title: string;
  subtitle?: string;
  height?: number;
  series: ChartSeriesSpec[];
  candlesticks?: CandlestickPoint[];
  markers?: StrategyMarker[];
  onMarkerClick?: (marker: StrategyMarker) => void;
  horizontalLines?: HorizontalRefLine[];
  periodSegments?: PeriodSegment[];
  customShadeBands?: ShadedBand[];
  palette: PaletteMode;
  csvFilename: string;
  csvRows: Record<string, string | number | boolean | null | undefined>[];
  syncDate?: string | null;
  onSyncDateChange?: (date: string | null) => void;
  visibleRange?: { from: string; to: string } | null;
  onVisibleRangeChange?: (range: { from: string; to: string } | null) => void;
  zoomCommand?: ZoomCommand | null;
  formatAxisValue?: (value: number) => string;
  emptyMessage?: string;
  renderExtraTooltip?: (activeDate: string) => ReactNode;
  selectedTradeId?: string | null;
}

function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) {
    return "";
  }
  const str = String(value);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function downloadTextFile(filename: string, text: string, mime: string): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function readCssVar(name: string, fallback: string): string {
  if (typeof window === "undefined") {
    return fallback;
  }
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

function timeToIso(time: Time | undefined): string | null {
  if (!time) {
    return null;
  }
  if (typeof time === "string") {
    return time;
  }
  if (typeof time === "object" && "year" in time) {
    return `${time.year}-${String(time.month).padStart(2, "0")}-${String(time.day).padStart(2, "0")}`;
  }
  return null;
}

const SHADE_VAR_BY_TAG: Record<PeriodSegment["tag"], string> = {
  in_sample: "--shade-in-sample",
  out_of_sample: "--shade-oos",
  holdout: "--shade-holdout",
  paper: "--shade-paper",
};

const TAG_LABELS: Record<PeriodSegment["tag"], string> = {
  in_sample: "In-sample",
  out_of_sample: "Out-of-sample",
  holdout: "Holdout",
  paper: "Paper",
};

interface ShadeBandPx {
  key: string;
  left: number;
  width: number;
  color: string;
}

/**
 * Reusable Lightweight Charts wrapper supporting lines, candlesticks, markers,
 * trade/fold shading, horizontal threshold lines, synced crosshair/zoom, and CSV/PNG export.
 * Plots every point strictly at its own date without shifting.
 */
export function ChartFrame({
  title,
  subtitle,
  height = 240,
  series,
  candlesticks,
  markers = [],
  onMarkerClick,
  horizontalLines = [],
  periodSegments = [],
  customShadeBands = [],
  palette,
  csvFilename,
  csvRows,
  syncDate = null,
  onSyncDateChange,
  visibleRange = null,
  onVisibleRangeChange,
  zoomCommand = null,
  formatAxisValue,
  emptyMessage = "No chart data available for the selected range.",
  renderExtraTooltip,
  selectedTradeId = null,
}: ChartFrameProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const primarySeriesRef = useRef<ISeriesApi<"Line"> | ISeriesApi<"Candlestick"> | null>(null);
  const seriesLookupRef = useRef<Map<string, Map<string, number>>>(new Map());
  const applyingSyncRef = useRef(false);
  const applyingRangeRef = useRef(false);
  const lastZoomSeqRef = useRef<number>(-1);

  const [hoveredDate, setHoveredDate] = useState<string | null>(null);
  const [shadeBands, setShadeBands] = useState<ShadeBandPx[]>([]);

  const hasCandles = Boolean(candlesticks && candlesticks.length > 0);
  const hasData = useMemo(
    () => hasCandles || series.some((s) => s.data.length > 0),
    [hasCandles, series],
  );
  const primaryLine = series[0];

  const markersByDate = useMemo(() => {
    const map = new Map<string, StrategyMarker[]>();
    for (const m of markers) {
      const list = map.get(m.time) ?? [];
      list.push(m);
      map.set(m.time, list);
    }
    return map;
  }, [markers]);

  const combinedLegendLabels = useMemo(() => {
    const seen = new Map<string, string>();
    for (const seg of periodSegments) {
      seen.set(TAG_LABELS[seg.tag], `var(${SHADE_VAR_BY_TAG[seg.tag]})`);
    }
    for (const b of customShadeBands) {
      if (!seen.has(b.label)) {
        seen.set(b.label, b.color);
      }
    }
    return Array.from(seen.entries());
  }, [periodSegments, customShadeBands]);

  const recomputeShades = useCallback((): void => {
    const chart = chartRef.current;
    const host = hostRef.current;
    if (!chart || !host) {
      setShadeBands([]);
      return;
    }
    const maxW = host.clientWidth;
    const ts = chart.timeScale();
    const nextBands: ShadeBandPx[] = [];

    const pushBand = (key: string, startDate: string, endDate: string, color: string) => {
      const x1 = ts.timeToCoordinate(startDate as Time);
      const x2 = ts.timeToCoordinate(endDate as Time);
      if (x1 === null && x2 === null) {
        return;
      }
      const left = Math.max(0, Math.min(x1 ?? 0, x2 ?? maxW));
      const right = Math.min(maxW, Math.max(x1 ?? maxW, x2 ?? 0));
      const width = Math.max(2, right - left);
      if (width > 0 && right > 0 && left < maxW) {
        nextBands.push({ key, left, width, color });
      }
    };

    for (const seg of periodSegments) {
      pushBand(
        `${seg.tag}-${seg.startDate}-${seg.endDate}`,
        seg.startDate,
        seg.endDate,
        `var(${SHADE_VAR_BY_TAG[seg.tag]})`,
      );
    }
    for (const cb of customShadeBands) {
      pushBand(cb.key, cb.startDate, cb.endDate, cb.color);
    }
    setShadeBands(nextBands);
  }, [periodSegments, customShadeBands]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !hasData) {
      return;
    }

    const bgPanel = readCssVar("--bg-panel", "#17191d");
    const textMuted = readCssVar("--text-muted", "#8a919b");
    const borderHair = readCssVar("--border-hairline", "#262a32");
    const borderStrong = readCssVar("--border-strong", "#373c46");
    const gainColor = readCssVar("--gain", "#35b887");
    const lossColor = readCssVar("--loss", "#e0636a");

    const chart = createChart(host, {
      width: Math.max(host.clientWidth, 300),
      height,
      layout: {
        background: { type: ColorType.Solid, color: bgPanel },
        textColor: textMuted,
        fontFamily: "JetBrains Mono, ui-monospace, Consolas, monospace",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: borderHair },
        horzLines: { color: borderHair },
      },
      rightPriceScale: { borderColor: borderStrong },
      timeScale: { borderColor: borderStrong, timeVisible: false },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: borderStrong, width: 1, style: LineStyle.Dashed },
        horzLine: { color: borderStrong, width: 1, style: LineStyle.Dashed },
      },
      localization: formatAxisValue ? { priceFormatter: formatAxisValue } : {},
    });

    chartRef.current = chart;
    const lookup = new Map<string, Map<string, number>>();
    let primary: ISeriesApi<"Line"> | ISeriesApi<"Candlestick"> | null = null;

    if (candlesticks && candlesticks.length > 0) {
      const candleApi = chart.addCandlestickSeries({
        upColor: gainColor,
        downColor: lossColor,
        borderUpColor: gainColor,
        borderDownColor: lossColor,
        wickUpColor: gainColor,
        wickDownColor: lossColor,
      });
      candleApi.setData(candlesticks);
      primary = candleApi;
      const cMap = new Map<string, number>();
      for (const c of candlesticks) {
        cMap.set(c.time, c.close);
      }
      lookup.set("spot_ohlc", cMap);
    }

    for (const spec of series) {
      const lineStyle =
        spec.lineStyle === "dashed"
          ? LineStyle.Dashed
          : spec.lineStyle === "dotted"
            ? LineStyle.Dotted
            : LineStyle.Solid;
      const lineApi = chart.addLineSeries({
        color: spec.color,
        lineWidth: spec.lineWidth ?? 2,
        lineStyle,
        priceLineVisible: false,
        lastValueVisible: true,
        title: spec.label,
      });
      lineApi.setData(spec.data);
      if (!primary) {
        primary = lineApi;
      }
      const map = new Map<string, number>();
      for (const pt of spec.data) {
        map.set(pt.time, pt.value);
      }
      lookup.set(spec.id, map);
    }

    if (primary) {
      for (const hl of horizontalLines) {
        primary.createPriceLine({
          price: hl.value,
          color: hl.color,
          lineWidth: 1,
          lineStyle: hl.dashed === false ? LineStyle.Solid : LineStyle.Dashed,
          axisLabelVisible: true,
          title: hl.label,
        });
      }
      if (markers.length > 0) {
        const lwMarkers: SeriesMarker<Time>[] = markers.map((m) => ({
          time: m.time as Time,
          position: m.position,
          shape: m.shape,
          color: m.color,
          text: m.text,
          size: m.size,
        }));
        primary.setMarkers(lwMarkers);
      }
    }

    primarySeriesRef.current = primary;
    seriesLookupRef.current = lookup;

    if (visibleRange) {
      applyingRangeRef.current = true;
      try {
        chart.timeScale().setVisibleRange({
          from: visibleRange.from as Time,
          to: visibleRange.to as Time,
        });
      } catch {
        chart.timeScale().fitContent();
      } finally {
        applyingRangeRef.current = false;
      }
    } else {
      chart.timeScale().fitContent();
    }
    recomputeShades();

    const handleMove = (param: MouseEventParams<Time>): void => {
      if (applyingSyncRef.current) {
        return;
      }
      const iso = timeToIso(param.time);
      setHoveredDate(iso);
      onSyncDateChange?.(iso);
    };

    const handleClick = (param: MouseEventParams<Time>): void => {
      if (!onMarkerClick) {
        return;
      }
      const iso = timeToIso(param.time);
      if (!iso) {
        return;
      }
      const atDate = markersByDate.get(iso);
      if (atDate && atDate[0]) {
        onMarkerClick(atDate[0]);
      }
    };

    const handleRange = (): void => {
      recomputeShades();
      if (applyingRangeRef.current || !onVisibleRangeChange) {
        return;
      }
      const vr = chart.timeScale().getVisibleRange();
      const fromIso = timeToIso(vr?.from);
      const toIso = timeToIso(vr?.to);
      if (fromIso && toIso) {
        onVisibleRangeChange({ from: fromIso, to: toIso });
      }
    };

    chart.subscribeCrosshairMove(handleMove);
    chart.subscribeClick(handleClick);
    chart.timeScale().subscribeVisibleTimeRangeChange(handleRange);

    const observer = new ResizeObserver(() => {
      if (!hostRef.current || !chartRef.current) {
        return;
      }
      chartRef.current.applyOptions({ width: Math.max(hostRef.current.clientWidth, 240) });
      recomputeShades();
    });
    observer.observe(host);

    return () => {
      observer.disconnect();
      chart.unsubscribeCrosshairMove(handleMove);
      chart.unsubscribeClick(handleClick);
      chart.timeScale().unsubscribeVisibleTimeRangeChange(handleRange);
      chart.remove();
      chartRef.current = null;
      primarySeriesRef.current = null;
      seriesLookupRef.current.clear();
    };
  }, [
    series,
    candlesticks,
    markers,
    horizontalLines,
    height,
    palette,
    hasData,
    formatAxisValue,
    onSyncDateChange,
    onMarkerClick,
    onVisibleRangeChange,
    recomputeShades,
    markersByDate,
    visibleRange,
  ]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !zoomCommand || zoomCommand.seq === lastZoomSeqRef.current) {
      return;
    }
    lastZoomSeqRef.current = zoomCommand.seq;
    const ts = chart.timeScale();
    if (zoomCommand.action === "reset") {
      ts.fitContent();
      recomputeShades();
      return;
    }
    const logical = ts.getVisibleLogicalRange();
    if (!logical) {
      return;
    }
    const span = logical.to - logical.from;
    const center = (logical.from + logical.to) * 0.5;
    if (zoomCommand.action === "in") {
      const nextSpan = Math.max(5, span * 0.65);
      ts.setVisibleLogicalRange({ from: center - nextSpan * 0.5, to: center + nextSpan * 0.5 });
    } else if (zoomCommand.action === "out") {
      const nextSpan = span * 1.45;
      ts.setVisibleLogicalRange({ from: center - nextSpan * 0.5, to: center + nextSpan * 0.5 });
    } else if (zoomCommand.action === "date" && zoomCommand.targetDate) {
      const targetMs = Date.parse(`${zoomCommand.targetDate}T00:00:00Z`);
      if (Number.isFinite(targetMs)) {
        const fromIso = new Date(targetMs - 20 * 86_400_000).toISOString().slice(0, 10);
        const toIso = new Date(targetMs + 20 * 86_400_000).toISOString().slice(0, 10);
        try {
          ts.setVisibleRange({ from: fromIso as Time, to: toIso as Time });
        } catch {
          ts.fitContent();
        }
      }
    }
    recomputeShades();
  }, [zoomCommand, recomputeShades]);

  useEffect(() => {
    const chart = chartRef.current;
    const primary = primarySeriesRef.current;
    if (!chart || !primary) {
      return;
    }
    const lookupKey = hasCandles ? "spot_ohlc" : primaryLine?.id;
    const primaryMap = lookupKey ? seriesLookupRef.current.get(lookupKey) : undefined;
    if (!primaryMap || syncDate === hoveredDate) {
      return;
    }
    applyingSyncRef.current = true;
    try {
      if (syncDate && primaryMap.has(syncDate)) {
        const yVal = primaryMap.get(syncDate);
        if (yVal !== undefined) {
          chart.setCrosshairPosition(yVal, syncDate as Time, primary);
        }
      } else if (syncDate === null) {
        chart.clearCrosshairPosition();
      }
    } finally {
      applyingSyncRef.current = false;
    }
  }, [syncDate, hoveredDate, primaryLine, hasCandles]);

  const activeDate = hoveredDate ?? syncDate;
  const activeMarkers = activeDate ? (markersByDate.get(activeDate) ?? []) : [];
  const activePeriodTag = useMemo(() => {
    if (!activeDate) {
      return null;
    }
    const match = periodSegments.find((s) => activeDate >= s.startDate && activeDate <= s.endDate);
    return match ? TAG_LABELS[match.tag] : null;
  }, [activeDate, periodSegments]);

  const handleExportCsv = (): void => {
    if (csvRows.length === 0) {
      return;
    }
    const first = csvRows[0];
    if (!first) {
      return;
    }
    const headers = Object.keys(first);
    const lines = [
      headers.map(escapeCsvCell).join(","),
      ...csvRows.map((row) => headers.map((h) => escapeCsvCell(row[h])).join(",")),
    ];
    downloadTextFile(csvFilename, lines.join("\n"), "text/csv;charset=utf-8");
  };

  const handleExportPng = (): void => {
    const chart = chartRef.current;
    if (!chart) {
      return;
    }
    const canvas = chart.takeScreenshot();
    const link = document.createElement("a");
    link.href = canvas.toDataURL("image/png");
    link.download = `${csvFilename.replace(/\.csv$/i, "")}.png`;
    link.click();
  };

  const entryExitQuickMarkers = useMemo(
    () => markers.filter((m) => m.kind !== "hedge").slice(0, 60),
    [markers],
  );

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-header">
        <div>
          <h2 className="panel-title">{title}</h2>
          {subtitle && (
            <div className="text-muted" style={{ fontSize: 11 }}>
              {subtitle}
            </div>
          )}
        </div>
        <div className="panel-actions">
          <button
            type="button"
            className="btn"
            onClick={handleExportCsv}
            disabled={csvRows.length === 0}
          >
            Export CSV
          </button>
          <button type="button" className="btn" onClick={handleExportPng} disabled={!hasData}>
            Export PNG
          </button>
        </div>
      </div>

      {combinedLegendLabels.length > 0 && (
        <div className="chart-legend">
          {combinedLegendLabels.map(([lbl, col]) => (
            <span key={lbl}>
              <span
                className="legend-swatch"
                style={{ background: col, border: "1px solid var(--border-strong)" }}
              />
              {lbl}
            </span>
          ))}
        </div>
      )}

      {!hasData ? (
        <div className="empty-state" style={{ margin: 12 }}>
          {emptyMessage}
        </div>
      ) : (
        <>
          <ErrorBoundary scope="chart" title={title}>
            <div
              className="chart-body"
              style={{ height }}
              role="img"
              aria-label={`${title} chart showing ${series.map((s) => s.label).join(", ") || "price series"} across ${csvRows.length} rows`}
            >
              <div className="chart-shade-layer" aria-hidden="true">
                {shadeBands.map((band) => (
                  <div
                    key={band.key}
                    className="chart-shade-band"
                    style={{
                      left: band.left,
                      width: band.width,
                      background: band.color,
                    }}
                  />
                ))}
              </div>
              <div ref={hostRef} className="chart-canvas-host" />
            </div>
          </ErrorBoundary>

          <div
            className="chart-tooltip"
            data-testid={`tooltip-${title.toLowerCase().replace(/\s+/g, "-")}`}
          >
            {activeDate ? (
              <>
                <span>
                  Date: <strong>{activeDate}</strong>
                </span>
                {activePeriodTag && <span>Period: {activePeriodTag}</span>}
                {series.map((s) => {
                  const val = seriesLookupRef.current.get(s.id)?.get(activeDate);
                  return (
                    <span key={s.id} style={{ color: s.color }}>
                      {s.label}: {val !== undefined ? s.formatValue(val) : "—"}
                    </span>
                  );
                })}
                {activeMarkers.map((m) => (
                  <span key={m.id} style={{ color: m.color }}>
                    [{m.tradeTag ?? m.kind}] sig={m.signalDate} fill={m.fillDate}
                    {m.fillPrice !== null ? ` px=${m.fillPrice.toFixed(2)}` : ""}
                    {m.slippageInr !== null ? ` slip=₹${Math.round(m.slippageInr)}` : ""}
                    {m.totalChargesInr !== null ? ` chg=₹${Math.round(m.totalChargesInr)}` : ""}
                  </span>
                ))}
                {renderExtraTooltip?.(activeDate)}
              </>
            ) : (
              <span className="text-muted">Hover chart to inspect exact values and period.</span>
            )}
          </div>

          {onMarkerClick && entryExitQuickMarkers.length > 0 && (
            <div className="marker-strip" aria-label="Trade marker selector">
              {entryExitQuickMarkers.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  data-testid={`marker-btn-${m.id}`}
                  className={`marker-chip ${selectedTradeId === m.tradeId ? "active" : ""}`}
                  onClick={() => onMarkerClick(m)}
                  title={`${m.tradeId} | sig=${m.signalDate} fill=${m.fillDate}`}
                >
                  <span className="marker-dot" style={{ background: m.color }} />
                  <span>
                    {m.kind === "entry" ? "E" : "X"} {m.tradeId} ({m.fillDate})
                  </span>
                </button>
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}
