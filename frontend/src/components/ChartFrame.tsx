import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type Time,
} from "lightweight-charts";
import type { PeriodTag } from "../api/types";
import type { PaletteMode } from "../store/urlState";

export interface ChartSeriesSpec {
  id: string;
  label: string;
  color: string;
  lineWidth?: 1 | 2 | 3 | 4;
  lineStyle?: "solid" | "dashed" | "dotted";
  data: { time: string; value: number }[];
  formatValue: (value: number) => string;
}

export interface PeriodSegment {
  startDate: string;
  endDate: string;
  tag: PeriodTag | "out_of_sample";
}

export interface ChartFrameProps {
  title: string;
  subtitle?: string;
  height?: number;
  series: ChartSeriesSpec[];
  periodSegments?: PeriodSegment[];
  palette: PaletteMode;
  csvFilename: string;
  csvRows: Record<string, string | number | boolean | null | undefined>[];
  syncDate?: string | null;
  onSyncDateChange?: (date: string | null) => void;
  formatAxisValue?: (value: number) => string;
  emptyMessage?: string;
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
  tag: PeriodSegment["tag"];
}

/**
 * Reusable Lightweight Charts wrapper with synced crosshair, period shading,
 * CSV/PNG export, and consistent tooltip. Plots points strictly at their own date.
 */
export function ChartFrame({
  title,
  subtitle,
  height = 240,
  series,
  periodSegments = [],
  palette,
  csvFilename,
  csvRows,
  syncDate = null,
  onSyncDateChange,
  formatAxisValue,
  emptyMessage = "No chart data available for the selected range.",
}: ChartFrameProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRefs = useRef<Map<string, ISeriesApi<"Line">>>(new Map());
  const seriesLookupRef = useRef<Map<string, Map<string, number>>>(new Map());
  const applyingSyncRef = useRef(false);

  const [hoveredDate, setHoveredDate] = useState<string | null>(null);
  const [shadeBands, setShadeBands] = useState<ShadeBandPx[]>([]);

  const hasData = useMemo(() => series.some((s) => s.data.length > 0), [series]);
  const primarySeries = series[0];

  const seriesTagsPresent = useMemo(() => {
    const seen = new Set<PeriodSegment["tag"]>();
    for (const seg of periodSegments) {
      seen.add(seg.tag);
    }
    return Array.from(seen);
  }, [periodSegments]);

  const recomputeShades = useCallback((): void => {
    const chart = chartRef.current;
    const host = hostRef.current;
    if (!chart || !host || periodSegments.length === 0) {
      setShadeBands([]);
      return;
    }
    const maxW = host.clientWidth;
    const ts = chart.timeScale();
    const nextBands: ShadeBandPx[] = [];
    for (const seg of periodSegments) {
      const x1 = ts.timeToCoordinate(seg.startDate as Time);
      const x2 = ts.timeToCoordinate(seg.endDate as Time);
      if (x1 === null && x2 === null) {
        continue;
      }
      const left = Math.max(0, Math.min(x1 ?? 0, x2 ?? maxW));
      const right = Math.min(maxW, Math.max(x1 ?? maxW, x2 ?? 0));
      const width = Math.max(2, right - left);
      if (width > 0 && right > 0 && left < maxW) {
        nextBands.push({
          key: `${seg.tag}-${seg.startDate}-${seg.endDate}`,
          left,
          width,
          tag: seg.tag,
        });
      }
    }
    setShadeBands(nextBands);
  }, [periodSegments]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !hasData) {
      return;
    }

    const bgPanel = readCssVar("--bg-panel", "#151b23");
    const textMuted = readCssVar("--text-muted", "#7f91a8");
    const borderHair = readCssVar("--border-hairline", "#263140");
    const borderStrong = readCssVar("--border-strong", "#344358");

    const chart = createChart(host, {
      width: Math.max(host.clientWidth, 300),
      height,
      layout: {
        background: { type: ColorType.Solid, color: bgPanel },
        textColor: textMuted,
        fontFamily: "IBM Plex Mono, ui-monospace, Consolas, monospace",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: borderHair },
        horzLines: { color: borderHair },
      },
      rightPriceScale: {
        borderColor: borderStrong,
      },
      timeScale: {
        borderColor: borderStrong,
        timeVisible: false,
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: borderStrong, width: 1, style: LineStyle.Dashed },
        horzLine: { color: borderStrong, width: 1, style: LineStyle.Dashed },
      },
      localization: formatAxisValue ? { priceFormatter: formatAxisValue } : {},
    });

    chartRef.current = chart;
    const refs = new Map<string, ISeriesApi<"Line">>();
    const lookup = new Map<string, Map<string, number>>();

    for (const spec of series) {
      const lineStyle =
        spec.lineStyle === "dashed"
          ? LineStyle.Dashed
          : spec.lineStyle === "dotted"
            ? LineStyle.Dotted
            : LineStyle.Solid;
      const lineSeries = chart.addLineSeries({
        color: spec.color,
        lineWidth: spec.lineWidth ?? 2,
        lineStyle,
        priceLineVisible: false,
        lastValueVisible: true,
        title: spec.label,
      });
      lineSeries.setData(spec.data);
      refs.set(spec.id, lineSeries);
      const map = new Map<string, number>();
      for (const pt of spec.data) {
        map.set(pt.time, pt.value);
      }
      lookup.set(spec.id, map);
    }

    seriesRefs.current = refs;
    seriesLookupRef.current = lookup;
    chart.timeScale().fitContent();
    recomputeShades();

    const handleMove = (param: MouseEventParams<Time>): void => {
      if (applyingSyncRef.current) {
        return;
      }
      const iso = timeToIso(param.time);
      setHoveredDate(iso);
      onSyncDateChange?.(iso);
    };

    const handleRange = (): void => {
      recomputeShades();
    };

    chart.subscribeCrosshairMove(handleMove);
    chart.timeScale().subscribeVisibleLogicalRangeChange(handleRange);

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
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(handleRange);
      chart.remove();
      chartRef.current = null;
      seriesRefs.current.clear();
      seriesLookupRef.current.clear();
    };
  }, [series, height, palette, hasData, formatAxisValue, onSyncDateChange, recomputeShades]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !primarySeries) {
      return;
    }
    const primaryRef = seriesRefs.current.get(primarySeries.id);
    const primaryMap = seriesLookupRef.current.get(primarySeries.id);
    if (!primaryRef || !primaryMap) {
      return;
    }
    if (syncDate === hoveredDate) {
      return;
    }
    applyingSyncRef.current = true;
    try {
      if (syncDate && primaryMap.has(syncDate)) {
        const yVal = primaryMap.get(syncDate);
        if (yVal !== undefined) {
          chart.setCrosshairPosition(yVal, syncDate as Time, primaryRef);
        }
      } else if (syncDate === null) {
        chart.clearCrosshairPosition();
      }
    } finally {
      applyingSyncRef.current = false;
    }
  }, [syncDate, hoveredDate, primarySeries]);

  const activeDate = hoveredDate ?? syncDate;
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
    const dataUrl = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = dataUrl;
    link.download = csvFilename.replace(/\.csv$/i, "") + ".png";
    link.click();
  };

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

      {seriesTagsPresent.length > 0 && (
        <div className="chart-legend">
          {seriesTagsPresent.map((tag) => (
            <span key={tag}>
              <span
                className="legend-swatch"
                style={{ background: `var(${SHADE_VAR_BY_TAG[tag]})`, border: "1px solid var(--border-strong)" }}
              />
              {TAG_LABELS[tag]}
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
          <div className="chart-body" style={{ height }}>
            <div className="chart-shade-layer" aria-hidden="true">
              {shadeBands.map((band) => (
                <div
                  key={band.key}
                  className="chart-shade-band"
                  style={{
                    left: band.left,
                    width: band.width,
                    background: `var(${SHADE_VAR_BY_TAG[band.tag]})`,
                  }}
                />
              ))}
            </div>
            <div ref={hostRef} className="chart-canvas-host" />
          </div>

          <div className="chart-tooltip" data-testid={`tooltip-${title.toLowerCase().replace(/\s+/g, "-")}`}>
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
              </>
            ) : (
              <span className="text-muted">Hover chart to inspect exact values and period.</span>
            )}
          </div>
        </>
      )}
    </section>
  );
}
