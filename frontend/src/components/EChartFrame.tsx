import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import { exportRowsToCsv } from "../utils/passDAnalytics";
import { ErrorBoundary } from "./ErrorBoundary";

export interface EChartFrameProps {
  title: string;
  subtitle?: string;
  height?: number;
  option: echarts.EChartsCoreOption;
  isEmpty?: boolean;
  emptyMessage?: string;
  csvFilename: string;
  csvRows: Record<string, string | number | boolean | null | undefined>[];
  headerExtra?: React.ReactNode;
}

/**
 * Reusable Apache ECharts wrapper (canvas renderer, dark quant theme, resize-aware,
 * with CSV/PNG export and safe fallback under jsdom tests).
 */
export function EChartFrame({
  title,
  subtitle,
  height = 260,
  option,
  isEmpty = false,
  emptyMessage = "No chart data available for the selected range.",
  csvFilename,
  csvRows,
  headerExtra,
}: EChartFrameProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || isEmpty) {
      return;
    }

    let chart: echarts.ECharts | null = null;
    try {
      const testCanvas = document.createElement("canvas");
      if (typeof testCanvas.getContext !== "function" || !testCanvas.getContext("2d")) {
        return;
      }
      chart = echarts.init(host, undefined, { renderer: "canvas" });
      instanceRef.current = chart;
      chart.setOption(option, { notMerge: true });
    } catch {
      return;
    }

    const observer =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            chart?.resize();
          })
        : null;
    observer?.observe(host);

    return () => {
      observer?.disconnect();
      chart?.dispose();
      instanceRef.current = null;
    };
  }, [option, isEmpty]);

  const handleExportPng = (): void => {
    const chart = instanceRef.current;
    if (!chart) {
      return;
    }
    const url = chart.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: "#151b23" });
    const link = document.createElement("a");
    link.href = url;
    link.download = `${csvFilename.replace(/\.csv$/i, "")}.png`;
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
          {headerExtra}
          <button
            type="button"
            className="btn"
            onClick={() => exportRowsToCsv(csvFilename, csvRows)}
            disabled={csvRows.length === 0}
          >
            Export CSV
          </button>
          <button type="button" className="btn" onClick={handleExportPng} disabled={isEmpty}>
            Export PNG
          </button>
        </div>
      </div>

      {isEmpty ? (
        <div className="empty-state" style={{ margin: 12 }}>
          {emptyMessage}
        </div>
      ) : (
        <ErrorBoundary scope="chart" title={title}>
          <div
            ref={hostRef}
            role="img"
            aria-label={`${title} visualization (${csvRows.length} rows)${subtitle ? ` — ${subtitle}` : ""}`}
            data-testid={`echart-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
            style={{ width: "100%", height }}
          />
        </ErrorBoundary>
      )}
    </section>
  );
}
