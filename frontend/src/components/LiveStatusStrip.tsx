import { useDashboardStore } from "../store/useDashboardStore";
import { formatPct } from "../utils/format";
import { useLiveStream } from "./LiveStreamContext";

export function formatIstClock(isoOrTs: string | null | undefined): string {
  if (!isoOrTs) {
    return "—";
  }
  const match = isoOrTs.match(/(\d{2}:\d{2}:\d{2})/);
  return match ? `${match[1]} IST` : isoOrTs;
}

export function LiveStatusStrip() {
  const setView = useDashboardStore((s) => s.setView);
  const { authEnabled, authenticated, streamState, health, isStale } = useLiveStream();

  const collectorLabel = (() => {
    if (!authEnabled) {
      return "○ UNCONFIGURED";
    }
    if (!authenticated) {
      return "■ LOCKED";
    }
    if (isStale) {
      return "▲ STALE";
    }
    const st = health?.status ?? "no_data";
    if (st === "healthy") {
      return "● HEALTHY";
    }
    if (st === "degraded") {
      return "▲ DEGRADED";
    }
    return "○ NO DATA";
  })();

  const collectorPillClass =
    authenticated && health?.status === "healthy" && !isStale
      ? "pill pill-ok live-status-btn"
      : isStale || health?.status === "degraded"
        ? "pill pill-warn live-status-btn"
        : "pill live-status-btn";

  const marketLabel = (() => {
    if (!authenticated || !health) {
      return "Market —";
    }
    const lbl = health.market_session_label || (health.market_is_open ? "OPEN" : "CLOSED");
    return health.market_is_open ? `● ${lbl}` : `○ ${lbl}`;
  })();

  const ageText =
    authenticated && health?.last_part_age_seconds != null
      ? `${health.last_part_age_seconds.toFixed(1)}s`
      : "—";

  const staleRateText =
    authenticated && health ? formatPct(health.stale_rate * 100, { decimals: 2 }) : "—";

  const sseLabel = !authEnabled
    ? "OFF"
    : !authenticated
      ? "LOCKED"
      : streamState.toUpperCase();

  const showLiveDot = authEnabled && authenticated && streamState === "live" && !isStale;

  return (
    <div
      className="live-status-strip"
      data-testid="live-status-strip"
      role="status"
      aria-label="Live collector status strip"
    >
      <div className="live-status-group">
        <span className="pill pill-paper" data-testid="status-strip-paper-mode">
          PAPER MODE
        </span>
        <button
          type="button"
          className={collectorPillClass}
          data-testid="status-strip-collector"
          onClick={() => setView("live")}
          title="Open Live market view (L)"
        >
          Collector: {collectorLabel}
        </button>
        <span className="live-status-item tabular" data-testid="status-strip-age">
          Age <strong>{ageText}</strong>
        </span>
        <span className="live-status-item tabular" data-testid="status-strip-market">
          {marketLabel}
        </span>
        <span className="live-status-item tabular" data-testid="status-strip-stale-rate">
          Stale <strong>{staleRateText}</strong>
        </span>
        <span className="live-status-item tabular" data-testid="status-strip-sse">
          {showLiveDot && <span className="live-dot pulse" aria-hidden="true" />}
          SSE <strong>{sseLabel}</strong>
        </span>
      </div>

      <span className="live-status-item tabular text-muted" data-testid="status-strip-data-ts">
        Data: {authenticated ? formatIstClock(health?.updated_at_ist) : "—"}
      </span>
    </div>
  );
}
