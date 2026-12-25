import { useState, type FormEvent } from "react";
import { formatCount, formatPct } from "../utils/format";
import { formatIstClock } from "./LiveStatusStrip";
import { useLiveStream } from "./LiveStreamContext";

export function LiveHealthPanel() {
  const {
    authLoading,
    authError,
    authEnabled,
    authenticated,
    streamState,
    health,
    market,
    isStale,
    login,
    logout,
  } = useLiveStream();
  const [tokenInput, setTokenInput] = useState("");
  const [loginError, setLoginError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleLogin = async (e: FormEvent) => {
    e.preventDefault();
    if (!tokenInput.trim()) {
      return;
    }
    setSubmitting(true);
    setLoginError(null);
    try {
      await login(tokenInput.trim());
      setTokenInput("");
    } catch (err) {
      setLoginError(err instanceof Error ? err.message : "Login failed.");
    } finally {
      setSubmitting(false);
    }
  };

  if (authLoading || authError) {
    return null;
  }

  const gapsToday = health?.gaps_today ?? [];
  const qrReasons = Array.isArray(health?.quality_report?.reasons)
    ? (health.quality_report.reasons as unknown[]).map(String)
    : [];

  return (
    <section className="live-panel-card" data-testid="live-health-panel">
      <div className="live-panel-head">
        <div className="live-panel-badges">
          <strong className="panel-title">Live Collector Health (EC2 Tailer)</strong>
          <span className="pill" data-testid="live-model-status-badge">
            {health?.model_status ?? "no_model"}
          </span>
          {authEnabled && authenticated && (
            <span
              className={`pill ${streamState === "live" && !isStale ? "pill-ok" : "pill-warn"}`}
              data-testid="live-stream-state-badge"
            >
              SSE: {streamState.toUpperCase()}
              {isStale ? " · ▲ STALE" : ""}
            </span>
          )}
        </div>
        {authEnabled && authenticated && (
          <button type="button" className="btn btn-sm" onClick={() => void logout()}>
            Lock session
          </button>
        )}
      </div>

      {!authEnabled ? (
        <p className="text-muted" style={{ margin: 0, fontSize: 12 }}>
          Live stream disabled. Set <code>QUAT_API_AUTH_TOKEN</code> on the API server and connect
          via SSH tunnel (<code>ssh -N -L 8000:127.0.0.1:8000 ...</code>).
        </p>
      ) : !authenticated ? (
        <form className="live-auth-form" onSubmit={(e) => void handleLogin(e)}>
          <input
            type="password"
            className="input-field"
            placeholder="Dashboard access token"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            aria-label="Dashboard access token"
          />
          <button type="submit" className="btn btn-sm" disabled={submitting}>
            {submitting ? "Unlocking…" : "Unlock live stream"}
          </button>
          {loginError && <span className="live-auth-error">{loginError}</span>}
        </form>
      ) : (
        <>
          <div className="live-kv-grid">
            <div className="live-kv-cell">
              <span className="live-kv-label">Status</span>
              <strong className="live-kv-value tabular">
                {isStale ? "▲ stale" : (health?.status ?? "connecting")}
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Last part age</span>
              <strong className="live-kv-value tabular">
                {health?.last_part_age_seconds != null
                  ? `${health.last_part_age_seconds.toFixed(1)}s`
                  : "—"}
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Rows / Stale rate</span>
              <strong className="live-kv-value tabular">
                {formatCount(health?.rows_ingested ?? 0)} /{" "}
                {formatPct((health?.stale_rate ?? 0) * 100, { decimals: 2 })}
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Gaps today</span>
              <strong className="live-kv-value tabular">
                {health?.gaps_today_count ?? 0} ({(health?.gaps_today_seconds ?? 0).toFixed(1)}s)
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Disk / RAM free</span>
              <strong className="live-kv-value tabular">
                {health?.disk_free_gb != null ? `${health.disk_free_gb.toFixed(2)} GB` : "—"} /{" "}
                {health?.mem_available_mb != null
                  ? `${health.mem_available_mb.toFixed(0)} MB`
                  : "—"}
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Spot / Future / VIX</span>
              <strong className="live-kv-value tabular">
                {market?.spot?.ltp != null ? market.spot.ltp.toFixed(1) : "—"} /{" "}
                {market?.future?.ltp != null ? market.future.ltp.toFixed(1) : "—"} /{" "}
                {market?.vix?.ltp != null ? market.vix.ltp.toFixed(2) : "—"}
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Closed 5m bars</span>
              <strong className="live-kv-value tabular">
                {market?.bars_closed_count ?? 0}
                {market?.last_bar_close_ist ? ` (${market.last_bar_close_ist.slice(11, 16)})` : ""}
              </strong>
            </div>
            <div className="live-kv-cell">
              <span className="live-kv-label">Quality report</span>
              <strong className="live-kv-value tabular">
                {health?.quality_report_status ?? "pending"}
              </strong>
            </div>
          </div>

          {qrReasons.length > 0 && (
            <div className="live-note-row" data-testid="live-quality-reasons">
              <strong>Quality check reasons:</strong> {qrReasons.join(" · ")}
            </div>
          )}

          {gapsToday.length > 0 && (
            <div className="live-gaps-wrap" data-testid="live-gaps-today">
              <div className="live-gaps-heading">
                <strong>Today&apos;s in-market gaps</strong> (showing last {gapsToday.length} of{" "}
                {health?.gaps_today_count ?? gapsToday.length})
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Start (IST)</th>
                      <th>End (IST)</th>
                      <th className="num">Duration</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {gapsToday.map((g, i) => (
                      <tr key={`${g.gap_start_ist}-${i}`}>
                        <td className="tabular">{formatIstClock(g.gap_start_ist)}</td>
                        <td className="tabular">{formatIstClock(g.gap_end_ist)}</td>
                        <td className="num">{(g.duration_ms / 1000).toFixed(1)}s</td>
                        <td>{g.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
