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
    <section
      className="card"
      data-testid="live-health-panel"
      style={{ marginBottom: "1rem", padding: "0.9rem 1rem" }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.5rem",
          marginBottom: "0.6rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <strong>Live Collector Health (EC2 Tailer)</strong>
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
            Lock Session
          </button>
        )}
      </div>

      {!authEnabled ? (
        <p style={{ margin: 0, fontSize: "0.85rem", opacity: 0.85 }}>
          Live stream locked: set <code>QUAT_API_AUTH_TOKEN</code> on the EC2 API server and
          connect via SSH tunnel (<code>ssh -N -L 8000:127.0.0.1:8000 ...</code>).
        </p>
      ) : !authenticated ? (
        <form
          onSubmit={(e) => void handleLogin(e)}
          style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", alignItems: "center" }}
        >
          <input
            type="password"
            placeholder="Dashboard access token"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            aria-label="Dashboard access token"
            style={{ minWidth: "220px", padding: "0.3rem 0.5rem" }}
          />
          <button type="submit" className="btn btn-sm" disabled={submitting}>
            {submitting ? "Unlocking…" : "Unlock Live Stream"}
          </button>
          {loginError && (
            <span style={{ color: "var(--loss, #d9534f)", fontSize: "0.85rem" }}>{loginError}</span>
          )}
        </form>
      ) : (
        <>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
              gap: "0.6rem",
              fontSize: "0.85rem",
            }}
          >
            <div>
              <div style={{ opacity: 0.7 }}>Status</div>
              <strong className="tabular">{isStale ? "▲ stale" : (health?.status ?? "connecting")}</strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Last Part Age</div>
              <strong className="tabular">
                {health?.last_part_age_seconds != null
                  ? `${health.last_part_age_seconds.toFixed(1)}s`
                  : "—"}
              </strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Rows / Stale</div>
              <strong className="tabular">
                {formatCount(health?.rows_ingested ?? 0)} /{" "}
                {formatPct((health?.stale_rate ?? 0) * 100, { decimals: 2 })}
              </strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Gaps Today</div>
              <strong className="tabular">
                {health?.gaps_today_count ?? 0} ({(health?.gaps_today_seconds ?? 0).toFixed(1)}s)
              </strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Disk / RAM Free</div>
              <strong className="tabular">
                {health?.disk_free_gb != null ? `${health.disk_free_gb.toFixed(2)} GB` : "—"} /{" "}
                {health?.mem_available_mb != null
                  ? `${health.mem_available_mb.toFixed(0)} MB`
                  : "—"}
              </strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Spot / Fut / VIX</div>
              <strong className="tabular">
                {market?.spot?.ltp != null ? market.spot.ltp.toFixed(1) : "—"} /{" "}
                {market?.future?.ltp != null ? market.future.ltp.toFixed(1) : "—"} /{" "}
                {market?.vix?.ltp != null ? market.vix.ltp.toFixed(2) : "—"}
              </strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Closed 5m Bars</div>
              <strong className="tabular">
                {market?.bars_closed_count ?? 0}
                {market?.last_bar_close_ist ? ` (${market.last_bar_close_ist.slice(11, 16)})` : ""}
              </strong>
            </div>
            <div>
              <div style={{ opacity: 0.7 }}>Quality Report</div>
              <strong className="tabular">{health?.quality_report_status ?? "pending"}</strong>
            </div>
          </div>

          {qrReasons.length > 0 && (
            <div
              data-testid="live-quality-reasons"
              style={{ marginTop: "0.7rem", fontSize: "0.82rem" }}
            >
              <strong>Quality Check Reasons:</strong> {qrReasons.join(" · ")}
            </div>
          )}

          {gapsToday.length > 0 && (
            <div style={{ marginTop: "0.75rem" }} data-testid="live-gaps-today">
              <div style={{ fontSize: "0.82rem", marginBottom: "0.35rem" }}>
                <strong>Today&apos;s In-Market Gaps</strong> (showing last {gapsToday.length} of{" "}
                {health?.gaps_today_count ?? gapsToday.length})
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Start (IST)</th>
                      <th>End (IST)</th>
                      <th>Duration</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {gapsToday.map((g, i) => (
                      <tr key={`${g.gap_start_ist}-${i}`}>
                        <td className="tabular">{formatIstClock(g.gap_start_ist)}</td>
                        <td className="tabular">{formatIstClock(g.gap_end_ist)}</td>
                        <td className="tabular">{(g.duration_ms / 1000).toFixed(1)}s</td>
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
