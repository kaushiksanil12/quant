import { useState, type FormEvent } from "react";
import { dashboardApi } from "../api/client";
import { useAuthStatusQuery, useLiveCollectorStream } from "../api/hooks";
import { formatCount, formatPct } from "../utils/format";

export function LiveHealthPanel() {
  const authQ = useAuthStatusQuery();
  const [tokenInput, setTokenInput] = useState("");
  const [loginError, setLoginError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const authEnabled = authQ.data?.auth_enabled ?? false;
  const authenticated = authQ.data?.authenticated ?? false;
  const { streamState, health, market } = useLiveCollectorStream(authEnabled && authenticated);

  const handleLogin = async (e: FormEvent) => {
    e.preventDefault();
    if (!tokenInput.trim()) {
      return;
    }
    setSubmitting(true);
    setLoginError(null);
    try {
      await dashboardApi.authLogin(tokenInput.trim());
      setTokenInput("");
      await authQ.refetch();
    } catch (err) {
      setLoginError(err instanceof Error ? err.message : "Login failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleLogout = async () => {
    await dashboardApi.authLogout();
    await authQ.refetch();
  };

  if (authQ.isLoading || authQ.isError) {
    return null;
  }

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
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <strong>Live Collector Health (EC2 Tailer)</strong>
          <span className="pill" data-testid="live-model-status-badge">
            {health?.model_status ?? "no_model"}
          </span>
          {authEnabled && authenticated && (
            <span
              className={`pill ${streamState === "live" ? "pill-ok" : "pill-warn"}`}
              data-testid="live-stream-state-badge"
            >
              SSE: {streamState.toUpperCase()}
            </span>
          )}
        </div>
        {authEnabled && authenticated && (
          <button type="button" className="btn btn-sm" onClick={() => void handleLogout()}>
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
            <strong className="tabular">{health?.status ?? "connecting"}</strong>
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
      )}
    </section>
  );
}
