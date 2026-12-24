import { useAuthStatusQuery, useLiveCollectorStream } from "../api/hooks";
import { formatPct, formatRatio } from "../utils/format";

export function LiveVolatilityPanel() {
  const authQ = useAuthStatusQuery();
  const authEnabled = authQ.data?.auth_enabled ?? false;
  const authenticated = authQ.data?.authenticated ?? false;
  const { streamState, volatility } = useLiveCollectorStream(authEnabled && authenticated);

  if (authQ.isLoading || authQ.isError || !authEnabled || !authenticated) {
    return null;
  }

  const vol = volatility;
  const modelStatus = vol?.model_status ?? "no_model";

  return (
    <section
      className="card"
      data-testid="live-volatility-panel"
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
          <strong>Live Volatility &amp; Regime (Causal 5m)</strong>
          <span className="pill" data-testid="live-vol-model-badge">
            {modelStatus}
          </span>
          <span className="pill" data-testid="live-vol-regime-badge">
            Regime: {vol?.vol_regime ?? "UNKNOWN"}
          </span>
          <span className={`pill ${streamState === "live" ? "pill-ok" : "pill-warn"}`}>
            SSE: {streamState.toUpperCase()}
          </span>
        </div>
        <span className="text-muted" style={{ fontSize: "0.75rem" }}>
          HMM: {vol?.hmm_status ?? "disabled_pending_positive_oos_ev"}
        </span>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(155px, 1fr))",
          gap: "0.6rem",
          fontSize: "0.85rem",
        }}
      >
        <div>
          <div style={{ opacity: 0.7 }}>Intraday RV Pace (ann.)</div>
          <strong className="tabular">
            {vol?.realized_vol_intraday_pace_ann != null
              ? formatPct(vol.realized_vol_intraday_pace_ann * 100, { decimals: 2 })
              : (vol?.realized_vol_reason ?? "—")}
          </strong>
        </div>
        <div>
          <div style={{ opacity: 0.7 }}>ATM IV (CE / PE / Mid)</div>
          <strong className="tabular">
            {vol?.atm_iv_mid != null
              ? formatPct(vol.atm_iv_mid * 100, { decimals: 2 })
              : (vol?.atm_iv_reason ?? "—")}
          </strong>
        </div>
        <div>
          <div style={{ opacity: 0.7 }}>India VIX / Basis</div>
          <strong className="tabular">
            {vol?.india_vix_level != null ? vol.india_vix_level.toFixed(2) : "—"} /{" "}
            {vol?.basis_pts != null ? vol.basis_pts.toFixed(1) : "—"}
          </strong>
        </div>
        <div>
          <div style={{ opacity: 0.7 }}>Term Slope (Next − Near)</div>
          <strong className="tabular">
            {vol?.iv_term_slope != null
              ? `${(vol.iv_term_slope * 100).toFixed(2)} pts`
              : "—"}
          </strong>
        </div>
        <div>
          <div style={{ opacity: 0.7 }}>RV / ATM IV Ratio</div>
          <strong className="tabular">
            {vol?.rv_to_atm_iv_ratio != null ? formatRatio(vol.rv_to_atm_iv_ratio) : "—"}
          </strong>
        </div>
        <div>
          <div style={{ opacity: 0.7 }}>HAR-RV-h1 Gate</div>
          <strong className="tabular">
            {modelStatus === "no_model"
              ? "no model"
              : vol?.cheapness_allow_entry === true
                ? `PASS (${formatRatio(vol.cheapness_ratio ?? 0)})`
                : vol?.cheapness_allow_entry === false
                  ? `BLOCK (${formatRatio(vol.cheapness_ratio ?? 0)})`
                  : (vol?.cheapness_reason ?? "—")}
          </strong>
        </div>
      </div>
    </section>
  );
}
