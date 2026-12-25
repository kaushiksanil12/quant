import { formatPct, formatRatio } from "../utils/format";
import { useLiveStream } from "./LiveStreamContext";

export function LiveVolatilityPanel() {
  const { authLoading, authError, authEnabled, authenticated, streamState, volatility } =
    useLiveStream();

  if (authLoading || authError || !authEnabled || !authenticated) {
    return null;
  }

  const vol = volatility;
  const modelStatus = vol?.model_status ?? "no_model";

  return (
    <section className="live-panel-card" data-testid="live-volatility-panel">
      <div className="live-panel-head">
        <div className="live-panel-badges">
          <strong className="panel-title">Live Volatility &amp; Regime (Causal 5m)</strong>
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
        <span className="text-muted tabular" style={{ fontSize: 11 }}>
          HMM: {vol?.hmm_status ?? "disabled_pending_positive_oos_ev"}
        </span>
      </div>

      <div className="live-kv-grid">
        <div className="live-kv-cell">
          <span className="live-kv-label">Intraday RV pace (ann.)</span>
          <strong className="live-kv-value tabular">
            {vol?.realized_vol_intraday_pace_ann != null
              ? formatPct(vol.realized_vol_intraday_pace_ann * 100, { decimals: 2 })
              : (vol?.realized_vol_reason ?? "—")}
          </strong>
        </div>
        <div className="live-kv-cell">
          <span className="live-kv-label">ATM IV (mid)</span>
          <strong className="live-kv-value tabular">
            {vol?.atm_iv_mid != null
              ? formatPct(vol.atm_iv_mid * 100, { decimals: 2 })
              : (vol?.atm_iv_reason ?? "—")}
          </strong>
        </div>
        <div className="live-kv-cell">
          <span className="live-kv-label">India VIX / Basis</span>
          <strong className="live-kv-value tabular">
            {vol?.india_vix_level != null ? vol.india_vix_level.toFixed(2) : "—"} /{" "}
            {vol?.basis_pts != null ? vol.basis_pts.toFixed(1) : "—"}
          </strong>
        </div>
        <div className="live-kv-cell">
          <span className="live-kv-label">Term slope (next − near)</span>
          <strong className="live-kv-value tabular">
            {vol?.iv_term_slope != null
              ? `${(vol.iv_term_slope * 100).toFixed(2)} pts`
              : "—"}
          </strong>
        </div>
        <div className="live-kv-cell">
          <span className="live-kv-label">RV / ATM IV ratio</span>
          <strong className="live-kv-value tabular">
            {vol?.rv_to_atm_iv_ratio != null ? formatRatio(vol.rv_to_atm_iv_ratio) : "—"}
          </strong>
        </div>
        <div className="live-kv-cell">
          <span className="live-kv-label">
            {vol?.har_rv_display_only || modelStatus === "display_only"
              ? "HAR-RV-h1 forecast (display only)"
              : "HAR-RV-h1 gate"}
          </span>
          <strong className="live-kv-value tabular">
            {modelStatus === "no_model"
              ? "no model"
              : vol?.har_rv_display_only || modelStatus === "display_only"
                ? vol?.har_rv_h1_forecast_ann != null
                  ? formatPct(vol.har_rv_h1_forecast_ann * 100, { decimals: 2 })
                  : (vol?.cheapness_reason ?? "—")
                : vol?.cheapness_allow_entry === true
                  ? `PASS (${formatRatio(vol.cheapness_ratio ?? 0)})`
                  : vol?.cheapness_allow_entry === false
                    ? `BLOCK (${formatRatio(vol.cheapness_ratio ?? 0)})`
                    : (vol?.cheapness_reason ?? "—")}
          </strong>
        </div>
      </div>

      {(vol?.har_rv_display_only || modelStatus === "display_only") && (
        <div className="live-note-row tabular" data-testid="live-har-display-note">
          <strong>Display only — no entry gating:</strong>{" "}
          {vol?.har_rv_model_id ?? vol?.model_version ?? "har_rv_log_h1"}
          {vol?.trained_cutoff ? ` · cutoff ${vol.trained_cutoff}` : ""}
          {vol?.har_rv_qlike_var != null ? ` · QLIKE ${vol.har_rv_qlike_var.toFixed(5)}` : ""}
          {vol?.cheapness_ratio != null
            ? ` · forecast/ATM IV ${formatRatio(vol.cheapness_ratio)}`
            : ""}
        </div>
      )}
    </section>
  );
}
