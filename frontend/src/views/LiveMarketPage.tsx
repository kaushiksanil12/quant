import { useMemo, useState, type FormEvent } from "react";
import { EChartFrame } from "../components/EChartFrame";
import { formatIstClock } from "../components/LiveStatusStrip";
import { useLiveStream } from "../components/LiveStreamContext";
import { LiveVolatilityPanel } from "../components/LiveVolatilityPanel";
import { useDashboardStore } from "../store/useDashboardStore";
import { CHART_TOKENS, getSemanticSeriesColors } from "../utils/chartTheme";
import { formatCount, formatPct } from "../utils/format";

function num(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

export function LiveMarketPage() {
  const palette = useDashboardStore((s) => s.palette);
  const {
    authLoading,
    authError,
    authEnabled,
    authenticated,
    streamState,
    restLoading,
    restError,
    health,
    market,
    isStale,
    refreshRest,
    login,
    logout,
  } = useLiveStream();

  const [tokenInput, setTokenInput] = useState("");
  const [loginError, setLoginError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [optFilter, setOptFilter] = useState<"ALL" | "CE" | "PE">("ALL");

  const bars = useMemo(() => market?.closed_spot_5m ?? [], [market?.closed_spot_5m]);
  const colors = getSemanticSeriesColors(palette);

  const spotChartOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      grid: { left: 60, right: 18, top: 20, bottom: 32 },
      xAxis: {
        type: "category",
        data: bars.map((b) => b.bar_close_ist.slice(11, 16)),
        axisLabel: { color: CHART_TOKENS.axisLabel, fontSize: 10 },
        axisLine: { lineStyle: { color: CHART_TOKENS.axisLine } },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: CHART_TOKENS.axisLabel, fontSize: 10 },
        splitLine: { lineStyle: { color: CHART_TOKENS.splitLine } },
      },
      series: [
        {
          name: "NIFTY 50 (closed 5m)",
          type: "line",
          smooth: false,
          showSymbol: false,
          lineStyle: { color: colors.accent, width: 2 },
          areaStyle: {
            color: {
              type: "linear",
              x: 0,
              y: 0,
              x2: 0,
              y2: 1,
              colorStops: [
                { offset: 0, color: "rgba(212, 162, 76, 0.16)" },
                { offset: 1, color: "rgba(212, 162, 76, 0.0)" },
              ],
            },
          },
          data: bars.map((b) => b.close),
        },
      ],
    }),
    [bars, colors.accent],
  );

  const filteredOptions = useMemo(() => {
    const raw = market?.options_snapshot ?? [];
    return raw
      .filter((row) => {
        if (optFilter === "ALL") {
          return true;
        }
        return String(row.option_type ?? "").toUpperCase() === optFilter;
      })
      .sort((a, b) => {
        const expCmp = String(a.expiry_date ?? "").localeCompare(String(b.expiry_date ?? ""));
        if (expCmp !== 0) {
          return expCmp;
        }
        const sa = num(a.strike_price) ?? 0;
        const sb = num(b.strike_price) ?? 0;
        if (sa !== sb) {
          return sa - sb;
        }
        return String(a.option_type ?? "").localeCompare(String(b.option_type ?? ""));
      });
  }, [market?.options_snapshot, optFilter]);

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

  if (authLoading) {
    return <div className="empty-state">Checking live stream authentication…</div>;
  }

  if (authError) {
    return (
      <div className="empty-state" data-testid="live-auth-error">
        <h3>Live API unreachable</h3>
        <p style={{ margin: 0 }}>
          Could not reach <code>/auth/status</code>. Verify the API server is running.
        </p>
      </div>
    );
  }

  if (!authEnabled) {
    return (
      <div className="empty-state" data-testid="live-auth-disabled">
        <h3>Live stream disabled</h3>
        <p style={{ margin: 0 }}>
          Set <code>QUAT_API_AUTH_TOKEN</code> on the API server and connect privately via SSH
          tunnel to enable read-only live streaming.
        </p>
      </div>
    );
  }

  if (!authenticated) {
    return (
      <div className="live-auth-card" data-testid="live-login-card">
        <h2>Unlock live market stream</h2>
        <p className="text-muted" style={{ fontSize: 12, marginTop: 0, marginBottom: 12 }}>
          Authenticates with an <code>HttpOnly</code> session cookie for private SSE streaming.
          Read-only paper mode with no order placement capability.
        </p>
        <form className="live-auth-form" onSubmit={(e) => void handleLogin(e)}>
          <input
            type="password"
            className="input-field"
            placeholder="Dashboard access token"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            aria-label="Dashboard access token"
          />
          <button type="submit" className="btn" disabled={submitting}>
            {submitting ? "Unlocking…" : "Unlock stream"}
          </button>
        </form>
        {loginError && <p className="live-auth-error">{loginError}</p>}
      </div>
    );
  }

  const isPrevSession = market?.closed_bars_session_label === "PREVIOUS_SESSION";
  const marketClosed = health != null && !health.market_is_open;
  const disconnected = streamState === "reconnecting" || streamState === "disabled";

  return (
    <div data-testid="live-market-page">
      <div className="page-header">
        <h1 className="page-title">Live Market</h1>
        <div className="page-meta">
          <span className="pill tabular">
            Data TS: {formatIstClock(market?.updated_at_ist ?? health?.updated_at_ist)}
          </span>
          <button type="button" className="btn btn-sm" onClick={() => void refreshRest()}>
            Refresh
          </button>
          <button type="button" className="btn btn-sm" onClick={() => void logout()}>
            Lock session
          </button>
        </div>
      </div>

      {restError && (
        <div className="live-banner live-banner-error" role="alert" data-testid="live-rest-error">
          <strong>▲ API ERROR:</strong> {restError}
        </div>
      )}
      {disconnected && (
        <div
          className="live-banner live-banner-warn"
          role="status"
          data-testid="live-disconnected-banner"
        >
          <strong>▲ DISCONNECTED ({streamState.toUpperCase()}):</strong> Reconnecting with backoff.
          Values below reflect the last received snapshot.
        </div>
      )}
      {isStale && (
        <div
          className="live-banner live-banner-warn"
          role="status"
          data-testid="live-stale-banner"
        >
          <strong>▲ STALE DATA:</strong> Last collector part is{" "}
          {health?.last_part_age_seconds != null
            ? `${health.last_part_age_seconds.toFixed(1)}s old`
            : "older than threshold"}
          . Do not treat displayed quotes as live.
        </div>
      )}
      {marketClosed && (
        <div className="live-banner" role="status" data-testid="live-market-closed-banner">
          <strong>○ MARKET CLOSED ({health?.market_session_label}):</strong> Showing last recorded
          snapshot only.
        </div>
      )}

      {restLoading && !market && !health ? (
        <div className="empty-state">Loading live market snapshot…</div>
      ) : (
        <>
          <div className="metric-grid">
            <div className="metric-card">
              <span className="metric-label">NIFTY 50 spot</span>
              <strong className="metric-value">
                {market?.spot?.ltp != null ? market.spot.ltp.toFixed(2) : "—"}
              </strong>
              <span className="metric-sub">
                <span>Cash index</span>
                <span>{formatIstClock(market?.spot?.received_at_ist)}</span>
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">India VIX</span>
              <strong className="metric-value">
                {market?.vix?.ltp != null ? market.vix.ltp.toFixed(2) : "—"}
              </strong>
              <span className="metric-sub">
                <span>Implied vol index</span>
                <span>{formatIstClock(market?.vix?.received_at_ist)}</span>
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Near future</span>
              <strong className="metric-value">
                {market?.future?.ltp != null ? market.future.ltp.toFixed(2) : "—"}
              </strong>
              <span className="metric-sub">
                <span>{market?.future?.trading_symbol ?? "Basis"}</span>
                <span>
                  {market?.basis_pts != null
                    ? `${market.basis_pts >= 0 ? "+" : ""}${market.basis_pts.toFixed(1)} pts`
                    : "—"}
                </span>
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Closed 5m bars</span>
              <strong className="metric-value">
                {formatCount(market?.bars_closed_count ?? 0)} / 78
              </strong>
              <span className="metric-sub">
                <span>
                  {isPrevSession
                    ? `PREVIOUS SESSION (${market?.closed_bars_trade_date ?? "—"})`
                    : (market?.closed_bars_trade_date ?? "—")}
                </span>
              </span>
            </div>
          </div>

          <div className="live-chart-wrap">
            <EChartFrame
              title={
                isPrevSession
                  ? `NIFTY 50 Closed 5m Bars — PREVIOUS SESSION (${market?.closed_bars_trade_date ?? ""})`
                  : "NIFTY 50 Closed 5m Bars (IST)"
              }
              subtitle="Completed 5-minute bars only (up to 78). Never shows partial or future bars."
              height={320}
              option={spotChartOption}
              isEmpty={bars.length === 0}
              emptyMessage="No completed 5-minute bars received yet."
              csvFilename="live_nifty_closed_5m.csv"
              csvRows={bars.map((b) => ({
                bar_close_ist: b.bar_close_ist,
                open: b.open,
                high: b.high,
                low: b.low,
                close: b.close,
                tick_count: b.tick_count,
              }))}
            />
          </div>

          <LiveVolatilityPanel />

          <section className="panel" aria-label="Selected option contracts">
            <div className="panel-header">
              <div className="live-options-actions">
                <h2 className="panel-title">Selected Option Contracts</h2>
                <span className="pill tabular">{filteredOptions.length}</span>
              </div>
              <div className="preset-strip" role="group" aria-label="Filter option type">
                {(["ALL", "CE", "PE"] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    className={`preset-btn ${optFilter === t ? "active" : ""}`}
                    aria-pressed={optFilter === t}
                    onClick={() => setOptFilter(t)}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>

            {filteredOptions.length === 0 ? (
              <div className="empty-state" style={{ margin: 12 }}>
                No option quotes in the latest live snapshot yet.
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Contract</th>
                      <th>Type</th>
                      <th className="num">Strike</th>
                      <th>Expiry</th>
                      <th className="num">Bid</th>
                      <th className="num">Ask</th>
                      <th className="num">Spread</th>
                      <th className="num">IV</th>
                      <th className="num">Delta</th>
                      <th className="num">Theta</th>
                      <th>Updated (IST)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredOptions.map((o, idx) => {
                      const bid = num(o.bid);
                      const ask = num(o.ask);
                      const spreadPts =
                        num(o.spread_pts) ?? (bid != null && ask != null ? ask - bid : null);
                      const spreadBps = num(o.full_spread_bps);
                      const iv = num(o.iv);
                      const delta = num(o.delta);
                      const theta = num(o.theta_per_day);
                      const optType = String(o.option_type ?? "—").toUpperCase();
                      const sym = String(o.trading_symbol ?? `opt-${idx}`);
                      return (
                        <tr key={sym}>
                          <td className="tabular">{sym}</td>
                          <td
                            className={
                              optType === "CE"
                                ? "table-opt-ce"
                                : optType === "PE"
                                  ? "table-opt-pe"
                                  : ""
                            }
                          >
                            {optType}
                          </td>
                          <td className="num">{num(o.strike_price)?.toFixed(0) ?? "—"}</td>
                          <td className="tabular">{String(o.expiry_date ?? "—")}</td>
                          <td className="num">{bid != null ? bid.toFixed(2) : "—"}</td>
                          <td className="num">{ask != null ? ask.toFixed(2) : "—"}</td>
                          <td className="num">
                            {spreadPts != null ? spreadPts.toFixed(2) : "—"}
                            {spreadBps != null ? ` (${spreadBps.toFixed(1)} bps)` : ""}
                          </td>
                          <td className="num">
                            {iv != null ? formatPct(iv * 100, { decimals: 2 }) : "—"}
                          </td>
                          <td className="num">{delta != null ? delta.toFixed(3) : "—"}</td>
                          <td className="num">{theta != null ? theta.toFixed(2) : "—"}</td>
                          <td className="tabular text-muted">
                            {formatIstClock(
                              typeof o.received_at_ist === "string" ? o.received_at_ist : null,
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
