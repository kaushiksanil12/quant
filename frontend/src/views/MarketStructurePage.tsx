import { useMemo, useState } from "react";
import { useRunFeaturesQuery, useRunSummaryQuery } from "../api/hooks";
import type { RunListItem } from "../api/types";
import { ChartFrame } from "../components/ChartFrame";
import { EChartFrame } from "../components/EChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import { formatPct } from "../utils/format";
import { computeVixAgreement, toNum } from "../utils/passEAnalytics";

export interface MarketStructurePageProps {
  activeRun: RunListItem;
}

const REGIME_COLORS: Record<string, string> = {
  LONG_BUILDUP: "#2cb5b0",
  SHORT_BUILDUP: "#e08d38",
  SHORT_COVERING: "#5b9cf5",
  LONG_UNWINDING: "#c4a0f5",
};

export function MarketStructurePage({ activeRun }: MarketStructurePageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);
  const [weakCorrThreshold, setWeakCorrThreshold] = useState<number>(0.5);
  const [syncDate, setSyncDate] = useState<string | null>(null);

  const summaryQ = useRunSummaryQuery(activeRun.id);
  const summary = summaryQ.data;
  const dateFilter = useMemo(
    () =>
      resolveDateFilterForPreset(datePreset, {
        periodStart: summary?.period_start ?? activeRun.period_start,
        periodEnd: summary?.period_end ?? activeRun.period_end,
        holdoutStart: summary?.holdout_start ?? activeRun.holdout_start,
        holdoutEnd: summary?.holdout_end ?? activeRun.holdout_end,
      }),
    [datePreset, summary, activeRun],
  );

  // Omit explicit cols so backend resolves all available columns without failing on optional ones.
  const featuresQ = useRunFeaturesQuery(activeRun.id, dateFilter, undefined, true);
  const rows = useMemo(() => featuresQ.data?.rows ?? [], [featuresQ.data?.rows]);

  const seriesData = useMemo(() => {
    const atmIv: { time: string; value: number }[] = [];
    const cm30Iv: { time: string; value: number }[] = [];
    const skew: { time: string; value: number }[] = [];
    const termSlope: { time: string; value: number }[] = [];
    const basisPct: { time: string; value: number }[] = [];
    const pcrOi: { time: string; value: number }[] = [];
    const vixPts: { time: string; value: number }[] = [];
    const regimes: { date: string; regime: string }[] = [];
    const fwdByYear = new Map<string, Record<string, number>>();

    for (const r of rows) {
      const d = String(r.trade_date ?? "");
      if (!d) {
        continue;
      }
      const aIv = toNum(r.atm_iv);
      if (aIv !== null) {
        atmIv.push({ time: d, value: aIv <= 2 ? aIv * 100 : aIv });
      }
      const cIv = toNum(r.cm_30d_atm_iv);
      if (cIv !== null) {
        cm30Iv.push({ time: d, value: cIv <= 2 ? cIv * 100 : cIv });
      }
      const sk = toNum(r.cm_30d_skew_25d) ?? toNum(r.target_skew_25d) ?? toNum(r.skew);
      if (sk !== null) {
        skew.push({ time: d, value: sk * 100 });
      }
      const ts = toNum(r.term_slope);
      if (ts !== null) {
        termSlope.push({ time: d, value: ts * 100 });
      }
      const bp = toNum(r.near_fut_basis_pct) ?? toNum(r.basis);
      if (bp !== null) {
        basisPct.push({ time: d, value: bp * 100 });
      }
      const pcr = toNum(r.pcr_oi) ?? toNum(r.near_expiry_pcr_oi) ?? toNum(r.pcr);
      if (pcr !== null) {
        pcrOi.push({ time: d, value: pcr });
      }
      const vx = toNum(r.india_vix);
      if (vx !== null) {
        vixPts.push({ time: d, value: vx });
      }
      const reg = typeof r.fut_oi_buildup_regime === "string" ? r.fut_oi_buildup_regime : null;
      if (reg) {
        regimes.push({ date: d, regime: reg });
      }
      const src = typeof r.forward_source === "string" ? r.forward_source : null;
      if (src) {
        const yr = d.slice(0, 4);
        const rec = fwdByYear.get(yr) ?? {};
        rec[src] = (rec[src] ?? 0) + 1;
        fwdByYear.set(yr, rec);
      }
    }
    return { atmIv, cm30Iv, skew, termSlope, basisPct, pcrOi, vixPts, regimes, fwdByYear };
  }, [rows]);

  const vixCheck = useMemo(
    () => computeVixAgreement(rows, weakCorrThreshold),
    [rows, weakCorrThreshold],
  );

  const fwdSources = useMemo(() => {
    const s = new Set<string>();
    for (const rec of seriesData.fwdByYear.values()) {
      for (const k of Object.keys(rec)) {
        s.add(k);
      }
    }
    return Array.from(s).sort();
  }, [seriesData.fwdByYear]);

  const fwdYears = useMemo(
    () => Array.from(seriesData.fwdByYear.keys()).sort(),
    [seriesData.fwdByYear],
  );

  const fwdOption = useMemo(
    () => ({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 2, textStyle: { color: "#b4c1d1", fontSize: 10 } },
      grid: { left: 48, right: 16, top: 34, bottom: 28 },
      xAxis: {
        type: "category",
        data: fwdYears,
        axisLabel: { color: "#b4c1d1", fontSize: 10 },
        axisLine: { lineStyle: { color: "#344358" } },
      },
      yAxis: {
        type: "value",
        name: "Days",
        nameTextStyle: { color: "#7f91a8", fontSize: 10 },
        axisLabel: { color: "#7f91a8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#263140" } },
      },
      series: fwdSources.map((src, i) => ({
        name: src,
        type: "bar",
        stack: "fwd",
        itemStyle: { color: ["#5b9cf5", "#2cb5b0", "#e08d38", "#c4a0f5"][i % 4] },
        data: fwdYears.map((yr) => seriesData.fwdByYear.get(yr)?.[src] ?? 0),
      })),
    }),
    [fwdSources, fwdYears, seriesData.fwdByYear],
  );

  const regimeStripOption = useMemo(() => {
    const names = Array.from(new Set(seriesData.regimes.map((r) => r.regime))).sort();
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        formatter: (p: unknown) => {
          const item = p as { name?: string; seriesName?: string };
          return `${item.name ?? ""}: ${item.seriesName ?? ""}`;
        },
      },
      legend: { top: 0, textStyle: { color: "#b4c1d1", fontSize: 10 } },
      grid: { left: 48, right: 16, top: 28, bottom: 24 },
      xAxis: {
        type: "category",
        data: seriesData.regimes.map((r) => r.date),
        axisLabel: { color: "#7f91a8", fontSize: 9 },
        axisLine: { lineStyle: { color: "#344358" } },
      },
      yAxis: { type: "value", max: 1, show: false },
      series: names.map((nm) => ({
        name: nm,
        type: "bar",
        stack: "reg",
        barCategoryGap: "0%",
        itemStyle: { color: REGIME_COLORS[nm] ?? "#7f91a8" },
        data: seriesData.regimes.map((r) => (r.regime === nm ? 1 : 0)),
      })),
    };
  }, [seriesData.regimes]);

  if (featuresQ.isError) {
    return (
      <ErrorPanel
        title="Failed to load market structure features"
        error={featuresQ.error}
        onRetry={() => void featuresQ.refetch()}
      />
    );
  }

  return (
    <div data-testid="market-structure-page">
      <div className="page-header">
        <h1 className="page-title">Market Structure</h1>
        <div className="page-meta">
          <label className="control-group">
            <span className="control-label">Weak VIX Δ-corr threshold</span>
            <input
              aria-label="Weak daily change correlation threshold"
              type="number"
              min={0}
              max={1}
              step={0.05}
              className="num-input"
              value={weakCorrThreshold}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v) && v >= 0 && v <= 1) {
                  setWeakCorrThreshold(v);
                }
              }}
            />
          </label>
          <span className="tabular">n = {rows.length} days</span>
        </div>
      </div>

      {featuresQ.isLoading ? (
        <div className="empty-state">Loading daily features…</div>
      ) : !featuresQ.data?.available || rows.length === 0 ? (
        <div className="empty-state">
          <h3>No daily features Parquet configured for this run</h3>
          <p style={{ margin: 0 }}>
            {featuresQ.data?.empty_state_message ??
              "Point features_path in configs/dashboard/runs.yaml at your silver daily_features dataset to inspect skew, term slope, basis, PCR, OI regime, and India VIX agreement."}
          </p>
        </div>
      ) : (
        <div className="chart-stack">
          <ChartFrame
            title="ATM IV, Constant-Maturity 30D IV & India VIX"
            subtitle="All series plotted strictly at their own trade date."
            height={230}
            series={[
              {
                id: "atm_iv",
                label: "ATM IV %",
                color: "#5b9cf5",
                lineWidth: 2,
                data: seriesData.atmIv,
                formatValue: (v) => formatPct(v, { decimals: 2 }),
              },
              {
                id: "cm30_iv",
                label: "CM30D IV %",
                color: "#2cb5b0",
                lineWidth: 2,
                lineStyle: "dashed",
                data: seriesData.cm30Iv,
                formatValue: (v) => formatPct(v, { decimals: 2 }),
              },
              {
                id: "india_vix",
                label: "India VIX",
                color: "#e08d38",
                lineWidth: 1,
                lineStyle: "dotted",
                data: seriesData.vixPts,
                formatValue: (v) => v.toFixed(2),
              },
            ]}
            palette={palette}
            syncDate={syncDate}
            onSyncDateChange={setSyncDate}
            csvFilename={`${activeRun.id}_iv_vix.csv`}
            csvRows={rows}
          />

          <div className="two-col">
            <ChartFrame
              title="ATM IV − India VIX Difference (vol pts)"
              subtitle={`Level r=${vixCheck.overall.levelCorr?.toFixed(3) ?? "—"} | Daily Δ r=${vixCheck.overall.diffCorr?.toFixed(3) ?? "—"} | Mean gap=${vixCheck.overall.meanGapPts?.toFixed(2) ?? "—"} | RMSE=${vixCheck.overall.rmsePts?.toFixed(2) ?? "—"} (n=${vixCheck.overall.nDays}d)`}
              height={180}
              series={[
                {
                  id: "vix_diff",
                  label: "IV − VIX",
                  color: "#c4a0f5",
                  lineWidth: 1,
                  data: vixCheck.diffSeries,
                  formatValue: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} pts`,
                },
              ]}
              horizontalLines={[{ value: 0, color: "#7f91a8", label: "0" }]}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              csvFilename={`${activeRun.id}_iv_vix_diff.csv`}
              csvRows={vixCheck.diffSeries.map((p) => ({ trade_date: p.time, iv_minus_vix: p.value }))}
            />

            <ChartFrame
              title="25-Delta Skew & Term-Structure Slope"
              height={180}
              series={[
                {
                  id: "skew_25d",
                  label: "25d Skew (%)",
                  color: "#5b9cf5",
                  lineWidth: 2,
                  data: seriesData.skew,
                  formatValue: (v) => formatPct(v, { decimals: 2 }),
                },
                {
                  id: "term_slope",
                  label: "Term Slope (%)",
                  color: "#f0b35e",
                  lineWidth: 1,
                  lineStyle: "dashed",
                  data: seriesData.termSlope,
                  formatValue: (v) => formatPct(v, { decimals: 2 }),
                },
              ]}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              csvFilename={`${activeRun.id}_skew_term.csv`}
              csvRows={rows}
            />
          </div>

          <div className="two-col">
            <ChartFrame
              title="Near Futures Basis (% of Spot)"
              height={170}
              series={[
                {
                  id: "fut_basis",
                  label: "Basis (%)",
                  color: "#2cb5b0",
                  lineWidth: 2,
                  data: seriesData.basisPct,
                  formatValue: (v) => formatPct(v, { decimals: 3, signed: true }),
                },
              ]}
              horizontalLines={[{ value: 0, color: "#7f91a8", label: "0" }]}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              csvFilename={`${activeRun.id}_basis.csv`}
              csvRows={rows}
            />
            <ChartFrame
              title="Put-Call Ratio (OI)"
              height={170}
              series={[
                {
                  id: "pcr_oi",
                  label: "PCR (OI)",
                  color: "#e08d38",
                  lineWidth: 2,
                  data: seriesData.pcrOi,
                  formatValue: (v) => v.toFixed(3),
                },
              ]}
              horizontalLines={[{ value: 1, color: "#7f91a8", label: "1.0" }]}
              palette={palette}
              syncDate={syncDate}
              onSyncDateChange={setSyncDate}
              csvFilename={`${activeRun.id}_pcr.csv`}
              csvRows={rows}
            />
          </div>

          <EChartFrame
            title="Futures OI Buildup Regime Strip"
            subtitle="Daily classification: LONG_BUILDUP, SHORT_BUILDUP, SHORT_COVERING, LONG_UNWINDING."
            height={140}
            option={regimeStripOption}
            isEmpty={seriesData.regimes.length === 0}
            csvFilename={`${activeRun.id}_oi_regime.csv`}
            csvRows={seriesData.regimes.map((r) => ({ trade_date: r.date, regime: r.regime }))}
          />

          <div className="two-col">
            <section className="panel" aria-label="India VIX agreement by year">
              <div className="panel-header">
                <h2 className="panel-title">India VIX vs ATM IV Agreement by Year</h2>
                <span className="pill tabular">weak &lt; {weakCorrThreshold.toFixed(2)}</span>
              </div>
              {vixCheck.byYear.length === 0 ? (
                <div className="empty-state" style={{ margin: 12 }}>
                  India VIX column unavailable in features dataset.
                </div>
              ) : (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Year</th>
                        <th className="num">Days</th>
                        <th className="num">Level r</th>
                        <th className="num">Daily Δ r</th>
                        <th className="num">Mean Gap</th>
                        <th className="num">RMSE</th>
                        <th>Note</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vixCheck.byYear.map((yr) => (
                        <tr key={yr.year} className={yr.isWeak ? "row-selected" : undefined}>
                          <td className="tabular">{yr.year}</td>
                          <td className="num">{yr.nDays}</td>
                          <td className="num">{yr.levelCorr?.toFixed(3) ?? "—"}</td>
                          <td className={`num ${yr.isWeak ? "text-loss" : ""}`}>
                            {yr.diffCorr?.toFixed(3) ?? "—"}
                          </td>
                          <td className="num">
                            {yr.meanGapPts !== null
                              ? `${yr.meanGapPts >= 0 ? "+" : ""}${yr.meanGapPts.toFixed(2)}`
                              : "—"}
                          </td>
                          <td className="num">{yr.rmsePts?.toFixed(2) ?? "—"}</td>
                          <td>
                            {yr.isWeak ? (
                              <span className="pill pill-warn">noisy IV?</span>
                            ) : (
                              <span className="text-muted">OK</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <EChartFrame
              title="Forward-Source Mix by Year"
              subtitle="Daily count of forward price source (FUTIDX / PCP_IMPLIED / CARRY)."
              height={240}
              option={fwdOption}
              isEmpty={fwdYears.length === 0}
              csvFilename={`${activeRun.id}_forward_source_mix.csv`}
              csvRows={fwdYears.map((yr) => ({
                year: yr,
                ...(seriesData.fwdByYear.get(yr) ?? {}),
              }))}
            />
          </div>
        </div>
      )}
    </div>
  );
}
