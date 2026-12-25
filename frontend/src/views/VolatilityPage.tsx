import { useMemo, useState } from "react";
import { useRunFeaturesQuery, useRunForecastsQuery, useRunSummaryQuery } from "../api/hooks";
import type { RunListItem } from "../api/types";
import { ChartFrame, type ChartSeriesSpec } from "../components/ChartFrame";
import { ErrorPanel } from "../components/ErrorPanel";
import { LiveVolatilityPanel } from "../components/LiveVolatilityPanel";
import { useDashboardStore } from "../store/useDashboardStore";
import { resolveDateFilterForPreset } from "../utils/dateRange";
import { formatPct, formatRatio } from "../utils/format";
import {
  alignForecastsAtMadeDate,
  buildFoldShadeBands,
  buildForecastErrorAtOutcomeDate,
} from "../utils/strategyCharts";

export interface VolatilityPageProps {
  activeRun: RunListItem;
}

const VOL_FEATURE_COLS = ["atm_iv", "cm_30d_atm_iv", "rv_5d", "rv_21d", "iv_rv_spread"];

function num(row: Record<string, string | number | boolean | null>, key: string): number | null {
  const val = row[key];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

export function VolatilityPage({ activeRun }: VolatilityPageProps) {
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);

  const [spreadThresholdPct, setSpreadThresholdPct] = useState<number>(2.0);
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

  const forecastsQ = useRunForecastsQuery(activeRun.id, dateFilter);
  const featuresQ = useRunFeaturesQuery(activeRun.id, dateFilter, VOL_FEATURE_COLS);

  const forecastPoints = useMemo(() => forecastsQ.data?.points ?? [], [forecastsQ.data?.points]);
  const folds = useMemo(() => forecastsQ.data?.folds ?? [], [forecastsQ.data?.folds]);
  const featureRows = useMemo(() => featuresQ.data?.rows ?? [], [featuresQ.data?.rows]);

  const foldBands = useMemo(
    () =>
      buildFoldShadeBands(
        folds,
        summary?.holdout_start ?? activeRun.holdout_start,
        summary?.holdout_end ?? activeRun.holdout_end,
        forecastsQ.data?.purge_days ?? null,
        forecastsQ.data?.embargo_days ?? null,
      ),
    [folds, summary, activeRun, forecastsQ.data?.purge_days, forecastsQ.data?.embargo_days],
  );

  const volSeries: ChartSeriesSpec[] = useMemo(() => {
    const out: ChartSeriesSpec[] = [];
    const atm = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "atm_iv") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));
    const rv21 = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "rv_21d") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));
    const madeFc = alignForecastsAtMadeDate(forecastPoints);
    const realized = forecastPoints
      .filter((p) => p.y_true !== null)
      .map((p) => ({ time: p.date, value: (p.y_true as number) * 100 }));

    if (atm.length > 0) {
      out.push({
        id: "atm_iv",
        label: "ATM IV (%)",
        color: "#6ca6e8",
        lineWidth: 2,
        data: atm,
        formatValue: (v) => formatPct(v),
      });
    }
    if (rv21.length > 0) {
      out.push({
        id: "rv_21d",
        label: "Trailing RV 21d (%)",
        color: "#e3913b",
        lineWidth: 1,
        data: rv21,
        formatValue: (v) => formatPct(v),
      });
    } else if (realized.length > 0) {
      out.push({
        id: "y_true",
        label: "Realized horizon RV (%)",
        color: "#e3913b",
        lineWidth: 1,
        data: realized,
        formatValue: (v) => formatPct(v),
      });
    }
    if (madeFc.length > 0) {
      out.push({
        id: "har_rv_made",
        label: "HAR-RV forecast (date MADE)",
        color: "#2cb5b0",
        lineWidth: 2,
        data: madeFc.map((f) => ({ time: f.time, value: f.value * 100 })),
        formatValue: (v) => formatPct(v),
      });
    }
    return out;
  }, [featureRows, forecastPoints]);

  const spreadSeries: ChartSeriesSpec[] = useMemo(() => {
    const spreadPts = featureRows
      .map((r) => ({ dt: r.trade_date, v: num(r, "iv_rv_spread") }))
      .filter((x): x is { dt: string; v: number } => typeof x.dt === "string" && x.v !== null)
      .map((x) => ({ time: x.dt, value: x.v * 100 }));
    if (spreadPts.length === 0) return [];
    return [
      {
        id: "iv_rv_spread",
        label: "IV − RV spread (vol pts)",
        color: "#6ca6e8",
        lineWidth: 2,
        data: spreadPts,
        formatValue: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} pts`,
      },
    ];
  }, [featureRows]);

  const errorPts = useMemo(
    () => buildForecastErrorAtOutcomeDate(forecastPoints, 21),
    [forecastPoints],
  );

  const errorSeries: ChartSeriesSpec[] = useMemo(() => {
    if (errorPts.length === 0) return [];
    const rmsePts = errorPts
      .filter((p) => p.rollingRmse !== null)
      .map((p) => ({ time: p.time, value: (p.rollingRmse as number) * 100 }));
    const qlikePts = errorPts
      .filter((p) => p.rollingQlike !== null)
      .map((p) => ({ time: p.time, value: (p.rollingQlike as number) * 100 }));
    return [
      {
        id: "fc_minus_realized",
        label: "Forecast − Realized (pts)",
        color: "#e3913b",
        lineWidth: 1,
        data: errorPts.map((p) => ({ time: p.time, value: p.forecastMinusRealized * 100 })),
        formatValue: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} pts`,
      },
      {
        id: "rolling_rmse",
        label: "Rolling RMSE 21d (pts)",
        color: "#6ca6e8",
        lineWidth: 2,
        data: rmsePts,
        formatValue: (v) => `${v.toFixed(2)} pts`,
      },
      {
        id: "rolling_qlike",
        label: "Rolling QLIKE ×100",
        color: "#a894e6",
        lineWidth: 1,
        lineStyle: "dashed",
        data: qlikePts,
        formatValue: (v) => v.toFixed(2),
      },
    ];
  }, [errorPts]);

  const aggregateMetrics = useMemo(
    () =>
      (forecastsQ.data?.walk_forward_metrics ?? []).filter(
        (m) => m.scope.toUpperCase() === "AGGREGATE",
      ),
    [forecastsQ.data?.walk_forward_metrics],
  );

  return (
    <div data-testid="volatility-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Volatility forecast &amp; diagnostics</h1>
          <div className="text-muted" style={{ fontSize: 11 }}>
            VOLATILITY forecast (realized volatility level over horizon{" "}
            {forecastsQ.data?.label_horizon_days ?? "?"}d) — not a price-direction prediction.
          </div>
        </div>
        <div className="page-meta">
          <span>
            Folds: {folds.length} | Purge: {forecastsQ.data?.purge_days ?? "—"}d | Embargo:{" "}
            {forecastsQ.data?.embargo_days ?? "—"}d
          </span>
          <label className="control-group">
            <span className="control-label">IV−RV threshold (pts, IN-SAMPLE)</span>
            <input
              type="number"
              step={0.5}
              className="num-input"
              value={spreadThresholdPct}
              onChange={(ev) => setSpreadThresholdPct(Number(ev.target.value))}
            />
          </label>
        </div>
      </div>

      <div className="notice-bar" style={{ marginBottom: 12 }}>
        Honesty note: forecasts on the top chart are plotted strictly at the date MADE (as-of t).
        Realized forecast errors (forecast minus realized) are shown below at the date the outcome
        is actually known (t + horizon). No directional signals are derived from this model.
      </div>

      <LiveVolatilityPanel />

      {forecastsQ.isError && (
        <ErrorPanel
          title="Failed to load volatility forecasts"
          error={forecastsQ.error}
          onRetry={() => void forecastsQ.refetch()}
        />
      )}

      <div className="chart-stack">
        <ChartFrame
          title="IV vs RV vs HAR-RV volatility forecast (date MADE)"
          subtitle="Walk-forward folds alternate tint; purge/embargo gaps & holdout window shaded"
          height={260}
          series={volSeries}
          customShadeBands={foldBands}
          palette={palette}
          csvFilename={`${activeRun.id}_volatility_made.csv`}
          csvRows={forecastPoints.map((p) => ({
            date_made: p.date,
            fold_id: p.fold_id,
            rv_forecast: p.rv_forecast,
            y_true: p.y_true,
            outcome_known_date: p.outcome_known_date,
          }))}
          syncDate={syncDate}
          onSyncDateChange={setSyncDate}
          formatAxisValue={(v) => `${v.toFixed(1)}%`}
          emptyMessage="No HAR-RV forecasts found for this run."
        />

        <ChartFrame
          title="IV − RV spread (vol points)"
          subtitle={`Horizontal band: +${spreadThresholdPct.toFixed(1)} vol pt entry threshold (IN-SAMPLE display reference)`}
          height={170}
          series={spreadSeries}
          horizontalLines={[
            {
              value: spreadThresholdPct,
              color: "#2cb5b0",
              label: `Threshold +${spreadThresholdPct.toFixed(1)}`,
              dashed: true,
            },
            { value: 0, color: "#8f96a0", label: "Zero", dashed: true },
          ]}
          customShadeBands={foldBands}
          palette={palette}
          csvFilename={`${activeRun.id}_iv_rv_spread.csv`}
          csvRows={featureRows}
          syncDate={syncDate}
          onSyncDateChange={setSyncDate}
          formatAxisValue={(v) => `${v.toFixed(1)}`}
          emptyMessage="IV − RV spread requires a materialized daily_features.parquet configured for this run."
        />

        <ChartFrame
          title="Forecast error (forecast − realized) at outcome-known date"
          subtitle="Anchored at outcome_known_date (t + horizon) with 21d rolling RMSE & QLIKE"
          height={200}
          series={errorSeries}
          horizontalLines={[{ value: 0, color: "#8f96a0", label: "0 error", dashed: true }]}
          palette={palette}
          csvFilename={`${activeRun.id}_forecast_errors.csv`}
          csvRows={errorPts.map((p) => ({
            outcome_known_date: p.time,
            date_made: p.madeDate,
            forecast_minus_realized: p.forecastMinusRealized,
            rolling_rmse_21d: p.rollingRmse,
            rolling_qlike_21d: p.rollingQlike,
          }))}
          syncDate={syncDate}
          onSyncDateChange={setSyncDate}
          emptyMessage="No realized horizon outcomes available to score forecasts."
        />
      </div>

      <section className="panel" aria-label="HAR-RV vs baseline metrics">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Walk-forward aggregate model comparison</h2>
            <div className="text-muted" style={{ fontSize: 11 }}>
              HAR-RV vs EWMA vs naive baseline from stored walk_forward_metrics.parquet
            </div>
          </div>
        </div>
        {aggregateMetrics.length === 0 ? (
          <div className="empty-state" style={{ margin: 12 }}>
            No stored walk-forward comparison metrics available for this run.
          </div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">Fold obs</th>
                  <th className="num">RMSE</th>
                  <th className="num">QLIKE</th>
                  <th className="num">MZ Alpha</th>
                  <th className="num">MZ Beta</th>
                  <th className="num">MZ R²</th>
                  <th className="num">MZ Wald p</th>
                </tr>
              </thead>
              <tbody>
                {aggregateMetrics.map((m) => (
                  <tr key={`${m.scope}-${m.model_name}`}>
                    <td className="tabular">{m.model_name}</td>
                    <td className="num">{m.n_obs}</td>
                    <td className="num">{formatRatio(m.rmse, 5)}</td>
                    <td className="num">{formatRatio(m.qlike, 5)}</td>
                    <td className="num">{formatRatio(m.mz_alpha, 4)}</td>
                    <td className="num">{formatRatio(m.mz_beta, 4)}</td>
                    <td className="num">{formatRatio(m.mz_r2, 4)}</td>
                    <td className="num">{formatRatio(m.mz_wald_pvalue, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
