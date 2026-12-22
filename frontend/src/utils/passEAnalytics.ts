import type { EquityPoint, KillSwitchLimits } from "../api/types";

export interface HeatmapCell {
  xIdx: number;
  yIdx: number;
  ivRank: number;
  ivRv: number;
  stopMultiple: number;
  numTrades: number;
  netSharpe: number;
  netPnlInr: number;
  isBestCell: boolean;
  isUnreliable: boolean;
}

export interface HeatmapGridData {
  ivRankAxis: number[];
  ivRvAxis: number[];
  cells: HeatmapCell[];
}

export function toNum(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

/** Build IV Rank x IV-RV heatmap matrix for one stop multiple; flags trades < 30. */
export function buildHeatmapMatrix(
  rows: Record<string, unknown>[],
  stopMultiple: number,
  minReliableTrades = 30,
): HeatmapGridData {
  const subset = rows.filter((r) => Math.abs((toNum(r.stop_loss_multiple) ?? -1) - stopMultiple) < 1e-6);
  const ivRankAxis = Array.from(
    new Set(subset.map((r) => toNum(r.iv_rank_threshold)).filter((v): v is number => v !== null)),
  ).sort((a, b) => a - b);
  const ivRvAxis = Array.from(
    new Set(subset.map((r) => toNum(r.iv_rv_threshold)).filter((v): v is number => v !== null)),
  ).sort((a, b) => a - b);

  const cells: HeatmapCell[] = [];
  for (const r of subset) {
    const ivr = toNum(r.iv_rank_threshold);
    const ivrv = toNum(r.iv_rv_threshold);
    if (ivr === null || ivrv === null) {
      continue;
    }
    const trades = toNum(r.num_trades) ?? 0;
    cells.push({
      xIdx: ivRankAxis.indexOf(ivr),
      yIdx: ivRvAxis.indexOf(ivrv),
      ivRank: ivr,
      ivRv: ivrv,
      stopMultiple,
      numTrades: trades,
      netSharpe: toNum(r.net_sharpe) ?? 0,
      netPnlInr: toNum(r.net_total_pnl_inr) ?? 0,
      isBestCell: r.is_best_cell === true,
      isUnreliable: trades < minReliableTrades,
    });
  }
  return { ivRankAxis, ivRvAxis, cells };
}

export interface PlateauDiagnostic {
  hasChosenCell: boolean;
  chosenSharpe: number | null;
  chosenIvRank: number | null;
  chosenIvRv: number | null;
  chosenStop: number | null;
  chosenTrades: number | null;
  neighborCount: number;
  neighborMeanSharpe: number | null;
  sharpeGap: number | null;
  isNarrowPeak: boolean;
}

/** Compare the in-sample chosen cell's Sharpe against its immediate grid neighbors. */
export function computePlateauDiagnostic(
  rows: Record<string, unknown>[],
  peakGapThreshold = 0.25,
): PlateauDiagnostic {
  const chosen = rows.find((r) => r.is_best_cell === true);
  if (!chosen) {
    return {
      hasChosenCell: false,
      chosenSharpe: null,
      chosenIvRank: null,
      chosenIvRv: null,
      chosenStop: null,
      chosenTrades: null,
      neighborCount: 0,
      neighborMeanSharpe: null,
      sharpeGap: null,
      isNarrowPeak: false,
    };
  }
  const cStop = toNum(chosen.stop_loss_multiple) ?? 0;
  const cIvr = toNum(chosen.iv_rank_threshold) ?? 0;
  const cIvrv = toNum(chosen.iv_rv_threshold) ?? 0;
  const cSr = toNum(chosen.net_sharpe) ?? 0;
  const cTr = toNum(chosen.num_trades) ?? 0;

  const sameStop = rows.filter((r) => Math.abs((toNum(r.stop_loss_multiple) ?? -9) - cStop) < 1e-6);
  const ivrAxis = Array.from(
    new Set(sameStop.map((r) => toNum(r.iv_rank_threshold)).filter((v): v is number => v !== null)),
  ).sort((a, b) => a - b);
  const ivrvAxis = Array.from(
    new Set(sameStop.map((r) => toNum(r.iv_rv_threshold)).filter((v): v is number => v !== null)),
  ).sort((a, b) => a - b);

  const ci = ivrAxis.indexOf(cIvr);
  const cj = ivrvAxis.indexOf(cIvrv);
  const neighborSharpes: number[] = [];
  for (const r of sameStop) {
    const rIvr = toNum(r.iv_rank_threshold);
    const rIvrv = toNum(r.iv_rv_threshold);
    if (rIvr === null || rIvrv === null) {
      continue;
    }
    const ni = ivrAxis.indexOf(rIvr);
    const nj = ivrvAxis.indexOf(rIvrv);
    if (ni === ci && nj === cj) {
      continue;
    }
    if (Math.abs(ni - ci) <= 1 && Math.abs(nj - cj) <= 1) {
      const sr = toNum(r.net_sharpe);
      if (sr !== null) {
        neighborSharpes.push(sr);
      }
    }
  }
  if (neighborSharpes.length === 0) {
    return {
      hasChosenCell: true,
      chosenSharpe: cSr,
      chosenIvRank: cIvr,
      chosenIvRv: cIvrv,
      chosenStop: cStop,
      chosenTrades: cTr,
      neighborCount: 0,
      neighborMeanSharpe: null,
      sharpeGap: null,
      isNarrowPeak: false,
    };
  }
  const mean = neighborSharpes.reduce((a, b) => a + b, 0) / neighborSharpes.length;
  const gap = cSr - mean;
  return {
    hasChosenCell: true,
    chosenSharpe: cSr,
    chosenIvRank: cIvr,
    chosenIvRv: cIvrv,
    chosenStop: cStop,
    chosenTrades: cTr,
    neighborCount: neighborSharpes.length,
    neighborMeanSharpe: mean,
    sharpeGap: gap,
    isNarrowPeak: gap > peakGapThreshold,
  };
}

export interface BreakevenResult {
  hasCrossover: boolean;
  crossoverMultiplier: number | null;
  firstNegativeMultiplier: number | null;
}

/** Find multiplier crossover where net_total_pnl_inr turns negative via linear interpolation. */
export function findBreakevenSpread(rows: Record<string, unknown>[]): BreakevenResult {
  const pts = rows
    .map((r) => ({
      x: toNum(r.cost_multiplier),
      y: toNum(r.net_total_pnl_inr),
    }))
    .filter((p): p is { x: number; y: number } => p.x !== null && p.y !== null)
    .sort((a, b) => a.x - b.x);

  for (let i = 0; i < pts.length; i += 1) {
    const curr = pts[i];
    if (!curr) {
      continue;
    }
    if (curr.y < 0) {
      if (i > 0) {
        const prev = pts[i - 1];
        if (prev && prev.y >= 0 && Math.abs(prev.y - curr.y) > 1e-12) {
          const frac = prev.y / (prev.y - curr.y);
          return {
            hasCrossover: true,
            crossoverMultiplier: prev.x + frac * (curr.x - prev.x),
            firstNegativeMultiplier: curr.x,
          };
        }
      }
      return {
        hasCrossover: true,
        crossoverMultiplier: curr.x,
        firstNegativeMultiplier: curr.x,
      };
    }
  }
  return { hasCrossover: false, crossoverMultiplier: null, firstNegativeMultiplier: null };
}

export interface QualityCalendarBucket {
  date: string;
  status: "OK" | "DEGRADED";
  ivFailureRate: number;
  parityFlagged: boolean;
  duplicates: number;
  staleSettle: number;
  oiJumpOutliers: number;
}

export function bucketQualityCalendar(
  rows: Record<string, unknown>[],
): QualityCalendarBucket[] {
  return rows.map((r) => ({
    date: String(r.trade_date ?? ""),
    status: r.quality_gate_passed === true ? "OK" : "DEGRADED",
    ivFailureRate: toNum(r.iv_solver_failure_rate) ?? 0,
    parityFlagged: r.parity_flagged === true,
    duplicates: toNum(r.duplicate_contract_rows) ?? 0,
    staleSettle: toNum(r.stale_settle_rows) ?? 0,
    oiJumpOutliers: toNum(r.oi_jump_outlier_rows) ?? 0,
  }));
}

export interface SkippedDayBucket {
  period: string;
  counts: Record<string, number>;
  total: number;
}

export function computeSkippedDayBuckets(points: EquityPoint[]): {
  buckets: SkippedDayBucket[];
  reasons: string[];
  totals: Record<string, number>;
} {
  const byPeriod = new Map<string, Record<string, number>>();
  const reasonSet = new Set<string>();
  const totals: Record<string, number> = {};

  for (const pt of points) {
    const raw = pt.entry_skip_reason;
    if (!raw || !raw.trim()) {
      continue;
    }
    const reason = raw.trim();
    const ym = pt.trade_date.slice(0, 7);
    reasonSet.add(reason);
    totals[reason] = (totals[reason] ?? 0) + 1;
    const rec = byPeriod.get(ym) ?? {};
    rec[reason] = (rec[reason] ?? 0) + 1;
    byPeriod.set(ym, rec);
  }
  const reasons = Array.from(reasonSet).sort();
  const buckets = Array.from(byPeriod.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([period, counts]) => ({
      period,
      counts,
      total: Object.values(counts).reduce((a, b) => a + b, 0),
    }));
  return { buckets, reasons, totals };
}

export interface KillSwitchCheckResult {
  criterion: string;
  limitLabel: string;
  observedLabel: string;
  status: "PASS" | "BREACH" | "PENDING";
  note: string;
}

export interface PaperObservedStats {
  closedTrades: number;
  calendarWeeks: number;
  maxDrawdownPct: number;
  netPnlInr: number;
  consecutiveStopLosses: number;
  forcedMarginShortfalls: number;
  p75FutSpreadBps: number | null;
  p75OptSpreadBps: number | null;
}

/** Display-only pre-registered kill-switch evaluator with exact boundary checks. */
export function evaluateKillSwitches(
  limits: KillSwitchLimits,
  stats: PaperObservedStats,
): KillSwitchCheckResult[] {
  const hasMinTrades = stats.closedTrades >= limits.min_closed_trades;
  const results: KillSwitchCheckResult[] = [
    {
      criterion: "Minimum closed trades",
      limitLabel: `>= ${limits.min_closed_trades}`,
      observedLabel: `${stats.closedTrades}`,
      status: hasMinTrades ? "PASS" : "PENDING",
      note: hasMinTrades ? "Sample gate satisfied." : "Insufficient closed trades for conclusions.",
    },
    {
      criterion: "Maximum drawdown %",
      limitLabel: `<= ${limits.max_drawdown_pct.toFixed(1)}%`,
      observedLabel: `${stats.maxDrawdownPct.toFixed(2)}%`,
      status: stats.maxDrawdownPct > limits.max_drawdown_pct ? "BREACH" : "PASS",
      note: "Hard breach if strictly greater than limit.",
    },
    {
      criterion: "Spread-adjusted net PnL",
      limitLabel: `> ₹${limits.min_spread_adjusted_net_pnl_inr.toLocaleString("en-IN")}`,
      observedLabel: `₹${Math.round(stats.netPnlInr).toLocaleString("en-IN")}`,
      status: !hasMinTrades
        ? "PENDING"
        : stats.netPnlInr <= limits.min_spread_adjusted_net_pnl_inr
          ? "BREACH"
          : "PASS",
      note: "Evaluated once minimum closed trades reached.",
    },
    {
      criterion: "Consecutive stop losses",
      limitLabel: `< ${limits.max_consecutive_stop_losses}`,
      observedLabel: `${stats.consecutiveStopLosses}`,
      status:
        stats.consecutiveStopLosses >= limits.max_consecutive_stop_losses ? "BREACH" : "PASS",
      note: "Hard breach at or above threshold.",
    },
    {
      criterion: "Forced margin shortfalls",
      limitLabel: `<= ${limits.max_forced_margin_shortfalls}`,
      observedLabel: `${stats.forcedMarginShortfalls}`,
      status:
        stats.forcedMarginShortfalls > limits.max_forced_margin_shortfalls ? "BREACH" : "PASS",
      note: "Zero forced liquidations allowed by default.",
    },
  ];
  if (limits.max_p75_fut_spread_bps !== null) {
    results.push({
      criterion: "Calibrated P75 futures spread",
      limitLabel: `<= ${limits.max_p75_fut_spread_bps.toFixed(1)} bps`,
      observedLabel:
        stats.p75FutSpreadBps !== null ? `${stats.p75FutSpreadBps.toFixed(2)} bps` : "—",
      status:
        stats.p75FutSpreadBps === null
          ? "PENDING"
          : stats.p75FutSpreadBps > limits.max_p75_fut_spread_bps
            ? "BREACH"
            : "PASS",
      note: "Requires live L1 futures quote samples.",
    });
  }
  if (limits.max_p75_opt_spread_bps !== null) {
    results.push({
      criterion: "Calibrated P75 ATM option spread",
      limitLabel: `<= ${limits.max_p75_opt_spread_bps.toFixed(1)} bps`,
      observedLabel:
        stats.p75OptSpreadBps !== null ? `${stats.p75OptSpreadBps.toFixed(2)} bps` : "—",
      status:
        stats.p75OptSpreadBps === null
          ? "PENDING"
          : stats.p75OptSpreadBps > limits.max_p75_opt_spread_bps
            ? "BREACH"
            : "PASS",
      note: "Requires live L1 option quote samples.",
    });
  }
  return results;
}

export function pearsonCorr(xs: number[], ys: number[]): number | null {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) {
    return null;
  }
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i += 1) {
    sx += xs[i] ?? 0;
    sy += ys[i] ?? 0;
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = (xs[i] ?? 0) - mx;
    const dy = (ys[i] ?? 0) - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const denom = Math.sqrt(dx2 * dy2);
  return denom > 1e-12 ? num / denom : null;
}

export interface VixAgreementStats {
  nDays: number;
  levelCorr: number | null;
  diffCorr: number | null;
  meanGapPts: number | null;
  rmsePts: number | null;
}

export interface VixYearlyRow extends VixAgreementStats {
  year: string;
  isWeak: boolean;
}

export function computeVixAgreement(
  rows: Record<string, unknown>[],
  weakThreshold = 0.5,
): { overall: VixAgreementStats; byYear: VixYearlyRow[]; diffSeries: { time: string; value: number }[] } {
  const matched: { date: string; ivPct: number; vix: number }[] = [];
  for (const r of rows) {
    const ivRaw = toNum(r.atm_iv);
    const vix = toNum(r.india_vix);
    if (ivRaw !== null && vix !== null) {
      const ivPct = ivRaw <= 2 ? ivRaw * 100 : ivRaw;
      matched.push({ date: String(r.trade_date ?? ""), ivPct, vix });
    }
  }
  const calc = (pts: { ivPct: number; vix: number }[]): VixAgreementStats => {
    if (pts.length === 0) {
      return { nDays: 0, levelCorr: null, diffCorr: null, meanGapPts: null, rmsePts: null };
    }
    const ivs = pts.map((p) => p.ivPct);
    const vxs = pts.map((p) => p.vix);
    const gaps = pts.map((p) => p.ivPct - p.vix);
    const meanGapPts = gaps.reduce((a, b) => a + b, 0) / gaps.length;
    const rmsePts = Math.sqrt(gaps.reduce((a, g) => a + g * g, 0) / gaps.length);
    const dIv: number[] = [];
    const dVx: number[] = [];
    for (let i = 1; i < pts.length; i += 1) {
      const curr = pts[i];
      const prev = pts[i - 1];
      if (curr && prev) {
        dIv.push(curr.ivPct - prev.ivPct);
        dVx.push(curr.vix - prev.vix);
      }
    }
    return {
      nDays: pts.length,
      levelCorr: pearsonCorr(ivs, vxs),
      diffCorr: pearsonCorr(dIv, dVx),
      meanGapPts,
      rmsePts,
    };
  };

  const byYrMap = new Map<string, { ivPct: number; vix: number }[]>();
  for (const m of matched) {
    const yr = m.date.slice(0, 4);
    const arr = byYrMap.get(yr) ?? [];
    arr.push(m);
    byYrMap.set(yr, arr);
  }
  const byYear: VixYearlyRow[] = Array.from(byYrMap.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([year, pts]) => {
      const st = calc(pts);
      return {
        year,
        ...st,
        isWeak: st.diffCorr !== null && st.diffCorr < weakThreshold,
      };
    });

  return {
    overall: calc(matched),
    byYear,
    diffSeries: matched.map((m) => ({ time: m.date, value: m.ivPct - m.vix })),
  };
}

export interface ParsedMdTable {
  heading: string;
  headers: string[];
  rows: string[][];
}

/** Extract markdown tables preceded by headings (for audit-report lot scaling / spread sweeps). */
export function parseMarkdownTables(markdown: string): ParsedMdTable[] {
  const lines = markdown.split(/\r?\n/);
  const tables: ParsedMdTable[] = [];
  let lastHeading = "Report Table";
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i] ?? "";
    const trimmed = rawLine.trim();
    if (trimmed.startsWith("#")) {
      lastHeading = trimmed.replace(/^#+\s*/, "");
      i += 1;
      continue;
    }
    const nextLine = (lines[i + 1] ?? "").trim();
    if (trimmed.startsWith("|") && /^\|[\s:-]+\|/.test(nextLine)) {
      const splitRow = (line: string) =>
        line
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = splitRow(trimmed);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length) {
        const rowLine = (lines[i] ?? "").trim();
        if (!rowLine.startsWith("|")) {
          break;
        }
        rows.push(splitRow(rowLine));
        i += 1;
      }
      tables.push({ heading: lastHeading, headers, rows });
      continue;
    }
    i += 1;
  }
  return tables;
}
