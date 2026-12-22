import type {
  EquityPoint,
  GreekAttributionItem,
  LegCostRow,
  TradeSummaryRow,
} from "../api/types";

const TRADING_DAYS_PER_YEAR = 252;

/** Underwater drawdown series in percent (0 at peak, negative below peak). */
export function computeDrawdownPctSeries(equityValues: number[]): number[] {
  let runningMax = -Infinity;
  return equityValues.map((eq) => {
    if (!Number.isFinite(eq)) {
      return 0;
    }
    if (eq > runningMax) {
      runningMax = eq;
    }
    if (runningMax <= 0) {
      return 0;
    }
    return 100 * (eq / runningMax - 1);
  });
}

/** Daily simple returns derived from equity curve points for the selected mode. */
export function computeDailyReturnsFromEquity(
  points: EquityPoint[],
  mode: "net" | "gross",
): { trade_date: string; ret: number | null; equity: number | null }[] {
  const out: { trade_date: string; ret: number | null; equity: number | null }[] = [];
  let prevEq: number | null = null;

  for (let i = 0; i < points.length; i += 1) {
    const pt = points[i];
    if (!pt) {
      continue;
    }
    const eq = mode === "net" ? pt.equity_net_inr : pt.equity_gross_inr;
    const pnl = mode === "net" ? pt.daily_net_pnl_inr : pt.daily_gross_pnl_inr;
    let ret: number | null = null;
    if (eq !== null && Number.isFinite(eq)) {
      const denom = i === 0 && pnl !== null ? eq - pnl : prevEq;
      if (denom !== null && Number.isFinite(denom) && denom > 0) {
        ret = (eq - denom) / denom;
      }
      prevEq = eq;
    }
    out.push({ trade_date: pt.trade_date, ret, equity: eq });
  }
  return out;
}

/** Annualized rolling Sharpe ratio using sample std (ddof=1). */
export function computeRollingSharpe(
  dailyReturns: (number | null)[],
  windowDays: number,
): (number | null)[] {
  const n = dailyReturns.length;
  const out: (number | null)[] = new Array<number | null>(n).fill(null);
  if (windowDays < 2 || n < windowDays) {
    return out;
  }
  const sqrtAnn = Math.sqrt(TRADING_DAYS_PER_YEAR);
  for (let i = windowDays - 1; i < n; i += 1) {
    let sum = 0;
    let count = 0;
    const vals: number[] = [];
    for (let j = i - windowDays + 1; j <= i; j += 1) {
      const v = dailyReturns[j];
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        sum += v;
        count += 1;
        vals.push(v);
      }
    }
    if (count < Math.max(2, Math.floor(windowDays * 0.8))) {
      continue;
    }
    const mean = sum / count;
    let sq = 0;
    for (const v of vals) {
      const d = v - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / (count - 1));
    if (std > 1e-12) {
      out[i] = (sqrtAnn * mean) / std;
    }
  }
  return out;
}

/** Rolling peak-to-trough max drawdown in percent over trailing ``windowDays``. */
export function computeRollingMaxDrawdownPct(
  equityValues: (number | null)[],
  windowDays: number,
): (number | null)[] {
  const n = equityValues.length;
  const out: (number | null)[] = new Array<number | null>(n).fill(null);
  if (windowDays < 2 || n < windowDays) {
    return out;
  }
  for (let i = windowDays - 1; i < n; i += 1) {
    let peak = -Infinity;
    let worstDd = 0;
    let validCount = 0;
    for (let j = i - windowDays + 1; j <= i; j += 1) {
      const eq = equityValues[j];
      if (eq === null || eq === undefined || !Number.isFinite(eq)) {
        continue;
      }
      validCount += 1;
      if (eq > peak) {
        peak = eq;
      }
      if (peak > 0) {
        const dd = 100 * (eq / peak - 1);
        if (dd < worstDd) {
          worstDd = dd;
        }
      }
    }
    if (validCount >= 2) {
      out[i] = worstDd;
    }
  }
  return out;
}

/** Normalize a comparison equity series to the primary run's starting capital. */
export function normalizeComparisonEquity(
  primaryPoints: EquityPoint[],
  comparePoints: EquityPoint[],
  mode: "net" | "gross",
): { time: string; value: number }[] {
  const pick = (p: EquityPoint) => (mode === "net" ? p.equity_net_inr : p.equity_gross_inr);
  const pBasePt = primaryPoints.find((p) => {
    const v = pick(p);
    return v !== null && Number.isFinite(v) && v > 0;
  });
  const cBasePt = comparePoints.find((p) => {
    const v = pick(p);
    return v !== null && Number.isFinite(v) && v > 0;
  });
  if (!pBasePt || !cBasePt) {
    return [];
  }
  const pBase = pick(pBasePt);
  const cBase = pick(cBasePt);
  if (pBase === null || cBase === null || cBase <= 0) {
    return [];
  }
  const scale = pBase / cBase;
  const out: { time: string; value: number }[] = [];
  for (const pt of comparePoints) {
    const v = pick(pt);
    if (v !== null && Number.isFinite(v)) {
      out.push({ time: pt.trade_date, value: v * scale });
    }
  }
  return out;
}

export interface HistogramBin {
  label: string;
  min: number;
  max: number;
  count: number;
  isGain: boolean;
}

/** Bucket daily net/gross PnL values into fixed-width histogram bins for ECharts. */
export function buildDailyPnlHistogram(
  points: EquityPoint[],
  mode: "net" | "gross",
  binCount = 24,
): HistogramBin[] {
  const values: number[] = [];
  for (const pt of points) {
    const v = mode === "net" ? pt.daily_net_pnl_inr : pt.daily_gross_pnl_inr;
    if (v !== null && Number.isFinite(v)) {
      values.push(v);
    }
  }
  if (values.length === 0) {
    return [];
  }
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  if (Math.abs(maxVal - minVal) < 1e-9) {
    return [
      {
        label: `₹${Math.round(minVal).toLocaleString("en-IN")}`,
        min: minVal,
        max: maxVal,
        count: values.length,
        isGain: minVal >= 0,
      },
    ];
  }
  const effBins = Math.max(4, Math.min(binCount, values.length));
  const width = (maxVal - minVal) / effBins;
  const counts = new Array<number>(effBins).fill(0);
  for (const v of values) {
    const rawIdx = Math.floor((v - minVal) / width);
    const idx = Math.max(0, Math.min(effBins - 1, rawIdx));
    counts[idx] = (counts[idx] ?? 0) + 1;
  }
  return counts.map((count, idx) => {
    const lo = minVal + idx * width;
    const hi = lo + width;
    const mid = 0.5 * (lo + hi);
    return {
      label: `₹${Math.round(mid).toLocaleString("en-IN")}`,
      min: lo,
      max: hi,
      count,
      isGain: mid >= 0,
    };
  });
}

export interface ExtremePnlDay {
  trade_date: string;
  pnl_inr: number;
  open_position_id: string | null;
  underlying_spot: number | null;
}

/** Return top-N gain and top-N loss days with the trade that was open on each date. */
export function getExtremePnlDays(
  points: EquityPoint[],
  mode: "net" | "gross",
  topN = 5,
): { best: ExtremePnlDay[]; worst: ExtremePnlDay[] } {
  const rows: ExtremePnlDay[] = [];
  for (const pt of points) {
    const v = mode === "net" ? pt.daily_net_pnl_inr : pt.daily_gross_pnl_inr;
    if (v !== null && Number.isFinite(v)) {
      rows.push({
        trade_date: pt.trade_date,
        pnl_inr: v,
        open_position_id: pt.open_position_id,
        underlying_spot: pt.underlying_spot,
      });
    }
  }
  const sortedDesc = [...rows].sort((a, b) => b.pnl_inr - a.pnl_inr);
  const sortedAsc = [...rows].sort((a, b) => a.pnl_inr - b.pnl_inr);
  return {
    best: sortedDesc.filter((r) => r.pnl_inr > 0).slice(0, topN),
    worst: sortedAsc.filter((r) => r.pnl_inr < 0).slice(0, topN),
  };
}

export interface WaterfallReconciliation {
  partsSum: number;
  netTotal: number;
  diff: number;
  isMismatch: boolean;
}

/** Check whether Greek + residual + cost attribution items sum to net PnL within rounding. */
export function reconcileWaterfall(
  items: GreekAttributionItem[],
  toleranceInr = 1.0,
): WaterfallReconciliation {
  let partsSum = 0;
  let netTotal = 0;
  for (const item of items) {
    if (item.component === "net_pnl") {
      netTotal = item.value_inr;
    } else {
      partsSum += item.value_inr;
    }
  }
  const diff = partsSum - netTotal;
  return {
    partsSum,
    netTotal,
    diff,
    isMismatch: Math.abs(diff) > toleranceInr,
  };
}

export interface ResidualShareResult {
  residualInr: number;
  grossInr: number;
  sharePct: number | null;
  exceedsThreshold: boolean;
}

/** Compute |residual| / |gross| share and flag when it exceeds ``thresholdPct``. */
export function computeResidualShare(
  totals: Record<string, number>,
  thresholdPct = 25,
): ResidualShareResult {
  const residualInr = totals.residual_pnl_inr ?? 0;
  const grossInr =
    totals.gross_pnl_inr ??
    (totals.net_pnl_inr ?? 0) -
      (totals.explicit_charges_inr ?? 0) -
      (totals.slippage_inr ?? 0);
  if (Math.abs(grossInr) < 1e-6) {
    return { residualInr, grossInr, sharePct: null, exceedsThreshold: false };
  }
  const sharePct = (100 * Math.abs(residualInr)) / Math.abs(grossInr);
  return {
    residualInr,
    grossInr,
    sharePct,
    exceedsThreshold: sharePct > thresholdPct,
  };
}

/** Short-straddle PnL targets: +50% of credit received; stop at 2x credit (-100% of credit). */
export function computeTradeTargets(trade: TradeSummaryRow): {
  profitTargetPnlInr: number | null;
  stopLossPnlInr: number | null;
  creditBasisInr: number | null;
} {
  const credit = trade.initial_credit_exec_inr ?? trade.initial_credit_ref_inr;
  if (credit === null || !Number.isFinite(credit) || credit <= 0) {
    return { profitTargetPnlInr: null, stopLossPnlInr: null, creditBasisInr: null };
  }
  return {
    profitTargetPnlInr: 0.5 * credit,
    stopLossPnlInr: -1.0 * credit,
    creditBasisInr: credit,
  };
}

/** Extract concise strike summary from trade legs or fall back to ATM strike. */
export function extractStrikesLabel(trade: TradeSummaryRow, legs: LegCostRow[]): string {
  const entryStrikes = new Set<string>();
  const strikeRe = /(\d{4,6})\s*(CE|PE)$/i;
  for (const leg of legs) {
    if (leg.instrument_type === "OPTIDX" && (leg.trade_tag ?? "").startsWith("ENTRY")) {
      const m = strikeRe.exec(leg.contract_symbol.trim());
      if (m && m[1] && m[2]) {
        entryStrikes.add(`${m[1]} ${m[2].toUpperCase()}`);
      }
    }
  }
  if (entryStrikes.size > 0) {
    return Array.from(entryStrikes).sort().join(" / ");
  }
  if (trade.atm_strike !== null) {
    return `${trade.atm_strike.toLocaleString("en-IN")} CE/PE`;
  }
  return "—";
}

/** Honest derived quote-source indicator from cost_breakdown columns. */
export function deriveQuoteSourceLabel(leg: LegCostRow): string {
  const ch = leg.execution_channel ?? "REF";
  if (Math.abs(leg.slippage_inr) > 1e-6) {
    return `${ch} · settle + proxy spread`;
  }
  return `${ch} · reference/settle`;
}

export function sumLegCostTotals(legs: LegCostRow[]): {
  brokerage_inr: number;
  stt_inr: number;
  exchange_txn_inr: number;
  sebi_turnover_inr: number;
  stamp_duty_inr: number;
  gst_inr: number;
  slippage_inr: number;
  total_charges_inr: number;
  total_cost_with_slippage_inr: number;
} {
  return legs.reduce(
    (acc, leg) => ({
      brokerage_inr: acc.brokerage_inr + leg.brokerage_inr,
      stt_inr: acc.stt_inr + leg.stt_inr,
      exchange_txn_inr: acc.exchange_txn_inr + leg.exchange_txn_inr,
      sebi_turnover_inr: acc.sebi_turnover_inr + leg.sebi_turnover_inr,
      stamp_duty_inr: acc.stamp_duty_inr + leg.stamp_duty_inr,
      gst_inr: acc.gst_inr + leg.gst_inr,
      slippage_inr: acc.slippage_inr + leg.slippage_inr,
      total_charges_inr: acc.total_charges_inr + leg.total_charges_inr,
      total_cost_with_slippage_inr:
        acc.total_cost_with_slippage_inr + leg.total_cost_with_slippage_inr,
    }),
    {
      brokerage_inr: 0,
      stt_inr: 0,
      exchange_txn_inr: 0,
      sebi_turnover_inr: 0,
      stamp_duty_inr: 0,
      gst_inr: 0,
      slippage_inr: 0,
      total_charges_inr: 0,
      total_cost_with_slippage_inr: 0,
    },
  );
}

function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) {
    return "";
  }
  const str = String(value);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function exportRowsToCsv(
  filename: string,
  rows: Record<string, string | number | boolean | null | undefined>[],
): void {
  if (rows.length === 0 || typeof document === "undefined") {
    return;
  }
  const first = rows[0];
  if (!first) {
    return;
  }
  const headers = Object.keys(first);
  const lines = [
    headers.map(escapeCsvCell).join(","),
    ...rows.map((r) => headers.map((h) => escapeCsvCell(r[h])).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
