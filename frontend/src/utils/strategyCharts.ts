import type {
  EquityPoint,
  FoldBoundary,
  ForecastPoint,
  LegCostRow,
  TradeSummaryRow,
} from "../api/types";
import type { PaletteMode } from "../store/urlState";

export type MarkerKind = "entry" | "exit" | "hedge";

export interface StrategyMarker {
  id: string;
  kind: MarkerKind;
  time: string; // STRICTLY fill date (t+1 for EOD backtests), NEVER signal date
  position: "aboveBar" | "belowBar";
  shape: "arrowUp" | "arrowDown" | "circle";
  color: string;
  text: string;
  size: 1 | 2;
  tradeId: string;
  signalDate: string;
  fillDate: string;
  exitReason: string | null;
  strike: number | null;
  creditInr: number | null;
  fillPrice: number | null;
  slippageInr: number | null;
  totalChargesInr: number | null;
  itemizedCharges: {
    brokerage: number;
    stt: number;
    exchangeTxn: number;
    sebi: number;
    stampDuty: number;
    gst: number;
  } | null;
  netPnlInr: number | null;
  tradeTag: string | null;
}

export interface ShadedBand {
  key: string;
  startDate: string;
  endDate: string;
  color: string;
  label: string;
  tradeId?: string;
}

export function getExitReasonColor(
  reason: string | null | undefined,
  palette: PaletteMode = "colorblind",
): string {
  const r = (reason ?? "").toUpperCase();
  if (palette === "colorblind") {
    if (r.includes("PROFIT")) return "#2cb5b0";
    if (r.includes("STOP")) return "#d95f02";
    if (r.includes("DTE")) return "#5b9cf5";
    if (r.includes("EXPIRY")) return "#9e86f0";
    if (r.includes("SHORTFALL") || r.includes("MARGIN")) return "#e6ab02";
    return "#94a3b8";
  }
  if (r.includes("PROFIT")) return "#36b37e";
  if (r.includes("STOP")) return "#e05d67";
  if (r.includes("DTE")) return "#5b9cf5";
  if (r.includes("EXPIRY")) return "#b491f8";
  if (r.includes("SHORTFALL") || r.includes("MARGIN")) return "#f0b35e";
  return "#94a3b8";
}

function isHedgeFillTag(tag: string | null | undefined): boolean {
  const upper = (tag ?? "").toUpperCase();
  return upper.includes("HEDGE") || upper.includes("ROLL");
}

function aggregateCharges(fills: LegCostRow[]) {
  if (fills.length === 0) {
    return null;
  }
  return fills.reduce(
    (acc, f) => ({
      brokerage: acc.brokerage + f.brokerage_inr,
      stt: acc.stt + f.stt_inr,
      exchangeTxn: acc.exchangeTxn + f.exchange_txn_inr,
      sebi: acc.sebi + f.sebi_turnover_inr,
      stampDuty: acc.stampDuty + f.stamp_duty_inr,
      gst: acc.gst + f.gst_inr,
    }),
    { brokerage: 0, stt: 0, exchangeTxn: 0, sebi: 0, stampDuty: 0, gst: 0 },
  );
}

/**
 * Build strategy chart markers anchored STRICTLY at actual fill date (never signal date).
 */
export function buildTradeMarkers(opts: {
  trades: TradeSummaryRow[];
  fills?: LegCostRow[];
  showHedges: boolean;
  palette: PaletteMode;
}): StrategyMarker[] {
  const { trades, fills = [], showHedges, palette } = opts;
  const entryColor = palette === "colorblind" ? "#5b9cf5" : "#60a5fa";
  const hedgeColor = palette === "colorblind" ? "#cbd5e1" : "#a3b8cc";

  const fillsByPosAndDate = new Map<string, LegCostRow[]>();
  const hedgeFillsByPos = new Map<string, LegCostRow[]>();
  for (const f of fills) {
    const posMatch = trades.find((t) => {
      if (f.leg_id) {
        return f.leg_id === t.position_id || f.leg_id.startsWith(`${t.position_id}-`);
      }
      return false;
    });
    const fallbackMatch =
      posMatch ??
      trades.find(
        (t) => f.fill_date >= t.entry_date && (t.exit_date ? f.fill_date <= t.exit_date : true),
      );
    const pid = fallbackMatch?.position_id ?? "";
    const key = `${pid}|${f.fill_date}`;
    const existing = fillsByPosAndDate.get(key) ?? [];
    existing.push(f);
    fillsByPosAndDate.set(key, existing);
    if (isHedgeFillTag(f.trade_tag) && pid) {
      const hList = hedgeFillsByPos.get(pid) ?? [];
      hList.push(f);
      hedgeFillsByPos.set(pid, hList);
    }
  }

  const markers: StrategyMarker[] = [];

  for (const t of trades) {
    const entryFills = (fillsByPosAndDate.get(`${t.position_id}|${t.entry_date}`) ?? []).filter(
      (f) => !isHedgeFillTag(f.trade_tag),
    );
    const entrySlip =
      entryFills.length > 0
        ? entryFills.reduce((s, f) => s + f.slippage_inr, 0)
        : t.slippage_inr;
    const entryCharges =
      entryFills.length > 0
        ? entryFills.reduce((s, f) => s + f.total_charges_inr, 0)
        : t.explicit_charges_inr;
    const entryFillPrice =
      entryFills.length > 0
        ? entryFills.reduce((s, f) => s + f.effective_fill_price, 0)
        : t.initial_credit_exec_inr != null && t.lot_size
          ? t.initial_credit_exec_inr / (t.lot_size * (t.lots ?? 1))
          : null;

    markers.push({
      id: `entry-${t.position_id}`,
      kind: "entry",
      time: t.entry_date, // Actual fill date (t+1), NEVER t.entry_signal_date
      position: "belowBar",
      shape: "arrowUp",
      color: entryColor,
      text: "E",
      size: 1,
      tradeId: t.position_id,
      signalDate: t.entry_signal_date,
      fillDate: t.entry_date,
      exitReason: null,
      strike: t.atm_strike,
      creditInr: t.initial_credit_exec_inr ?? t.initial_credit_ref_inr,
      fillPrice: entryFillPrice,
      slippageInr: entrySlip,
      totalChargesInr: entryCharges,
      itemizedCharges: aggregateCharges(entryFills),
      netPnlInr: null,
      tradeTag: "ENTRY",
    });

    if (t.exit_date) {
      const exitFills = (fillsByPosAndDate.get(`${t.position_id}|${t.exit_date}`) ?? []).filter(
        (f) => !isHedgeFillTag(f.trade_tag),
      );
      const exitSlip =
        exitFills.length > 0
          ? exitFills.reduce((s, f) => s + f.slippage_inr, 0)
          : t.slippage_inr;
      const exitCharges =
        exitFills.length > 0
          ? exitFills.reduce((s, f) => s + f.total_charges_inr, 0)
          : t.explicit_charges_inr;
      const exitFillPrice =
        exitFills.length > 0
          ? exitFills.reduce((s, f) => s + f.effective_fill_price, 0)
          : null;

      markers.push({
        id: `exit-${t.position_id}`,
        kind: "exit",
        time: t.exit_date,
        position: "aboveBar",
        shape: "arrowDown",
        color: getExitReasonColor(t.exit_reason, palette),
        text: "X",
        size: 1,
        tradeId: t.position_id,
        signalDate: t.exit_date,
        fillDate: t.exit_date,
        exitReason: t.exit_reason,
        strike: t.atm_strike,
        creditInr: t.initial_credit_exec_inr ?? t.initial_credit_ref_inr,
        fillPrice: exitFillPrice,
        slippageInr: exitSlip,
        totalChargesInr: exitCharges,
        itemizedCharges: aggregateCharges(exitFills),
        netPnlInr: t.net_pnl_inr,
        tradeTag: t.exit_reason ?? "EXIT",
      });
    }

    if (showHedges) {
      const hFills = hedgeFillsByPos.get(t.position_id) ?? [];
      for (const hf of hFills) {
        markers.push({
          id: `hedge-${hf.fill_id}`,
          kind: "hedge",
          time: hf.fill_date,
          position: "belowBar",
          shape: "circle",
          color: hedgeColor,
          text: "",
          size: 1,
          tradeId: t.position_id,
          signalDate: hf.signal_date,
          fillDate: hf.fill_date,
          exitReason: null,
          strike: null,
          creditInr: null,
          fillPrice: hf.effective_fill_price,
          slippageInr: hf.slippage_inr,
          totalChargesInr: hf.total_charges_inr,
          itemizedCharges: aggregateCharges([hf]),
          netPnlInr: null,
          tradeTag: hf.trade_tag,
        });
      }
    }
  }

  return markers.sort((a, b) => a.time.localeCompare(b.time));
}

export function buildTradeBands(trades: TradeSummaryRow[], palette: PaletteMode): ShadedBand[] {
  const winColor =
    palette === "colorblind" ? "rgba(44, 181, 176, 0.14)" : "rgba(54, 179, 126, 0.14)";
  const lossColor =
    palette === "colorblind" ? "rgba(224, 141, 56, 0.16)" : "rgba(224, 93, 103, 0.16)";
  const openColor = "rgba(91, 156, 245, 0.12)";

  return trades.map((t) => {
    const end = t.exit_date ?? t.entry_date;
    const color = !t.is_closed
      ? openColor
      : (t.net_pnl_inr ?? 0) >= 0
        ? winColor
        : lossColor;
    return {
      key: `trade-${t.position_id}`,
      startDate: t.entry_date,
      endDate: end,
      color,
      label: !t.is_closed
        ? "Open trade"
        : (t.net_pnl_inr ?? 0) >= 0
          ? "Winning trade"
          : "Losing trade",
      tradeId: t.position_id,
    };
  });
}

/**
 * Keep every OOS volatility forecast anchored STRICTLY at the date it was MADE (`pt.date`).
 * Never shifts forecasts forward to `outcome_known_date`.
 */
export function alignForecastsAtMadeDate(
  points: ForecastPoint[],
): { time: string; value: number; foldId: number; outcomeKnownDate: string | null }[] {
  return points
    .filter((pt) => pt.rv_forecast !== null && Number.isFinite(pt.rv_forecast))
    .map((pt) => ({
      time: pt.date,
      value: pt.rv_forecast as number,
      foldId: pt.fold_id,
      outcomeKnownDate: pt.outcome_known_date,
    }))
    .sort((a, b) => a.time.localeCompare(b.time));
}

export interface RealizedErrorPoint {
  time: string; // outcome_known_date (when realized outcome is actually known)
  madeDate: string;
  forecastMinusRealized: number;
  rollingRmse: number | null;
  rollingQlike: number | null;
}

/**
 * Plot forecast error (forecast - realized) at `outcome_known_date`, plus rolling RMSE & QLIKE.
 */
export function buildForecastErrorAtOutcomeDate(
  points: ForecastPoint[],
  rollingWindow = 21,
): RealizedErrorPoint[] {
  const mapped: {
    time: string;
    madeDate: string;
    err: number;
    yTrue: number;
    yPred: number;
  }[] = [];

  for (const pt of points) {
    if (!pt.outcome_known_date || pt.y_true === null || pt.rv_forecast === null) {
      continue;
    }
    const err =
      pt.forecast_minus_realized !== null
        ? pt.forecast_minus_realized
        : pt.rv_forecast - pt.y_true;
    if (!Number.isFinite(err)) {
      continue;
    }
    mapped.push({
      time: pt.outcome_known_date,
      madeDate: pt.date,
      err,
      yTrue: pt.y_true,
      yPred: pt.rv_forecast,
    });
  }

  mapped.sort((a, b) => a.time.localeCompare(b.time));
  const deduped: typeof mapped = [];
  for (const item of mapped) {
    const prev = deduped[deduped.length - 1];
    if (prev && prev.time === item.time) {
      deduped[deduped.length - 1] = item;
    } else {
      deduped.push(item);
    }
  }

  return deduped.map((item, idx) => {
    if (idx + 1 < rollingWindow) {
      return {
        time: item.time,
        madeDate: item.madeDate,
        forecastMinusRealized: item.err,
        rollingRmse: null,
        rollingQlike: null,
      };
    }
    let sumSq = 0;
    let sumQlike = 0;
    let qCount = 0;
    for (let j = idx + 1 - rollingWindow; j <= idx; j += 1) {
      const s = deduped[j];
      if (!s) continue;
      sumSq += s.err * s.err;
      const vTrue = s.yTrue * s.yTrue;
      const vPred = s.yPred * s.yPred;
      if (vTrue > 1e-10 && vPred > 1e-10) {
        const ratio = vTrue / vPred;
        sumQlike += ratio - Math.log(ratio) - 1;
        qCount += 1;
      }
    }
    return {
      time: item.time,
      madeDate: item.madeDate,
      forecastMinusRealized: item.err,
      rollingRmse: Math.sqrt(sumSq / rollingWindow),
      rollingQlike: qCount > 0 ? sumQlike / qCount : null,
    };
  });
}

export function buildFoldShadeBands(
  folds: FoldBoundary[],
  holdoutStart: string | null,
  holdoutEnd: string | null,
  purgeDays: number | null,
  embargoDays: number | null,
): ShadedBand[] {
  const bands: ShadedBand[] = [];
  for (let i = 0; i < folds.length; i += 1) {
    const fold = folds[i];
    if (!fold) continue;
    bands.push({
      key: `fold-${fold.fold_id}`,
      startDate: fold.start_date,
      endDate: fold.end_date,
      color: i % 2 === 0 ? "rgba(91, 156, 245, 0.08)" : "rgba(148, 163, 184, 0.05)",
      label: i % 2 === 0 ? "WF Fold (even)" : "WF Fold (odd)",
    });

    const nextFold = folds[i + 1];
    if (nextFold && nextFold.start_date > fold.end_date && ((purgeDays ?? 0) > 0 || (embargoDays ?? 0) > 0)) {
      const startDt = new Date(`${fold.end_date}T00:00:00Z`);
      const endDt = new Date(`${nextFold.start_date}T00:00:00Z`);
      const diffDays = Math.round((endDt.getTime() - startDt.getTime()) / 86_400_000);
      if (diffDays > 3) {
        bands.push({
          key: `gap-${fold.fold_id}-${nextFold.fold_id}`,
          startDate: fold.end_date,
          endDate: nextFold.start_date,
          color: "rgba(224, 141, 56, 0.16)",
          label: `Purge/embargo gap (p=${purgeDays ?? "?"}, e=${embargoDays ?? "?"})`,
        });
      }
    }
  }
  if (holdoutStart && holdoutEnd) {
    bands.push({
      key: "holdout-window",
      startDate: holdoutStart,
      endDate: holdoutEnd,
      color: "rgba(240, 179, 94, 0.16)",
      label: "Holdout",
    });
  }
  return bands;
}

export interface SignalVsFillTableRow {
  tradeDate: string;
  signalAction: string | null;
  skipReason: string | null;
  fillDate: string | null;
  positionId: string | null;
  exitReason: string | null;
  netPnlInr: number | null;
  outcome: "FILLED" | "SKIPPED" | "EXIT" | "IDLE";
}

export function buildSignalsVsFillsRows(
  equityPoints: EquityPoint[],
  trades: TradeSummaryRow[],
): SignalVsFillTableRow[] {
  const bySigDate = new Map<string, TradeSummaryRow>();
  for (const t of trades) {
    bySigDate.set(t.entry_signal_date, t);
  }
  const rows: SignalVsFillTableRow[] = [];
  for (const pt of equityPoints) {
    const matched = bySigDate.get(pt.trade_date) ?? null;
    if (!pt.signal_action && !pt.entry_skip_reason && !pt.exit_reason && !matched) {
      continue;
    }
    const outcome: SignalVsFillTableRow["outcome"] = matched
      ? "FILLED"
      : pt.exit_reason
        ? "EXIT"
        : pt.entry_skip_reason
          ? "SKIPPED"
          : "IDLE";
    rows.push({
      tradeDate: pt.trade_date,
      signalAction: pt.signal_action,
      skipReason: pt.entry_skip_reason,
      fillDate: matched?.entry_date ?? null,
      positionId: matched?.position_id ?? pt.open_position_id,
      exitReason: pt.exit_reason ?? matched?.exit_reason ?? null,
      netPnlInr: matched?.net_pnl_inr ?? null,
      outcome,
    });
  }
  return rows;
}

export function computeCalendarDteSeries(
  equityPoints: EquityPoint[],
  trades: TradeSummaryRow[],
): { time: string; value: number }[] {
  const expByPos = new Map<string, string>();
  for (const t of trades) {
    if (t.target_expiry) {
      expByPos.set(t.position_id, t.target_expiry);
    }
  }
  const out: { time: string; value: number }[] = [];
  for (const pt of equityPoints) {
    if (!pt.has_open_position || !pt.open_position_id) {
      continue;
    }
    const exp = expByPos.get(pt.open_position_id);
    if (!exp) {
      continue;
    }
    const diffMs = Date.parse(`${exp}T00:00:00Z`) - Date.parse(`${pt.trade_date}T00:00:00Z`);
    if (Number.isFinite(diffMs)) {
      out.push({ time: pt.trade_date, value: Math.max(0, Math.round(diffMs / 86_400_000)) });
    }
  }
  return out;
}

/**
 * Pure extrema-preserving min-max downsampler matching backend semantics.
 * Always preserves first/last endpoints and exact global min & max within budget.
 */
export function downsampleMinMaxPoints<T extends { time: string; value: number }>(
  points: T[],
  maxPoints: number,
): T[] {
  const n = points.length;
  if (maxPoints <= 0 || n <= maxPoints) {
    return [...points];
  }
  if (maxPoints === 1) {
    return points[0] ? [points[0]] : [];
  }
  const selected = new Set<number>([0, n - 1]);
  let gMinIdx = 0;
  let gMaxIdx = 0;
  for (let i = 1; i < n; i += 1) {
    const curr = points[i];
    const lo = points[gMinIdx];
    const hi = points[gMaxIdx];
    if (curr && lo && curr.value < lo.value) gMinIdx = i;
    if (curr && hi && curr.value > hi.value) gMaxIdx = i;
  }
  selected.add(gMinIdx);
  selected.add(gMaxIdx);

  const rem = maxPoints - selected.size;
  if (rem >= 2 && n > 2) {
    const buckets = Math.max(1, Math.min(Math.floor(rem / 2), n - 2));
    const span = (n - 2) / buckets;
    for (let b = 0; b < buckets; b += 1) {
      const start = 1 + Math.floor(b * span);
      const end = b === buckets - 1 ? n - 1 : 1 + Math.floor((b + 1) * span);
      let loIdx = start;
      let hiIdx = start;
      for (let i = start + 1; i < end; i += 1) {
        const c = points[i];
        const l = points[loIdx];
        const h = points[hiIdx];
        if (c && l && c.value < l.value) loIdx = i;
        if (c && h && c.value > h.value) hiIdx = i;
      }
      if (selected.size < maxPoints) selected.add(loIdx);
      if (selected.size < maxPoints) selected.add(hiIdx);
    }
  }
  return Array.from(selected)
    .sort((a, b) => a - b)
    .map((idx) => points[idx])
    .filter((p): p is T => p !== undefined);
}
