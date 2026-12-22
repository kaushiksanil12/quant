import { useMemo, useState } from "react";
import type { TradeSummaryRow } from "../api/types";
import { formatCount, formatInr } from "../utils/format";
import { exportRowsToCsv } from "../utils/passDAnalytics";
import { SMALL_SAMPLE_THRESHOLD } from "./MetricCard";

export interface TradesTableProps {
  trades: TradeSummaryRow[];
  totalRunTrades?: number;
  selectedTradeId?: string | null;
  onSelectTrade: (positionId: string) => void;
  title?: string;
  csvFilename?: string;
}

type SortKey =
  | "position_id"
  | "entry_date"
  | "exit_date"
  | "exit_reason"
  | "holding_trading_days"
  | "total_costs_inr"
  | "net_pnl_inr";

export function TradesTable({
  trades,
  totalRunTrades,
  selectedTradeId = null,
  onSelectTrade,
  title = "Trades",
  csvFilename = "trades_filtered.csv",
}: TradesTableProps) {
  const [exitReasonFilter, setExitReasonFilter] = useState<string>("ALL");
  const [outcomeFilter, setOutcomeFilter] = useState<"ALL" | "WIN" | "LOSS" | "OPEN">("ALL");
  const [yearFilter, setYearFilter] = useState<string>("ALL");
  const [sortKey, setSortKey] = useState<SortKey>("entry_date");
  const [sortAsc, setSortAsc] = useState<boolean>(true);

  const exitReasons = useMemo(() => {
    const s = new Set<string>();
    for (const t of trades) {
      if (t.exit_reason) {
        s.add(t.exit_reason);
      }
    }
    return Array.from(s).sort();
  }, [trades]);

  const years = useMemo(() => {
    const s = new Set<string>();
    for (const t of trades) {
      if (t.entry_date && t.entry_date.length >= 4) {
        s.add(t.entry_date.slice(0, 4));
      }
    }
    return Array.from(s).sort();
  }, [trades]);

  const filtered = useMemo(() => {
    return trades.filter((t) => {
      if (exitReasonFilter !== "ALL" && (t.exit_reason ?? "") !== exitReasonFilter) {
        return false;
      }
      if (yearFilter !== "ALL" && !t.entry_date.startsWith(yearFilter)) {
        return false;
      }
      if (outcomeFilter === "OPEN" && t.is_closed) {
        return false;
      }
      if (outcomeFilter === "WIN" && (!t.is_closed || (t.net_pnl_inr ?? 0) <= 0)) {
        return false;
      }
      if (outcomeFilter === "LOSS" && (!t.is_closed || (t.net_pnl_inr ?? 0) >= 0)) {
        return false;
      }
      return true;
    });
  }, [trades, exitReasonFilter, outcomeFilter, yearFilter]);

  const sorted = useMemo(() => {
    const mult = sortAsc ? 1 : -1;
    return [...filtered].sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (av === null || av === undefined) {
        return bv === null || bv === undefined ? 0 : 1;
      }
      if (bv === null || bv === undefined) {
        return -1;
      }
      if (typeof av === "number" && typeof bv === "number") {
        return (av - bv) * mult;
      }
      return String(av).localeCompare(String(bv)) * mult;
    });
  }, [filtered, sortKey, sortAsc]);

  const toggleSort = (key: SortKey): void => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(key === "entry_date" || key === "position_id");
    }
  };

  const sortArrow = (key: SortKey): string =>
    sortKey === key ? (sortAsc ? " ▲" : " ▼") : "";

  const sampleCount = totalRunTrades ?? trades.length;
  const lowSample = sampleCount < SMALL_SAMPLE_THRESHOLD;

  const csvRows = useMemo(
    () =>
      sorted.map((t) => ({
        position_id: t.position_id,
        structure_type: t.structure_type,
        entry_signal_date: t.entry_signal_date,
        entry_fill_date: t.entry_date,
        exit_fill_date: t.exit_date ?? "OPEN",
        exit_reason: t.exit_reason ?? "OPEN",
        target_expiry: t.target_expiry ?? "",
        atm_strike: t.atm_strike ?? "",
        lots: t.lots ?? "",
        lot_size: t.lot_size ?? "",
        holding_trading_days: t.holding_trading_days ?? "",
        total_costs_inr: t.total_costs_inr ?? "",
        net_pnl_inr: t.net_pnl_inr ?? "",
        period_tag: t.period_tag,
      })),
    [sorted],
  );

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-header">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <h2 className="panel-title">{title}</h2>
          <span className="pill tabular">
            {sorted.length} / {trades.length} shown
          </span>
          {lowSample && (
            <span
              className="pill pill-warn"
              title={`Sample size (${formatCount(sampleCount)}) is below ${SMALL_SAMPLE_THRESHOLD} trades.`}
            >
              small sample (&lt; {SMALL_SAMPLE_THRESHOLD})
            </span>
          )}
        </div>
        <div className="panel-actions" style={{ flexWrap: "wrap" }}>
          <select
            aria-label="Filter trades by exit reason"
            className="select-input"
            value={exitReasonFilter}
            onChange={(e) => setExitReasonFilter(e.target.value)}
          >
            <option value="ALL">All exits</option>
            {exitReasons.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter trades by outcome"
            className="select-input"
            value={outcomeFilter}
            onChange={(e) =>
              setOutcomeFilter(e.target.value as "ALL" | "WIN" | "LOSS" | "OPEN")
            }
          >
            <option value="ALL">All outcomes</option>
            <option value="WIN">Winners</option>
            <option value="LOSS">Losers</option>
            <option value="OPEN">Open</option>
          </select>
          <select
            aria-label="Filter trades by year"
            className="select-input tabular"
            value={yearFilter}
            onChange={(e) => setYearFilter(e.target.value)}
          >
            <option value="ALL">All years</option>
            {years.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn"
            disabled={csvRows.length === 0}
            onClick={() => exportRowsToCsv(csvFilename, csvRows)}
          >
            Export CSV
          </button>
        </div>
      </div>

      {sorted.length === 0 ? (
        <div className="empty-state" style={{ margin: 12 }}>
          No trades match the active filters.
        </div>
      ) : (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("position_id")}
                  >
                    Trade ID{sortArrow("position_id")}
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("entry_date")}
                  >
                    Entry fill (sig){sortArrow("entry_date")}
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("exit_date")}
                  >
                    Exit fill{sortArrow("exit_date")}
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("exit_reason")}
                  >
                    Reason{sortArrow("exit_reason")}
                  </button>
                </th>
                <th className="num">Strike</th>
                <th className="num">Lots × Size</th>
                <th className="num">
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("holding_trading_days")}
                  >
                    Days{sortArrow("holding_trading_days")}
                  </button>
                </th>
                <th className="num">
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("total_costs_inr")}
                  >
                    Costs{sortArrow("total_costs_inr")}
                  </button>
                </th>
                <th className="num">
                  <button
                    type="button"
                    className="sort-th-btn"
                    onClick={() => toggleSort("net_pnl_inr")}
                  >
                    Net PnL{sortArrow("net_pnl_inr")}
                  </button>
                </th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((t) => {
                const pnl = t.net_pnl_inr;
                const pnlCls = pnl === null ? "" : pnl >= 0 ? "text-gain" : "text-loss";
                const isSelected = selectedTradeId === t.position_id;
                return (
                  <tr key={t.position_id} className={isSelected ? "row-selected" : undefined}>
                    <td className="tabular">{t.position_id}</td>
                    <td className="tabular">
                      {t.entry_date}{" "}
                      <span className="text-muted">(sig {t.entry_signal_date})</span>
                    </td>
                    <td className="tabular">
                      {t.exit_date ?? <span className="pill pill-warn">OPEN</span>}
                    </td>
                    <td>{t.exit_reason ?? (t.is_closed ? "—" : "OPEN")}</td>
                    <td className="num">
                      {t.atm_strike !== null ? t.atm_strike.toLocaleString("en-IN") : "—"}
                    </td>
                    <td className="num">
                      {t.lots !== null && t.lot_size !== null ? `${t.lots} × ${t.lot_size}` : "—"}
                    </td>
                    <td className="num">{t.holding_trading_days ?? "—"}</td>
                    <td className="num">
                      {t.total_costs_inr !== null ? formatInr(t.total_costs_inr) : "—"}
                    </td>
                    <td className={`num ${pnlCls}`}>
                      {pnl !== null ? formatInr(pnl, { signed: true }) : "—"}
                    </td>
                    <td>
                      <button
                        type="button"
                        className={`btn ${isSelected ? "btn-active" : ""}`}
                        onClick={() => onSelectTrade(t.position_id)}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
