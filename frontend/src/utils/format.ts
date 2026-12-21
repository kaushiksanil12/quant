/** Pure number formatting utilities using Indian digit grouping (en-IN). */

const INDIAN_INT_FMT = new Intl.NumberFormat("en-IN", {
  maximumFractionDigits: 0,
});

const INDIAN_DEC_FMT_MAP = new Map<number, Intl.NumberFormat>();

function getDecimalFormatter(decimals: number): Intl.NumberFormat {
  let fmt = INDIAN_DEC_FMT_MAP.get(decimals);
  if (!fmt) {
    fmt = new Intl.NumberFormat("en-IN", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
    INDIAN_DEC_FMT_MAP.set(decimals, fmt);
  }
  return fmt;
}

function isFiniteNum(value: number | null | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Format INR currency with Indian digit grouping (e.g. `1234567` -> `₹12,34,567`).
 * Uses ASCII hyphen-minus or proper minus sign consistently (`-₹1,23,456`).
 */
export function formatInr(
  value: number | null | undefined,
  opts?: { decimals?: number; signed?: boolean },
): string {
  if (!isFiniteNum(value)) {
    return "—";
  }
  const decimals = opts?.decimals ?? 0;
  const rounded = decimals === 0 ? Math.round(value) : value;
  const absVal = Math.abs(rounded);
  const formatted =
    decimals === 0 ? INDIAN_INT_FMT.format(absVal) : getDecimalFormatter(decimals).format(absVal);

  if (rounded < 0) {
    return `-₹${formatted}`;
  }
  if (opts?.signed && rounded > 0) {
    return `+₹${formatted}`;
  }
  return `₹${formatted}`;
}

export function formatPct(
  value: number | null | undefined,
  opts?: { decimals?: number; signed?: boolean },
): string {
  if (!isFiniteNum(value)) {
    return "—";
  }
  const decimals = opts?.decimals ?? 2;
  const fixed = Math.abs(value).toFixed(decimals);
  if (value < 0 && Number(fixed) !== 0) {
    return `-${fixed}%`;
  }
  if (opts?.signed && value > 0 && Number(fixed) !== 0) {
    return `+${fixed}%`;
  }
  return `${fixed}%`;
}

export function formatSharpe(
  value: number | null | undefined,
  opts?: { decimals?: number; signed?: boolean },
): string {
  if (!isFiniteNum(value)) {
    return "—";
  }
  const decimals = opts?.decimals ?? 2;
  const fixed = Math.abs(value).toFixed(decimals);
  if (value < 0 && Number(fixed) !== 0) {
    return `-${fixed}`;
  }
  if (opts?.signed && value > 0 && Number(fixed) !== 0) {
    return `+${fixed}`;
  }
  return fixed;
}

export function formatRatio(value: number | null | undefined, decimals = 2): string {
  if (!isFiniteNum(value)) {
    return "—";
  }
  return value.toFixed(decimals);
}

export function formatCount(value: number | null | undefined): string {
  if (!isFiniteNum(value)) {
    return "—";
  }
  return INDIAN_INT_FMT.format(Math.trunc(value));
}

export function formatSampleSize(
  numTrades: number | null | undefined,
  numTradingDays: number | null | undefined,
): string {
  const tradesLabel =
    typeof numTrades === "number" && Number.isFinite(numTrades)
      ? `${INDIAN_INT_FMT.format(numTrades)} ${numTrades === 1 ? "trade" : "trades"}`
      : "— trades";
  const daysLabel =
    typeof numTradingDays === "number" && Number.isFinite(numTradingDays)
      ? `${INDIAN_INT_FMT.format(numTradingDays)} ${numTradingDays === 1 ? "day" : "days"}`
      : "— days";
  return `${tradesLabel} · ${daysLabel}`;
}

export function formatCiInterval(
  lower: number | null | undefined,
  upper: number | null | undefined,
  formatter: (v: number) => string,
): string {
  if (!isFiniteNum(lower) || !isFiniteNum(upper)) {
    return "CI unavailable";
  }
  return `[${formatter(lower)}, ${formatter(upper)}]`;
}
