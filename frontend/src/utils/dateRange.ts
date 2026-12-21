import type { DateFilterParams } from "../api/client";

export type DatePreset = "1M" | "6M" | "1Y" | "All" | "Holdout";

export const DATE_PRESETS: readonly DatePreset[] = ["1M", "6M", "1Y", "All", "Holdout"];

function parseIsoDateUtc(iso: string): Date | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!m) {
    return null;
  }
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  return new Date(Date.UTC(year, month - 1, day));
}

function toIsoDateUtc(d: Date): string {
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function subtractMonths(base: Date, months: number): Date {
  const out = new Date(base.getTime());
  out.setUTCMonth(out.getUTCMonth() - months);
  return out;
}

export function resolveDateFilterForPreset(
  preset: DatePreset,
  meta: {
    periodStart: string | null;
    periodEnd: string | null;
    holdoutStart: string | null;
    holdoutEnd: string | null;
  },
): DateFilterParams {
  if (preset === "All") {
    return { from: null, to: null };
  }
  if (preset === "Holdout") {
    if (meta.holdoutStart && meta.holdoutEnd) {
      return { from: meta.holdoutStart, to: meta.holdoutEnd };
    }
    return { from: null, to: null };
  }

  if (!meta.periodEnd) {
    return { from: null, to: null };
  }
  const endDt = parseIsoDateUtc(meta.periodEnd);
  if (!endDt) {
    return { from: null, to: null };
  }

  const months = preset === "1M" ? 1 : preset === "6M" ? 6 : 12;
  const rawStart = toIsoDateUtc(subtractMonths(endDt, months));
  const clampedStart =
    meta.periodStart && rawStart < meta.periodStart ? meta.periodStart : rawStart;
  return { from: clampedStart, to: meta.periodEnd };
}
