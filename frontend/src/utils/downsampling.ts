/**
 * Pure min/max-preserving bucket downsampler (mirrors `dashboard_api/downsampling.py`).
 * Guarantees the first point, last point, global minimum, and global maximum are preserved
 * while keeping total output length <= `maxPoints` (when `maxPoints >= 4`).
 */
export function downsampleSeriesMinMax<T>(
  rows: readonly T[],
  maxPoints: number,
  getValue: (row: T) => number | null | undefined,
): T[] {
  const n = rows.length;
  if (n === 0 || maxPoints <= 0) {
    return [];
  }
  if (n <= maxPoints || maxPoints < 4) {
    return rows.slice(0, Math.min(n, maxPoints));
  }

  let globalMinIdx = -1;
  let globalMaxIdx = -1;
  let globalMin = Infinity;
  let globalMax = -Infinity;
  for (let i = 0; i < n; i += 1) {
    const raw = getValue(rows[i]!);
    if (typeof raw === "number" && Number.isFinite(raw)) {
      if (raw < globalMin) {
        globalMin = raw;
        globalMinIdx = i;
      }
      if (raw > globalMax) {
        globalMax = raw;
        globalMaxIdx = i;
      }
    }
  }

  const chosen = new Set<number>([0, n - 1]);
  if (globalMinIdx >= 0) chosen.add(globalMinIdx);
  if (globalMaxIdx >= 0) chosen.add(globalMaxIdx);

  const interiorStart = 1;
  const interiorEnd = n - 1;
  const interiorCount = interiorEnd - interiorStart;
  const remainingBudget = Math.max(0, maxPoints - chosen.size);
  const bucketCount = Math.max(1, Math.floor(remainingBudget / 2));

  if (interiorCount > 0 && bucketCount > 0) {
    for (let b = 0; b < bucketCount; b += 1) {
      const start = interiorStart + Math.floor((b * interiorCount) / bucketCount);
      const end = interiorStart + Math.floor(((b + 1) * interiorCount) / bucketCount);
      if (end <= start) continue;
      let bMinIdx = start;
      let bMaxIdx = start;
      let bMin = Infinity;
      let bMax = -Infinity;
      let sawFinite = false;
      for (let i = start; i < end; i += 1) {
        const raw = getValue(rows[i]!);
        if (typeof raw === "number" && Number.isFinite(raw)) {
          sawFinite = true;
          if (raw < bMin) {
            bMin = raw;
            bMinIdx = i;
          }
          if (raw > bMax) {
            bMax = raw;
            bMaxIdx = i;
          }
        }
      }
      if (sawFinite) {
        if (chosen.size < maxPoints) chosen.add(bMinIdx);
        if (chosen.size < maxPoints) chosen.add(bMaxIdx);
      } else if (chosen.size < maxPoints) {
        chosen.add(start);
      }
    }
  }

  return Array.from(chosen)
    .sort((a, b) => a - b)
    .map((idx) => rows[idx]!);
}
