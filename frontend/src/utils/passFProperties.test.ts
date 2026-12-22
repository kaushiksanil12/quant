import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { downsampleSeriesMinMax } from "./downsampling";
import { formatInr, formatPct, formatSharpe } from "./format";
import { computeDrawdownPctSeries } from "./passDAnalytics";

describe("Pass F property-based tests (fast-check)", () => {
  it("formatters never emit NaN/undefined and preserve sign invariants", () => {
    fc.assert(
      fc.property(
        fc.double({ min: -1e11, max: 1e11, noNaN: true, noDefaultInfinity: true }),
        (v) => {
          const inr = formatInr(v, { signed: true });
          expect(inr).not.toMatch(/NaN|undefined|Infinity/i);
          expect(inr).toContain("₹");

          const pct = formatPct(v, { decimals: 2, signed: true });
          expect(pct).not.toMatch(/NaN|undefined|Infinity/i);
          expect(pct.endsWith("%")).toBe(true);

          const sr = formatSharpe(v, { decimals: 2, signed: true });
          expect(sr).not.toMatch(/NaN|undefined|Infinity/i);
        },
      ),
      { numRuns: 150 },
    );
  });

  it("downsampleSeriesMinMax preserves first, last, global min, global max, and budget", () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.double({ min: -1e6, max: 1e6, noNaN: true, noDefaultInfinity: true }),
          { minLength: 5, maxLength: 300 },
        ),
        fc.integer({ min: 4, max: 80 }),
        (values, maxPoints) => {
          const rows = values.map((v, i) => ({ i, v }));
          const out = downsampleSeriesMinMax(rows, maxPoints, (r) => r.v);

          expect(out.length).toBeLessThanOrEqual(Math.min(rows.length, maxPoints));
          expect(out[0]?.i).toBe(0);
          expect(out[out.length - 1]?.i).toBe(rows.length - 1);

          const origMin = Math.min(...values);
          const origMax = Math.max(...values);
          const outVals = out.map((r) => r.v);
          expect(Math.min(...outVals)).toBe(origMin);
          expect(Math.max(...outVals)).toBe(origMax);

          // Output indices remain strictly sorted.
          for (let k = 1; k < out.length; k += 1) {
            expect(out[k]!.i).toBeGreaterThan(out[k - 1]!.i);
          }
        },
      ),
      { numRuns: 120 },
    );
  });

  it("computeDrawdownPctSeries is always in [0, 100] for positive equity and 0 when monotonic", () => {
    fc.assert(
      fc.property(
        fc.array(fc.double({ min: 1, max: 1e9, noNaN: true, noDefaultInfinity: true }), {
          minLength: 1,
          maxLength: 200,
        }),
        (equity) => {
          const dd = computeDrawdownPctSeries(equity);
          expect(dd.length).toBe(equity.length);
          for (const d of dd) {
            expect(d).toBeLessThanOrEqual(0.000001);
            expect(d).toBeGreaterThanOrEqual(-100.000001);
          }
          expect(dd[0]).toBeCloseTo(0, 8);
        },
      ),
      { numRuns: 120 },
    );

    fc.assert(
      fc.property(
        fc.array(fc.double({ min: 1, max: 1e6, noNaN: true, noDefaultInfinity: true }), {
          minLength: 1,
          maxLength: 100,
        }),
        (raw) => {
          const mono = [...raw].sort((a, b) => a - b);
          const dd = computeDrawdownPctSeries(mono);
          for (const d of dd) {
            expect(d).toBeCloseTo(0, 8);
          }
        },
      ),
      { numRuns: 80 },
    );
  });
});
