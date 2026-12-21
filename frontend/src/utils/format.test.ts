import { describe, expect, it } from "vitest";
import {
  formatCiInterval,
  formatInr,
  formatPct,
  formatRatio,
  formatSampleSize,
  formatSharpe,
} from "./format";

describe("format utilities", () => {
  it("formats INR values with Indian digit grouping", () => {
    expect(formatInr(1234567)).toBe("₹12,34,567");
    expect(formatInr(2500000)).toBe("₹25,00,000");
    expect(formatInr(-123456)).toBe("-₹1,23,456");
    expect(formatInr(150000, { signed: true })).toBe("+₹1,50,000");
    expect(formatInr(0, { signed: true })).toBe("₹0");
    expect(formatInr(1234.5, { decimals: 2 })).toBe("₹1,234.50");
    expect(formatInr(null)).toBe("—");
    expect(formatInr(Number.NaN)).toBe("—");
  });

  it("formats percentages with optional sign and decimals", () => {
    expect(formatPct(12.345)).toBe("12.35%");
    expect(formatPct(-4.37, { signed: true })).toBe("-4.37%");
    expect(formatPct(4.37, { signed: true })).toBe("+4.37%");
    expect(formatPct(-0.0001, { decimals: 2, signed: true })).toBe("0.00%");
    expect(formatPct(undefined)).toBe("—");
  });

  it("formats Sharpe ratios and generic ratios cleanly", () => {
    expect(formatSharpe(1.234)).toBe("1.23");
    expect(formatSharpe(-0.456, { signed: true })).toBe("-0.46");
    expect(formatSharpe(0.85, { signed: true })).toBe("+0.85");
    expect(formatSharpe(Number.POSITIVE_INFINITY)).toBe("—");
    expect(formatRatio(1.456)).toBe("1.46");
    expect(formatRatio(null)).toBe("—");
  });

  it("formats sample size and confidence intervals", () => {
    expect(formatSampleSize(27, 2951)).toBe("27 trades · 2,951 days");
    expect(formatSampleSize(1, 1)).toBe("1 trade · 1 day");
    expect(formatSampleSize(null, 120)).toBe("— trades · 120 days");
    expect(
      formatCiInterval(-0.12, 1.84, (v) => formatSharpe(v, { signed: true })),
    ).toBe("[-0.12, +1.84]");
    expect(formatCiInterval(null, 1.2, (v) => formatSharpe(v))).toBe("CI unavailable");
  });
});
