import { formatSampleSize } from "../utils/format";

export const SMALL_SAMPLE_THRESHOLD = 100;

export interface MetricCardProps {
  label: string;
  value: string;
  numTrades: number | null | undefined;
  numTradingDays: number | null | undefined;
  tone?: "neutral" | "gain" | "loss";
  ciText?: string | null;
  secondary?: string | null;
  smallSampleThreshold?: number;
}

/**
 * Dense quant-terminal metric card. Always pairs the displayed statistic with its
 * sample size (trade count & trading days) and surfaces a warning chip when trades < 100.
 */
export function MetricCard({
  label,
  value,
  numTrades,
  numTradingDays,
  tone = "neutral",
  ciText = null,
  secondary = null,
  smallSampleThreshold = SMALL_SAMPLE_THRESHOLD,
}: MetricCardProps) {
  const isSmallSample =
    typeof numTrades === "number" &&
    Number.isFinite(numTrades) &&
    numTrades < smallSampleThreshold;

  const toneClass = tone === "gain" ? "gain" : tone === "loss" ? "loss" : "";

  return (
    <article className="metric-card" data-testid={`metric-card-${label.toLowerCase().replace(/\s+/g, "-")}`}>
      <div className="metric-label-row">
        <span className="metric-label">{label}</span>
        {isSmallSample && (
          <span
            className="pill pill-warn"
            data-testid="small-sample-chip"
            title={`Sample size (${numTrades}) is below ${smallSampleThreshold} trades`}
          >
            small sample
          </span>
        )}
      </div>
      <div className={`metric-value ${toneClass}`}>{value}</div>
      {ciText && <div className="metric-ci">{ciText}</div>}
      <div className="metric-sub">
        <span data-testid="metric-sample-size">
          {formatSampleSize(numTrades, numTradingDays)}
        </span>
        {secondary && <span>{secondary}</span>}
      </div>
    </article>
  );
}
