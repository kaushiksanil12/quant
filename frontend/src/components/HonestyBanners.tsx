import {
  PLACEHOLDER_COST_BANNER_TEXT,
  SYNTHETIC_BANNER_TEXT,
  type BannerMessage,
} from "../api/types";

export interface HonestyBannersProps {
  banners: readonly BannerMessage[];
  isSynthetic?: boolean;
  isPlaceholderCosts?: boolean;
  isPaper?: boolean;
}

/**
 * Persistent, non-dismissible honesty and safety banner stack rendered across every view.
 * Driven strictly by backend run metadata / costs.yaml flags.
 */
export function HonestyBanners({
  banners,
  isSynthetic = false,
  isPlaceholderCosts = false,
  isPaper = false,
}: HonestyBannersProps) {
  const effective: BannerMessage[] = [...banners];
  const codes = new Set(effective.map((b) => b.code));

  if (isSynthetic && !codes.has("SYNTHETIC_DATA")) {
    effective.unshift({
      severity: "warning",
      code: "SYNTHETIC_DATA",
      message: SYNTHETIC_BANNER_TEXT,
    });
  }
  if (isPlaceholderCosts && !codes.has("PLACEHOLDER_COSTS")) {
    effective.push({
      severity: "caution",
      code: "PLACEHOLDER_COSTS",
      message: PLACEHOLDER_COST_BANNER_TEXT,
    });
  }
  if (isPaper && !codes.has("PAPER_RUN")) {
    effective.push({
      severity: "info",
      code: "PAPER_RUN",
      message: "PAPER TRADING RUN - Simulated fills only; no real capital at risk.",
    });
  }

  if (effective.length === 0) {
    return null;
  }

  return (
    <div className="banner-stack" role="region" aria-label="Run honesty and safety notices">
      {effective.map((banner) => (
        <div
          key={`${banner.code}-${banner.message}`}
          role="alert"
          data-banner-code={banner.code}
          className={`honesty-banner honesty-banner-${banner.severity}`}
        >
          <span>{banner.severity === "info" ? "[PAPER]" : "[!]"}</span>
          <span>{banner.message}</span>
        </div>
      ))}
    </div>
  );
}
