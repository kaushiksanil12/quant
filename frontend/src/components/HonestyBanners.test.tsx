import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  PLACEHOLDER_COST_BANNER_TEXT,
  SYNTHETIC_BANNER_TEXT,
} from "../api/types";
import { HonestyBanners } from "./HonestyBanners";

describe("HonestyBanners", () => {
  it("renders synthetic and placeholder-cost banners with no dismiss/close controls", () => {
    render(
      <HonestyBanners
        banners={[]}
        isSynthetic={true}
        isPlaceholderCosts={true}
      />,
    );

    expect(screen.getByText(SYNTHETIC_BANNER_TEXT)).toBeInTheDocument();
    expect(screen.getByText(PLACEHOLDER_COST_BANNER_TEXT)).toBeInTheDocument();
    // Non-dismissible requirement: zero interactive close/dismiss buttons.
    expect(screen.queryAllByRole("button")).toHaveLength(0);
    expect(screen.queryByLabelText(/close|dismiss/i)).not.toBeInTheDocument();
  });

  it("deduplicates banner flags already returned by API metadata", () => {
    render(
      <HonestyBanners
        banners={[
          {
            severity: "caution",
            code: "PLACEHOLDER_COSTS",
            message: PLACEHOLDER_COST_BANNER_TEXT,
          },
        ]}
        isSynthetic={false}
        isPlaceholderCosts={true}
      />,
    );

    expect(screen.getAllByText(PLACEHOLDER_COST_BANNER_TEXT)).toHaveLength(1);
    expect(screen.queryByText(SYNTHETIC_BANNER_TEXT)).not.toBeInTheDocument();
    expect(screen.queryAllByRole("button")).toHaveLength(0);
  });
});
