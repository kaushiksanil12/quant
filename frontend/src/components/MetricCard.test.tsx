import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MetricCard } from "./MetricCard";

describe("MetricCard", () => {
  it("always displays sample size and flags small samples below 100 trades", () => {
    render(
      <MetricCard
        label="Sharpe ratio"
        value="+0.72"
        ciText="95% boot CI [-0.15, +1.55]"
        numTrades={27}
        numTradingDays={2951}
      />,
    );

    expect(screen.getByText("+0.72")).toBeInTheDocument();
    expect(screen.getByText("95% boot CI [-0.15, +1.55]")).toBeInTheDocument();
    expect(screen.getByTestId("metric-sample-size")).toHaveTextContent(
      "27 trades · 2,951 days",
    );
    expect(screen.getByTestId("small-sample-chip")).toHaveTextContent("small sample");
  });

  it("hides the small sample warning chip when trades >= 100", () => {
    render(
      <MetricCard
        label="Net PnL"
        value="₹2,45,000"
        numTrades={120}
        numTradingDays={2951}
      />,
    );

    expect(screen.getByTestId("metric-sample-size")).toHaveTextContent(
      "120 trades · 2,951 days",
    );
    expect(screen.queryByTestId("small-sample-chip")).not.toBeInTheDocument();
  });
});
