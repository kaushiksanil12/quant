import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ErrorBoundary } from "./ErrorBoundary";

function Boom(): never {
  throw new Error("Simulated chart crash");
}

describe("ErrorBoundary", () => {
  it("isolates page and chart crashes gracefully with a retry control", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      render(
        <ErrorBoundary scope="chart" title="Equity Curve">
          <Boom />
        </ErrorBoundary>,
      );
      expect(screen.getByTestId("error-boundary-chart")).toBeInTheDocument();
      expect(screen.getByText(/Chart error: Equity Curve/i)).toBeInTheDocument();
      expect(screen.getByText(/Simulated chart crash/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Retry chart/i })).toBeInTheDocument();
    } finally {
      spy.mockRestore();
    }
  });
});
