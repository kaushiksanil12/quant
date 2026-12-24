import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { AppShell } from "./AppShell";
import {
  DEFAULT_DASHBOARD_STATE,
  decodeDashboardUrlState,
  encodeDashboardUrlState,
} from "../store/urlState";
import { useDashboardStore } from "../store/useDashboardStore";

describe("live view route and L shortcut", () => {
  beforeEach(() => {
    useDashboardStore.setState({ ...DEFAULT_DASHBOARD_STATE });
  });

  it("round-trips view=live in URL state", () => {
    const encoded = encodeDashboardUrlState({
      ...DEFAULT_DASHBOARD_STATE,
      view: "live",
    });
    expect(encoded).toContain("view=live");
    expect(decodeDashboardUrlState(encoded).view).toBe("live");
  });

  it("switches to live on L/l and ignores inputs and Ctrl/Meta/Alt modifiers", () => {
    render(
      <AppShell
        runs={[]}
        activeRun={null}
        banners={[]}
        isSynthetic={false}
        isPlaceholderCosts={false}
      >
        <input aria-label="test-input" />
      </AppShell>,
    );

    const input = screen.getByLabelText("test-input");

    // Typing inside an input must NOT navigate.
    fireEvent.keyDown(input, { key: "l" });
    expect(useDashboardStore.getState().view).toBe("overview");

    // Ctrl+L / Meta+L / Alt+L must NOT navigate.
    fireEvent.keyDown(window, { key: "l", ctrlKey: true });
    fireEvent.keyDown(window, { key: "L", metaKey: true });
    fireEvent.keyDown(window, { key: "l", altKey: true });
    expect(useDashboardStore.getState().view).toBe("overview");

    // Plain l / L navigates to live.
    fireEvent.keyDown(window, { key: "l" });
    expect(useDashboardStore.getState().view).toBe("live");

    // Existing shortcut '1' still returns to overview (no conflict).
    fireEvent.keyDown(window, { key: "1" });
    expect(useDashboardStore.getState().view).toBe("overview");
  });
});
