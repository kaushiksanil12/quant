import { expect, test } from "@playwright/test";

test("strategy marker side panel, keyboard trade jump, volatility page, and reload persistence", async ({
  page,
}) => {
  await page.goto("/?view=strategy&run=fixture_standard&range=All");

  await expect(page.getByTestId("strategy-page")).toBeVisible();
  await expect(page.getByText("SYNTHETIC DATA - NOT EVIDENCE OF EDGE")).toBeVisible();

  // Click entry marker chip for POS-0001 and verify side panel opens with signal vs t+1 fill dates.
  await page.getByTestId("marker-btn-entry-POS-0001").click();
  const drawer = page.getByTestId("trade-side-panel");
  await expect(drawer).toBeVisible();
  await expect(drawer).toContainText("POS-0001");
  await expect(drawer).toContainText("Entry fill (t+1)");

  // Jump to next trade with keyboard ArrowRight.
  await page.keyboard.press("ArrowRight");
  await expect(drawer).toContainText("POS-0002");

  // Change date range preset and reload -> confirm state persists in URL.
  await page.getByRole("button", { name: "6M" }).click();
  await expect(page).toHaveURL(/range=6M/);
  await page.reload();
  await expect(page.getByTestId("strategy-page")).toBeVisible();
  await expect(page).toHaveURL(/view=strategy/);
  await expect(page).toHaveURL(/run=fixture_standard/);
  await expect(page).toHaveURL(/range=6M/);

  // Navigate to dedicated Volatility page via keyboard shortcut "3" and verify comparison table.
  await page.keyboard.press("3");
  await expect(page.getByTestId("volatility-page")).toBeVisible();
  await expect(page.getByText("VOLATILITY forecast (realized volatility level")).toBeVisible();
  await expect(page.getByText("har_rv")).toBeVisible();
  await expect(page.getByText("ewma_rv")).toBeVisible();
  await expect(page.getByText("naive_last_rv")).toBeVisible();
});
