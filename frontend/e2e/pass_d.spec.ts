import { expect, test } from "@playwright/test";

test("open inspector from strategy marker, navigate next trade, toggle compare, and persist reload", async ({
  page,
}) => {
  await page.goto("/?view=strategy&run=fixture_standard&range=All");
  await expect(page.getByTestId("strategy-page")).toBeVisible();

  // Open side panel from POS-0001 marker chip, then navigate into Trade Inspector.
  await page.getByTestId("marker-btn-entry-POS-0001").click();
  await page.getByRole("button", { name: "Open in Trade Inspector" }).click();
  await expect(page.getByTestId("inspector-trade-id")).toContainText("POS-0001");
  await expect(page).toHaveURL(/view=trades/);
  await expect(page).toHaveURL(/trade=POS-0001/);

  // Navigate to next trade.
  await page.getByRole("button", { name: /Next trade/i }).click();
  await expect(page.getByTestId("inspector-trade-id")).toContainText("POS-0002");
  await expect(page).toHaveURL(/trade=POS-0002/);

  // Switch to Equity & risk via keyboard shortcut "4", toggle Compare mode, reload & verify persistence.
  await page.keyboard.press("4");
  await expect(page.getByRole("heading", { name: "Equity & Risk" })).toBeVisible();
  await page.getByRole("button", { name: "Compare" }).click();
  await expect(page).toHaveURL(/compare=1/);

  await page.reload();
  await expect(page).toHaveURL(/view=equity/);
  await expect(page).toHaveURL(/compare=1/);
  await expect(page.getByRole("heading", { name: "Equity & Risk" })).toBeVisible();
  await expect(page.getByText("SYNTHETIC DATA - NOT EVIDENCE OF EDGE")).toBeVisible();

  // Open Attribution page via keyboard shortcut "6".
  await page.keyboard.press("6");
  await expect(page.getByRole("heading", { name: "PnL Attribution" })).toBeVisible();
  await expect(page.getByText("Cumulative PnL Decomposition")).toBeVisible();
});
