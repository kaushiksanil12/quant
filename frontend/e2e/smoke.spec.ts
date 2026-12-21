import { expect, test } from "@playwright/test";

test("fixture run overview loads, switches runs, changes range, and persists across reload", async ({
  page,
}) => {
  await page.goto("/?view=overview&run=fixture_standard&range=All");

  // Overview and mandatory non-dismissible banners visible.
  await expect(page.getByTestId("overview-page")).toBeVisible();
  await expect(page.getByText("SYNTHETIC DATA - NOT EVIDENCE OF EDGE")).toBeVisible();
  await expect(page.getByText("COST AND SPREAD ASSUMPTIONS ARE PLACEHOLDERS")).toBeVisible();
  await expect(page.getByText("Research tool, not investment advice.")).toBeVisible();

  // Small sample warning visible on 5-trade fixture.
  await expect(page.getByTestId("overview-small-sample-alert")).toBeVisible();

  // Switch run to empty-trades fixture and verify graceful empty state.
  const runSelect = page.getByLabel("Select run");
  await runSelect.selectOption("fixture_empty_trades");
  await expect(page.getByTestId("empty-trades-state")).toBeVisible();
  await expect(page).toHaveURL(/run=fixture_empty_trades/);

  // Change date range preset to 6M.
  await page.getByRole("button", { name: "6M" }).click();
  await expect(page).toHaveURL(/range=6M/);

  // Reload page and confirm URL-encoded state persisted.
  await page.reload();
  await expect(page.getByTestId("overview-page")).toBeVisible();
  await expect(page.getByLabel("Select run")).toHaveValue("fixture_empty_trades");
  await expect(page.getByRole("button", { name: "6M" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByText("SYNTHETIC DATA - NOT EVIDENCE OF EDGE")).toBeVisible();
});
