import { expect, test } from "@playwright/test";

test("visit market structure, robustness, data quality, and paper tab with run persistence", async ({
  page,
}) => {
  await page.goto("/?view=structure&run=fixture_standard&range=All");
  await expect(page.getByTestId("market-structure-page")).toBeVisible();
  await expect(page.getByText("India VIX vs ATM IV Agreement by Year")).toBeVisible();

  await page.keyboard.press("8");
  await expect(page.getByTestId("robustness-page")).toBeVisible();
  await expect(page.getByText("Parameter Grid Heatmaps (IN-SAMPLE)")).toBeVisible();

  await page.keyboard.press("9");
  await expect(page.getByTestId("data-quality-page")).toBeVisible();
  await expect(page.getByText("Quality Anomalies Log")).toBeVisible();

  await page.keyboard.press("0");
  await expect(page.getByTestId("paper-trading-page")).toBeVisible();

  // Switch active run to synthetic paper fixture and verify PAPER badge, kill-switch panel & reload persistence.
  await page.getByLabel("Select run").selectOption("fixture_paper");
  await expect(page).toHaveURL(/run=fixture_paper/);
  await expect(page.getByText(/PAPER TRADING RUN/i)).toBeVisible();
  await expect(page.getByText(/Pre-Registered Kill-Switch Criteria/i)).toBeVisible();

  await page.reload();
  await expect(page).toHaveURL(/view=paper/);
  await expect(page).toHaveURL(/run=fixture_paper/);
  await expect(page.getByTestId("paper-trading-page")).toBeVisible();
  await expect(page.getByText(/PAPER TRADING RUN/i)).toBeVisible();
  await expect(page.getByText(/Pre-Registered Kill-Switch Criteria/i)).toBeVisible();
});
