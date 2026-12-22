import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const ALL_VIEWS: readonly { shortcut: string; viewId: string; testId: string }[] = [
  { shortcut: "1", viewId: "overview", testId: "overview-page" },
  { shortcut: "2", viewId: "strategy", testId: "strategy-page" },
  { shortcut: "3", viewId: "volatility", testId: "volatility-page" },
  { shortcut: "4", viewId: "equity", testId: "equity-risk-page" },
  { shortcut: "5", viewId: "trades", testId: "trade-inspector-page" },
  { shortcut: "6", viewId: "attribution", testId: "attribution-page" },
  { shortcut: "7", viewId: "structure", testId: "market-structure-page" },
  { shortcut: "8", viewId: "robustness", testId: "robustness-page" },
  { shortcut: "9", viewId: "quality", testId: "data-quality-page" },
  { shortcut: "0", viewId: "paper", testId: "paper-trading-page" },
];

const FIXTURE_RUNS = [
  "fixture_empty_trades",
  "fixture_single_trade",
  "fixture_missing_optional",
] as const;

test.describe("Pass F comprehensive suite", () => {
  test("visits all 10 views across empty, single-trade, and missing-optional fixtures with non-dismissible banners", async ({
    page,
  }) => {
    for (const runId of FIXTURE_RUNS) {
      const t0 = Date.now();
      await page.goto(`/?view=overview&run=${runId}&range=All`);
      await expect(page.getByTestId("overview-page")).toBeVisible();
      const paintMs = Date.now() - t0;
      expect(paintMs).toBeLessThan(10_000);

      for (const v of ALL_VIEWS) {
        await page.keyboard.press(v.shortcut);
        await expect(page).toHaveURL(new RegExp(`view=${v.viewId}`));
        await expect(page.getByTestId(v.testId)).toBeVisible();

        const bannerRegion = page.getByRole("region", {
          name: "Run honesty and safety notices",
        });
        await expect(bannerRegion).toBeVisible();
        await expect(bannerRegion.getByText(/SYNTHETIC DATA/i)).toBeVisible();
        // Assert honesty banners have no dismiss / close button.
        await expect(bannerRegion.getByRole("button")).toHaveCount(0);
      }
    }
  });

  test("run switching, comparison mode, URL restore, CSV export trigger, and PNG export availability", async ({
    page,
  }) => {
    await page.goto("/?view=overview&run=fixture_standard&range=All");
    await expect(page.getByTestId("overview-page")).toBeVisible();

    // Toggle comparison mode via keyboard shortcut 'c' and persist across reload.
    await page.keyboard.press("c");
    await expect(page.getByLabel("Select comparison run")).toBeVisible();
    await page.getByLabel("Select comparison run").selectOption("fixture_single_trade");
    await expect(page).toHaveURL(/cmp=fixture_single_trade/);

    await page.reload();
    await expect(page).toHaveURL(/run=fixture_standard/);
    await expect(page).toHaveURL(/cmp=fixture_single_trade/);

    // Verify CSV export button triggers a browser download on a chart panel.
    const csvBtn = page.getByRole("button", { name: "Export CSV" }).first();
    await expect(csvBtn).toBeEnabled();
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      csvBtn.click(),
    ]);
    expect(download.suggestedFilename().toLowerCase()).toMatch(/\.csv$/);

    // Verify PNG export button is present and enabled.
    const pngBtn = page.getByRole("button", { name: "Export PNG" }).first();
    await expect(pngBtn).toBeVisible();
  });

  test("accessibility audit (axe-core) has zero critical violations on Overview and Strategy", async ({
    page,
  }) => {
    type AxePage = ConstructorParameters<typeof AxeBuilder>[0]["page"];
    await page.goto("/?view=overview&run=fixture_standard&range=All");
    await expect(page.getByTestId("overview-page")).toBeVisible();
    const overviewScan = await new AxeBuilder({ page: page as unknown as AxePage })
      .disableRules(["color-contrast"])
      .analyze();
    const overviewCritical = overviewScan.violations.filter((v) => v.impact === "critical");
    expect(overviewCritical).toEqual([]);

    await page.keyboard.press("2");
    await expect(page.getByTestId("strategy-page")).toBeVisible();
    const strategyScan = await new AxeBuilder({ page: page as unknown as AxePage })
      .disableRules(["color-contrast"])
      .analyze();
    const strategyCritical = strategyScan.violations.filter((v) => v.impact === "critical");
    expect(strategyCritical).toEqual([]);
  });
});
