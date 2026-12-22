import fs from "node:fs";
import path from "node:path";
import { chromium } from "@playwright/test";

const OUT_DIR = path.resolve(import.meta.dirname, "..", "..", "docs", "screenshots");
const BASE_URL = process.env.DASHBOARD_URL ?? "http://127.0.0.1:5173";
const RUN_ID = process.env.SCREENSHOT_RUN_ID ?? "fixture_standard";

const VIEWS = [
  ["01_overview", "overview", "overview-page"],
  ["02_strategy", "strategy", "strategy-page"],
  ["03_volatility", "volatility", "volatility-page"],
  ["04_equity_risk", "equity", "equity-risk-page"],
  ["05_trade_inspector", "trades", "trade-inspector-page"],
  ["06_attribution", "attribution", "attribution-page"],
  ["07_market_structure", "structure", "market-structure-page"],
  ["08_robustness", "robustness", "robustness-page"],
  ["09_data_quality", "quality", "data-quality-page"],
  ["10_paper_trading", "paper", "paper-trading-page"],
];

fs.mkdirSync(OUT_DIR, { recursive: true });

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

try {
  for (const [slug, viewId, testId] of VIEWS) {
    const run = viewId === "paper" ? "fixture_paper" : RUN_ID;
    const url = `${BASE_URL}/?view=${viewId}&run=${run}&range=All`;
    await page.goto(url, { waitUntil: "networkidle" });
    await page.getByTestId(testId).waitFor({ state: "visible", timeout: 15_000 });
    await page.waitForTimeout(350);
    const outPath = path.join(OUT_DIR, `${slug}.png`);
    await page.screenshot({ path: outPath, fullPage: true });
    console.log(`Captured ${path.relative(process.cwd(), outPath)}`);
  }
} finally {
  await browser.close();
}
