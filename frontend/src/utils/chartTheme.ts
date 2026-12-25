import type { PaletteMode } from "../store/urlState";

/**
 * Shared graphite + surgical brass chart palette matching theme.css tokens.
 * Keeps ECharts and Lightweight Charts visually unified with the terminal shell.
 */
export const CHART_TOKENS = {
  bgPanel: "#181a1e",
  axisLabel: "#8f96a0",
  axisLabelBright: "#c2c7cf",
  axisLine: "#363b45",
  splitLine: "#242830",
  accent: "#d4a24c",
  compare: "#6ca6e8",
  purple: "#a894e6",
  amber: "#d4a24c",
  neutral: "#7e8691",
  ink: "#eef0f2",
} as const;

export function getSemanticSeriesColors(palette: PaletteMode) {
  if (palette === "colorblind") {
    return {
      accent: CHART_TOKENS.accent,
      gain: "#2cb5b0",
      loss: "#e3913b",
      compare: "#6ca6e8",
      secondary: "#a894e6",
      amber: "#f0c26b",
      ink: CHART_TOKENS.ink,
    };
  }
  return {
    accent: CHART_TOKENS.accent,
    gain: "#35b887",
    loss: "#e0636a",
    compare: "#6ca6e8",
    secondary: "#a894e6",
    amber: "#d4a24c",
    ink: CHART_TOKENS.ink,
  };
}
