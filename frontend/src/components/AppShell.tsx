import { useEffect, type ReactNode } from "react";
import { FOOTER_DISCLAIMER_TEXT, type BannerMessage, type RunListItem } from "../api/types";
import type { DashboardViewId } from "../store/urlState";
import { useDashboardStore } from "../store/useDashboardStore";
import { DATE_PRESETS } from "../utils/dateRange";
import { HonestyBanners } from "./HonestyBanners";
import { LiveStatusStrip } from "./LiveStatusStrip";

export interface NavItemConfig {
  id: DashboardViewId;
  label: string;
  shortcut: string;
  group: "Live desk" | "Research" | "Operations";
}

const NAV_GROUPS: readonly NavItemConfig["group"][] = ["Live desk", "Research", "Operations"];

const NAV_ITEMS: readonly NavItemConfig[] = [
  { id: "live", label: "Live market", shortcut: "L", group: "Live desk" },
  { id: "overview", label: "Overview", shortcut: "1", group: "Research" },
  { id: "strategy", label: "Strategy chart", shortcut: "2", group: "Research" },
  { id: "volatility", label: "Volatility", shortcut: "3", group: "Research" },
  { id: "equity", label: "Equity & risk", shortcut: "4", group: "Research" },
  { id: "trades", label: "Trade inspector", shortcut: "5", group: "Research" },
  { id: "attribution", label: "Attribution", shortcut: "6", group: "Research" },
  { id: "structure", label: "Market structure", shortcut: "7", group: "Research" },
  { id: "robustness", label: "Robustness", shortcut: "8", group: "Research" },
  { id: "quality", label: "Data quality", shortcut: "9", group: "Operations" },
  { id: "paper", label: "Paper trading", shortcut: "0", group: "Operations" },
];

export interface AppShellProps {
  runs: RunListItem[];
  activeRun: RunListItem | null;
  banners: BannerMessage[];
  isSynthetic: boolean;
  isPlaceholderCosts: boolean;
  children: ReactNode;
}

export function AppShell({
  runs,
  activeRun,
  banners,
  isSynthetic,
  isPlaceholderCosts,
  children,
}: AppShellProps) {
  const view = useDashboardStore((s) => s.view);
  const runId = useDashboardStore((s) => s.runId);
  const compareEnabled = useDashboardStore((s) => s.compareEnabled);
  const compareRunId = useDashboardStore((s) => s.compareRunId);
  const datePreset = useDashboardStore((s) => s.datePreset);
  const palette = useDashboardStore((s) => s.palette);

  const setView = useDashboardStore((s) => s.setView);
  const setRunId = useDashboardStore((s) => s.setRunId);
  const setCompareEnabled = useDashboardStore((s) => s.setCompareEnabled);
  const setCompareRunId = useDashboardStore((s) => s.setCompareRunId);
  const setDatePreset = useDashboardStore((s) => s.setDatePreset);
  const setPalette = useDashboardStore((s) => s.setPalette);
  const syncFromWindowUrl = useDashboardStore((s) => s.syncFromWindowUrl);

  useEffect(() => {
    const onPopState = () => syncFromWindowUrl();
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [syncFromWindowUrl]);

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "SELECT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (ev.metaKey || ev.ctrlKey || ev.altKey) {
        return;
      }
      const match = NAV_ITEMS.find(
        (item) => item.shortcut.toLowerCase() === ev.key.toLowerCase(),
      );
      if (match) {
        ev.preventDefault();
        setView(match.id);
      } else if (ev.key.toLowerCase() === "c") {
        ev.preventDefault();
        setCompareEnabled(!compareEnabled);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [compareEnabled, setCompareEnabled, setView]);

  const compareCandidates = runs.filter((r) => r.id !== (activeRun?.id ?? runId));

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-name">
            <span className="brand-wordmark">QUAT</span>
            <span className="brand-sub">NIFTY Terminal</span>
          </span>
          <span className="pill pill-readonly">READ-ONLY</span>
          {activeRun?.kind === "paper" && <span className="pill pill-paper">PAPER</span>}
        </div>

        <div className="topbar-controls">
          <label className="control-group">
            <span className="control-label">Run</span>
            <select
              aria-label="Select run"
              className="select-input tabular"
              value={activeRun?.id ?? runId ?? ""}
              onChange={(ev) => setRunId(ev.target.value || null)}
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                  {r.kind === "paper" ? " [PAPER]" : ""}
                  {r.is_synthetic ? " [SYN]" : ""}
                </option>
              ))}
            </select>
          </label>

          <div className="control-group" role="group" aria-label="Date range presets">
            <span className="control-label">Range</span>
            <div className="preset-strip">
              {DATE_PRESETS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className={`preset-btn ${datePreset === preset ? "active" : ""}`}
                  aria-pressed={datePreset === preset}
                  onClick={() => setDatePreset(preset)}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>

          <span className="topbar-divider" aria-hidden="true" />

          <button
            type="button"
            className={`btn ${compareEnabled ? "btn-active" : ""}`}
            aria-pressed={compareEnabled}
            onClick={() => {
              const next = !compareEnabled;
              setCompareEnabled(next);
              if (next && !compareRunId && compareCandidates[0]) {
                setCompareRunId(compareCandidates[0].id);
              }
            }}
          >
            Compare
          </button>

          {compareEnabled && (
            <label className="control-group">
              <span className="control-label">vs</span>
              <select
                aria-label="Select comparison run"
                className="select-input tabular"
                value={compareRunId ?? ""}
                onChange={(ev) => setCompareRunId(ev.target.value || null)}
              >
                <option value="">None</option>
                {compareCandidates.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name}
                  </option>
                ))}
              </select>
            </label>
          )}

          <button
            type="button"
            className={`btn ${palette === "colorblind" ? "btn-active" : ""}`}
            aria-pressed={palette === "colorblind"}
            onClick={() => setPalette(palette === "colorblind" ? "default" : "colorblind")}
            title="Toggle colorblind-safe teal/amber palette"
          >
            {palette === "colorblind" ? "Colorblind-safe" : "Default palette"}
          </button>
        </div>
      </header>

      <LiveStatusStrip />

      <HonestyBanners
        banners={banners}
        isSynthetic={isSynthetic}
        isPlaceholderCosts={isPlaceholderCosts}
        isPaper={activeRun?.kind === "paper"}
      />

      <div className="workspace">
        <nav className="sidebar" aria-label="Dashboard views">
          {NAV_GROUPS.map((group) => (
            <div key={group} className="nav-section">
              <div className="nav-section-label">{group}</div>
              {NAV_ITEMS.filter((item) => item.group === group).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`nav-item ${view === item.id ? "active" : ""}`}
                  aria-current={view === item.id ? "page" : undefined}
                  onClick={() => setView(item.id)}
                >
                  <span className="nav-item-left">
                    <span className="nav-key">{item.shortcut}</span>
                    <span>{item.label}</span>
                  </span>
                </button>
              ))}
            </div>
          ))}
          <div className="sidebar-footer">
            Paper research only. No real order placement endpoints exist in this app.
          </div>
        </nav>

        <main id="main-content" className="main-content" tabIndex={-1}>
          {children}
        </main>
      </div>

      <footer className="app-footer">
        <span>{FOOTER_DISCLAIMER_TEXT}</span>
        <span className="tabular">
          Read-only research interface · GET endpoints only · Shortcuts: L live, 1–0 views, C compare
        </span>
      </footer>
    </div>
  );
}
