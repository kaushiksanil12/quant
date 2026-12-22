export interface SkeletonProps {
  label?: string;
}

/** Compact loading skeleton for lazy-loaded research panes and API fetches. */
export function PageSkeleton({ label = "Loading research pane…" }: SkeletonProps) {
  return (
    <div className="skeleton-page" role="status" aria-busy="true" aria-label={label}>
      <div className="skeleton-bar skeleton-title" />
      <div className="skeleton-grid">
        <div className="skeleton-card" />
        <div className="skeleton-card" />
        <div className="skeleton-card" />
        <div className="skeleton-card" />
      </div>
      <div className="skeleton-panel" />
      <span className="sr-only">{label}</span>
    </div>
  );
}
