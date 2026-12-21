import { ApiClientError } from "../api/client";

export interface ErrorPanelProps {
  title: string;
  error: unknown;
  onRetry?: () => void;
}

export function ErrorPanel({ title, error, onRetry }: ErrorPanelProps) {
  const isApiErr = error instanceof ApiClientError;
  const isSchemaMismatch = isApiErr && error.isSchemaMismatch;
  const message =
    error instanceof Error ? error.message : "Unexpected error loading read-only data.";

  return (
    <div className="error-panel" role="alert" data-testid="api-error-panel">
      <h3>{isSchemaMismatch ? "Parquet schema mismatch detected" : title}</h3>
      <p style={{ margin: "0 0 6px" }}>{message}</p>
      {isSchemaMismatch && (
        <pre>
          {[
            `Table            : ${error.details.table ?? "unknown"}`,
            `File             : ${error.details.file_path ?? "unknown"}`,
            `Missing columns  : ${(error.details.missing_columns ?? []).join(", ") || "none"}`,
            `Expected required: ${(error.details.expected_required ?? []).join(", ") || "none"}`,
            `Actual columns   : ${(error.details.actual_columns ?? []).join(", ") || "none"}`,
          ].join("\n")}
        </pre>
      )}
      {onRetry && !isSchemaMismatch && (
        <button type="button" className="btn" onClick={onRetry} style={{ marginTop: 8 }}>
          Retry request
        </button>
      )}
    </div>
  );
}
