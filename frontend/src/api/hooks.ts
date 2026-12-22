import { useQuery } from "@tanstack/react-query";
import { ApiClientError, dashboardApi, type DateFilterParams } from "./client";

function shouldRetry(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiClientError) {
    // Do not retry 4xx client errors or deterministic Parquet schema mismatches.
    if (error.status >= 400 && error.status < 500) {
      return false;
    }
    if (error.isSchemaMismatch) {
      return false;
    }
  }
  return failureCount < 2;
}

export function useRunsQuery() {
  return useQuery({
    queryKey: ["runs"],
    queryFn: () => dashboardApi.listRuns(),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunSummaryQuery(runId: string | null) {
  return useQuery({
    queryKey: ["run-summary", runId],
    queryFn: () => dashboardApi.getSummary(runId ?? ""),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunEquityQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  enabled = true,
  maxPoints = 2500,
) {
  return useQuery({
    queryKey: ["run-equity", runId, dateFilter.from ?? null, dateFilter.to ?? null, maxPoints],
    queryFn: () => dashboardApi.getEquity(runId ?? "", { ...dateFilter, maxPoints }),
    enabled: Boolean(runId) && enabled,
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useTradeDetailQuery(runId: string | null, tradeId: string | null) {
  return useQuery({
    queryKey: ["trade-detail", runId, tradeId],
    queryFn: () => dashboardApi.getTradeDetail(runId ?? "", tradeId ?? ""),
    enabled: Boolean(runId) && Boolean(tradeId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunAttributionQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  enabled = true,
  maxPoints = 5000,
) {
  return useQuery({
    queryKey: ["run-attribution", runId, dateFilter.from ?? null, dateFilter.to ?? null, maxPoints],
    queryFn: () => dashboardApi.getAttribution(runId ?? "", { ...dateFilter, maxPoints }),
    enabled: Boolean(runId) && enabled,
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunTradesQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  limit = 500,
) {
  return useQuery({
    queryKey: ["run-trades", runId, dateFilter.from ?? null, dateFilter.to ?? null, limit],
    queryFn: () => dashboardApi.getTrades(runId ?? "", { ...dateFilter, limit }),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunForecastsQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  enabled = true,
) {
  return useQuery({
    queryKey: ["run-forecasts", runId, dateFilter.from ?? null, dateFilter.to ?? null],
    queryFn: () => dashboardApi.getForecasts(runId ?? "", dateFilter),
    enabled: Boolean(runId) && enabled,
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunFillsQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  enabled = true,
  limit = 2000,
) {
  return useQuery({
    queryKey: ["run-fills", runId, dateFilter.from ?? null, dateFilter.to ?? null, limit],
    queryFn: () => dashboardApi.getFills(runId ?? "", { ...dateFilter, limit }),
    enabled: Boolean(runId) && enabled,
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunFeaturesQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  cols?: string[],
  enabled = true,
) {
  const colsKey = cols ? cols.join(",") : "*";
  return useQuery({
    queryKey: ["run-features", runId, dateFilter.from ?? null, dateFilter.to ?? null, colsKey],
    queryFn: () =>
      dashboardApi.getFeatures(runId ?? "", {
        ...dateFilter,
        ...(cols ? { cols } : {}),
        maxPoints: 3000,
      }),
    enabled: Boolean(runId) && enabled,
    staleTime: 60_000,
    retry: shouldRetry,
  });
}
