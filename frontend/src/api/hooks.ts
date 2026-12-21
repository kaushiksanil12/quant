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
) {
  return useQuery({
    queryKey: ["run-equity", runId, dateFilter.from ?? null, dateFilter.to ?? null],
    queryFn: () => dashboardApi.getEquity(runId ?? "", dateFilter),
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
