import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ApiClientError, LIVE_SSE_URL, dashboardApi, type DateFilterParams } from "./client";
import type {
  LiveHealthResponse,
  LiveMarketResponse,
  LiveVolatilityResponse,
} from "./types";

function shouldRetry(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiClientError) {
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

export function useParameterGridQuery(runId: string | null) {
  return useQuery({
    queryKey: ["parameter-grid", runId],
    queryFn: () => dashboardApi.getParameterGrid(runId ?? ""),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useCostSensitivityQuery(runId: string | null) {
  return useQuery({
    queryKey: ["cost-sensitivity", runId],
    queryFn: () => dashboardApi.getCostSensitivity(runId ?? ""),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useStressQuery(runId: string | null) {
  return useQuery({
    queryKey: ["stress", runId],
    queryFn: () => dashboardApi.getStress(runId ?? ""),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRejectedOrdersQuery(runId: string | null) {
  return useQuery({
    queryKey: ["rejected-orders", runId],
    queryFn: () => dashboardApi.getRejectedOrders(runId ?? "", 500),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useQualityQuery(runId: string | null, dateFilter: DateFilterParams) {
  return useQuery({
    queryKey: ["quality", runId, dateFilter.from ?? null, dateFilter.to ?? null],
    queryFn: () => dashboardApi.getQuality(runId ?? "", { ...dateFilter, limit: 5000 }),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useQualityAnomaliesQuery(
  runId: string | null,
  dateFilter: DateFilterParams,
  checkName?: string | null,
) {
  return useQuery({
    queryKey: [
      "quality-anomalies",
      runId,
      dateFilter.from ?? null,
      dateFilter.to ?? null,
      checkName ?? null,
    ],
    queryFn: () =>
      dashboardApi.getQualityAnomalies(runId ?? "", {
        ...dateFilter,
        checkName: checkName ?? null,
        limit: 200,
      }),
    enabled: Boolean(runId),
    staleTime: 60_000,
    retry: shouldRetry,
  });
}

export function useRunReportQuery(runId: string | null, reportName: string, enabled = true) {
  return useQuery({
    queryKey: ["run-report", runId, reportName],
    queryFn: () => dashboardApi.getReport(runId ?? "", reportName),
    enabled: Boolean(runId) && enabled,
    staleTime: 60_000,
    retry: false,
  });
}

export function usePaperStatusQuery(runId: string | null, compareRunId?: string | null) {
  return useQuery({
    queryKey: ["paper-status", runId, compareRunId ?? null],
    queryFn: () => dashboardApi.getPaperStatus(runId ?? "", compareRunId),
    enabled: Boolean(runId),
    staleTime: 30_000,
    retry: shouldRetry,
  });
}

export function useAuthStatusQuery() {
  return useQuery({
    queryKey: ["auth-status"],
    queryFn: () => dashboardApi.authStatus(),
    staleTime: 10_000,
    retry: false,
  });
}

export type LiveStreamState = "connecting" | "live" | "reconnecting" | "disabled";

export function useLiveCollectorStream(enabled: boolean) {
  const [streamState, setStreamState] = useState<LiveStreamState>(
    enabled ? "connecting" : "disabled",
  );
  const [health, setHealth] = useState<LiveHealthResponse | null>(null);
  const [market, setMarket] = useState<LiveMarketResponse | null>(null);
  const [volatility, setVolatility] = useState<LiveVolatilityResponse | null>(null);

  useEffect(() => {
    if (!enabled || typeof EventSource === "undefined") {
      setStreamState("disabled");
      return;
    }

    let closed = false;
    let es: EventSource | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;

    const connect = () => {
      if (closed) {
        return;
      }
      setStreamState(attempt === 0 ? "connecting" : "reconnecting");
      es = new EventSource(LIVE_SSE_URL, { withCredentials: true });
      es.onopen = () => {
        attempt = 0;
        setStreamState("live");
      };
      es.addEventListener("health", (ev: MessageEvent<string>) => {
        try {
          setHealth(JSON.parse(ev.data) as LiveHealthResponse);
          setStreamState("live");
        } catch {
          // Ignore malformed event frame.
        }
      });
      es.addEventListener("market", (ev: MessageEvent<string>) => {
        try {
          setMarket(JSON.parse(ev.data) as LiveMarketResponse);
        } catch {
          // Ignore malformed event frame.
        }
      });
      es.addEventListener("volatility", (ev: MessageEvent<string>) => {
        try {
          setVolatility(JSON.parse(ev.data) as LiveVolatilityResponse);
        } catch {
          // Ignore malformed event frame.
        }
      });
      es.onerror = () => {
        if (es) {
          es.close();
          es = null;
        }
        if (closed) {
          return;
        }
        attempt += 1;
        setStreamState("reconnecting");
        const delayMs = Math.min(30_000, 1000 * Math.pow(2, Math.min(attempt, 5)));
        retryTimer = setTimeout(connect, delayMs);
      };
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) {
        clearTimeout(retryTimer);
      }
      if (es) {
        es.close();
      }
    };
  }, [enabled]);

  return { streamState, health, market, volatility };
}
