import type {
  AttributionResponse,
  EquityResponse,
  ErrorDetailResponse,
  FeaturesResponse,
  FillsResponse,
  ForecastsResponse,
  HealthResponse,
  RunListResponse,
  RunSummaryResponse,
  SchemaMismatchDetails,
  TradeDetailResponse,
  TradesResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "/api";

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly details: SchemaMismatchDetails;

  constructor(status: number, payload: ErrorDetailResponse) {
    super(payload.message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = payload.error;
    this.details = payload.details;
  }

  get isSchemaMismatch(): boolean {
    return this.code === "schema_mismatch";
  }
}

function buildQueryString(params: Record<string, string | number | null | undefined>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== null && v !== undefined && v !== "") {
      qs.set(k, String(v));
    }
  }
  const encoded = qs.toString();
  return encoded ? `?${encoded}` : "";
}

/** Strictly GET-only fetch wrapper against read-only dashboard_api. */
async function getJson<T>(path: string): Promise<T> {
  const url = `${API_BASE}${path}`;
  const resp = await fetch(url, {
    method: "GET",
    headers: { Accept: "application/json" },
  });

  if (!resp.ok) {
    let payload: ErrorDetailResponse = {
      error: `http_${resp.status}`,
      message: `API request failed with HTTP ${resp.status} for ${path}`,
      details: {},
    };
    try {
      const parsed = (await resp.json()) as Partial<ErrorDetailResponse>;
      if (parsed && typeof parsed.message === "string") {
        payload = {
          error: typeof parsed.error === "string" ? parsed.error : payload.error,
          message: parsed.message,
          details: parsed.details ?? {},
        };
      }
    } catch {
      // Retain generic HTTP error message when body is not JSON.
    }
    throw new ApiClientError(resp.status, payload);
  }

  return (await resp.json()) as T;
}

export interface DateFilterParams {
  from?: string | null;
  to?: string | null;
}

export const dashboardApi = {
  health: (): Promise<HealthResponse> => getJson<HealthResponse>("/health"),

  listRuns: (): Promise<RunListResponse> => getJson<RunListResponse>("/runs"),

  getSummary: (runId: string): Promise<RunSummaryResponse> =>
    getJson<RunSummaryResponse>(`/runs/${encodeURIComponent(runId)}/summary`),

  getEquity: (
    runId: string,
    opts?: DateFilterParams & { maxPoints?: number },
  ): Promise<EquityResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      max_points: opts?.maxPoints ?? 2500,
    });
    return getJson<EquityResponse>(`/runs/${encodeURIComponent(runId)}/equity${qs}`);
  },

  getTrades: (
    runId: string,
    opts?: DateFilterParams & { limit?: number; offset?: number },
  ): Promise<TradesResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      limit: opts?.limit ?? 500,
      offset: opts?.offset ?? 0,
    });
    return getJson<TradesResponse>(`/runs/${encodeURIComponent(runId)}/trades${qs}`);
  },

  getTradeDetail: (runId: string, tradeId: string): Promise<TradeDetailResponse> =>
    getJson<TradeDetailResponse>(
      `/runs/${encodeURIComponent(runId)}/trades/${encodeURIComponent(tradeId)}`,
    ),

  getAttribution: (
    runId: string,
    opts?: DateFilterParams & { maxPoints?: number },
  ): Promise<AttributionResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      max_points: opts?.maxPoints ?? 5000,
    });
    return getJson<AttributionResponse>(`/runs/${encodeURIComponent(runId)}/attribution${qs}`);
  },

  getForecasts: (
    runId: string,
    opts?: DateFilterParams & { maxPoints?: number },
  ): Promise<ForecastsResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      max_points: opts?.maxPoints ?? 2500,
    });
    return getJson<ForecastsResponse>(`/runs/${encodeURIComponent(runId)}/forecasts${qs}`);
  },

  getFills: (
    runId: string,
    opts?: DateFilterParams & { tradeTag?: string | null; limit?: number; offset?: number },
  ): Promise<FillsResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      trade_tag: opts?.tradeTag,
      limit: opts?.limit ?? 2000,
      offset: opts?.offset ?? 0,
    });
    return getJson<FillsResponse>(`/runs/${encodeURIComponent(runId)}/fills${qs}`);
  },

  getFeatures: (
    runId: string,
    opts?: DateFilterParams & { cols?: string[]; maxPoints?: number },
  ): Promise<FeaturesResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      cols: opts?.cols?.join(","),
      max_points: opts?.maxPoints ?? 3000,
    });
    return getJson<FeaturesResponse>(`/runs/${encodeURIComponent(runId)}/features${qs}`);
  },
};
