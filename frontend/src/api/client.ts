import type {
  AttributionResponse,
  AuthStatusResponse,
  CostSensitivityResponse,
  EquityResponse,
  ErrorDetailResponse,
  FeaturesResponse,
  FillsResponse,
  ForecastsResponse,
  HealthResponse,
  LiveHealthResponse,
  LiveMarketResponse,
  LiveRegimeResponse,
  LiveVolatilityResponse,
  PaperStatusResponse,
  ParameterGridResponse,
  QualityAnomaliesResponse,
  QualityResponse,
  RejectedOrdersResponse,
  ReportContentResponse,
  ReportListResponse,
  RunListResponse,
  RunSummaryResponse,
  SchemaMismatchDetails,
  StressResponse,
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

/** Strictly GET-only fetch wrapper against read-only backend.api data routes. */
async function getJson<T>(path: string): Promise<T> {
  const url = `${API_BASE}${path}`;
  const resp = await fetch(url, {
    method: "GET",
    credentials: "same-origin",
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

  getParameterGrid: (runId: string): Promise<ParameterGridResponse> =>
    getJson<ParameterGridResponse>(`/runs/${encodeURIComponent(runId)}/parameter-grid`),

  getCostSensitivity: (runId: string): Promise<CostSensitivityResponse> =>
    getJson<CostSensitivityResponse>(`/runs/${encodeURIComponent(runId)}/cost-sensitivity`),

  getStress: (runId: string): Promise<StressResponse> =>
    getJson<StressResponse>(`/runs/${encodeURIComponent(runId)}/stress`),

  getRejectedOrders: (runId: string, limit = 500): Promise<RejectedOrdersResponse> =>
    getJson<RejectedOrdersResponse>(
      `/runs/${encodeURIComponent(runId)}/rejected-orders${buildQueryString({ limit })}`,
    ),

  getQuality: (
    runId: string,
    opts?: DateFilterParams & { limit?: number; offset?: number },
  ): Promise<QualityResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      limit: opts?.limit ?? 5000,
      offset: opts?.offset ?? 0,
    });
    return getJson<QualityResponse>(`/runs/${encodeURIComponent(runId)}/quality${qs}`);
  },

  getQualityAnomalies: (
    runId: string,
    opts?: DateFilterParams & { checkName?: string | null; limit?: number; offset?: number },
  ): Promise<QualityAnomaliesResponse> => {
    const qs = buildQueryString({
      from: opts?.from,
      to: opts?.to,
      check_name: opts?.checkName,
      limit: opts?.limit ?? 200,
      offset: opts?.offset ?? 0,
    });
    return getJson<QualityAnomaliesResponse>(
      `/runs/${encodeURIComponent(runId)}/quality/anomalies${qs}`,
    );
  },

  listReports: (runId: string): Promise<ReportListResponse> =>
    getJson<ReportListResponse>(`/runs/${encodeURIComponent(runId)}/reports`),

  getReport: (runId: string, reportName: string): Promise<ReportContentResponse> =>
    getJson<ReportContentResponse>(
      `/runs/${encodeURIComponent(runId)}/reports/${encodeURIComponent(reportName)}`,
    ),

  getPaperStatus: (
    runId: string,
    compareRunId?: string | null,
  ): Promise<PaperStatusResponse> =>
    getJson<PaperStatusResponse>(
      `/runs/${encodeURIComponent(runId)}/paper/status${buildQueryString({ compare: compareRunId })}`,
    ),

  authStatus: (): Promise<AuthStatusResponse> => getJson<AuthStatusResponse>("/auth/status"),

  authLogin: async (token: string): Promise<AuthStatusResponse> => {
    const resp = await fetch(`${API_BASE}/auth/login`, {
      method: "POST",
      credentials: "same-origin",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    });
    if (!resp.ok) {
      throw new ApiClientError(resp.status, {
        error: `http_${resp.status}`,
        message: resp.status === 401 ? "Invalid access token." : `Login failed (HTTP ${resp.status}).`,
        details: {},
      });
    }
    return (await resp.json()) as AuthStatusResponse;
  },

  authLogout: async (): Promise<AuthStatusResponse> => {
    const resp = await fetch(`${API_BASE}/auth/logout`, {
      method: "POST",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
    });
    if (!resp.ok) {
      throw new ApiClientError(resp.status, {
        error: `http_${resp.status}`,
        message: `Logout failed (HTTP ${resp.status}).`,
        details: {},
      });
    }
    return (await resp.json()) as AuthStatusResponse;
  },

  getLiveHealth: (): Promise<LiveHealthResponse> => getJson<LiveHealthResponse>("/live/health"),

  getLiveMarket: (): Promise<LiveMarketResponse> => getJson<LiveMarketResponse>("/live/market"),

  getLiveVolatility: (): Promise<LiveVolatilityResponse> =>
    getJson<LiveVolatilityResponse>("/live/volatility"),

  getLiveRegimes: (): Promise<LiveRegimeResponse> =>
    getJson<LiveRegimeResponse>("/live/regimes"),
};

export const LIVE_SSE_URL = `${API_BASE}/live/stream`;
