import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { dashboardApi } from "../api/client";
import { useAuthStatusQuery, useLiveCollectorStream, type LiveStreamState } from "../api/hooks";
import type {
  LiveHealthResponse,
  LiveMarketResponse,
  LiveVolatilityResponse,
} from "../api/types";

const MAX_CLOSED_BARS_IN_MEMORY = 78;
export const STALE_AGE_THRESHOLD_SECONDS = 60;

export interface LiveStreamContextValue {
  authLoading: boolean;
  authError: boolean;
  authEnabled: boolean;
  authenticated: boolean;
  streamState: LiveStreamState;
  restLoading: boolean;
  restError: string | null;
  health: LiveHealthResponse | null;
  market: LiveMarketResponse | null;
  volatility: LiveVolatilityResponse | null;
  isStale: boolean;
  refetchAuth: () => Promise<void>;
  refreshRest: () => Promise<void>;
  login: (token: string) => Promise<void>;
  logout: () => Promise<void>;
}

const DEFAULT_VALUE: LiveStreamContextValue = {
  authLoading: false,
  authError: false,
  authEnabled: false,
  authenticated: false,
  streamState: "disabled",
  restLoading: false,
  restError: null,
  health: null,
  market: null,
  volatility: null,
  isStale: false,
  refetchAuth: async () => undefined,
  refreshRest: async () => undefined,
  login: async () => undefined,
  logout: async () => undefined,
};

const LiveStreamContext = createContext<LiveStreamContextValue | null>(null);

function capMarketBars(m: LiveMarketResponse | null): LiveMarketResponse | null {
  if (!m) {
    return null;
  }
  const bars = m.closed_spot_5m ?? [];
  if (bars.length <= MAX_CLOSED_BARS_IN_MEMORY) {
    return m;
  }
  return {
    ...m,
    closed_spot_5m: bars.slice(bars.length - MAX_CLOSED_BARS_IN_MEMORY),
  };
}

export function isLiveHealthStale(health: LiveHealthResponse | null): boolean {
  if (!health) {
    return false;
  }
  if (health.status === "stale") {
    return true;
  }
  return (
    health.market_is_open === true &&
    health.last_part_age_seconds != null &&
    health.last_part_age_seconds > STALE_AGE_THRESHOLD_SECONDS
  );
}

export function LiveStreamProvider({ children }: { children: ReactNode }) {
  const authQ = useAuthStatusQuery();
  const authEnabled = authQ.data?.auth_enabled ?? false;
  const authenticated = authQ.data?.authenticated ?? false;
  const active = authEnabled && authenticated;

  const [restHealth, setRestHealth] = useState<LiveHealthResponse | null>(null);
  const [restMarket, setRestMarket] = useState<LiveMarketResponse | null>(null);
  const [restVol, setRestVol] = useState<LiveVolatilityResponse | null>(null);
  const [restLoading, setRestLoading] = useState(false);
  const [restError, setRestError] = useState<string | null>(null);

  const sse = useLiveCollectorStream(active);

  const refreshRest = useCallback(async () => {
    if (!active) {
      return;
    }
    setRestLoading(true);
    setRestError(null);
    try {
      const [h, m, v] = await Promise.all([
        dashboardApi.getLiveHealth(),
        dashboardApi.getLiveMarket(),
        dashboardApi.getLiveVolatility(),
      ]);
      setRestHealth(h);
      setRestMarket(capMarketBars(m));
      setRestVol(v);
    } catch (err) {
      setRestError(err instanceof Error ? err.message : "Failed to fetch live snapshot.");
    } finally {
      setRestLoading(false);
    }
  }, [active]);

  useEffect(() => {
    if (active) {
      void refreshRest();
    } else {
      setRestHealth(null);
      setRestMarket(null);
      setRestVol(null);
      setRestError(null);
    }
  }, [active, refreshRest]);

  const refetchAuth = useCallback(async () => {
    await authQ.refetch();
  }, [authQ]);

  const login = useCallback(
    async (token: string) => {
      await dashboardApi.authLogin(token);
      await authQ.refetch();
    },
    [authQ],
  );

  const logout = useCallback(async () => {
    await dashboardApi.authLogout();
    await authQ.refetch();
  }, [authQ]);

  const health = sse.health ?? restHealth;
  const market = useMemo(() => capMarketBars(sse.market ?? restMarket), [sse.market, restMarket]);
  const volatility = sse.volatility ?? restVol;
  const isStale = isLiveHealthStale(health);

  const value = useMemo<LiveStreamContextValue>(
    () => ({
      authLoading: authQ.isLoading,
      authError: authQ.isError,
      authEnabled,
      authenticated,
      streamState: sse.streamState,
      restLoading,
      restError,
      health,
      market,
      volatility,
      isStale,
      refetchAuth,
      refreshRest,
      login,
      logout,
    }),
    [
      authQ.isLoading,
      authQ.isError,
      authEnabled,
      authenticated,
      sse.streamState,
      restLoading,
      restError,
      health,
      market,
      volatility,
      isStale,
      refetchAuth,
      refreshRest,
      login,
      logout,
    ],
  );

  return <LiveStreamContext.Provider value={value}>{children}</LiveStreamContext.Provider>;
}

/** Hook consuming shared live stream state; falls back safely when rendered outside provider. */
export function useLiveStream(): LiveStreamContextValue {
  return useContext(LiveStreamContext) ?? DEFAULT_VALUE;
}
