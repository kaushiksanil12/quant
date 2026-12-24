"""Read-only DuckDB-backed data service powering all dashboard API endpoints."""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Literal

import numpy as np

from core.contracts.config_base import ConfigLoadError, read_yaml_mapping
from core.contracts.paths import (
    CONFIGS_STRATEGIES_DIR,
    gold_spreads_dir,
    nse_fo_silver_dir,
)
from dashboard_api.cache import QueryCache, compute_file_fingerprint
from dashboard_api.config import (
    DashboardRunsConfig,
    ResolvedRunPaths,
    inspect_costs_yaml_placeholders,
    read_run_metadata_json,
)
from dashboard_api.db import (
    inspect_parquet_columns,
    query_parquet_dicts,
    resolve_parquet_target,
    validate_parquet_schema,
)
from dashboard_api.downsampling import downsample_rows_minmax
from dashboard_api.schemas import (
    COST_BREAKDOWN_SCHEMA,
    COST_SENSITIVITY_SCHEMA,
    DAILY_FEATURES_SCHEMA,
    DAILY_QUALITY_SCHEMA,
    EQUITY_CURVE_SCHEMA,
    FEATURE_COLUMN_ALIASES,
    FORECASTS_SCHEMA,
    IN_SAMPLE_GRID_LABEL,
    LOW_SAMPLE_TRADE_THRESHOLD,
    METRICS_SCHEMA,
    PAPER_TRADES_SCHEMA,
    PARAMETER_GRID_SCHEMA,
    PLACEHOLDER_COST_BANNER,
    QUALITY_ANOMALIES_SCHEMA,
    RAW_PREDICTIONS_SCHEMA,
    REJECTED_ORDERS_SCHEMA,
    STRESS_SCENARIOS_SCHEMA,
    SYNTHETIC_BANNER,
    TRADE_LOG_SCHEMA,
    WALK_FORWARD_METRICS_SCHEMA,
    AttributionResponse,
    AttributionSeriesPoint,
    BannerMessage,
    BootstrapCiBand,
    CostSensitivityResponse,
    DailyPnlDistribution,
    DistributionBin,
    DsrAssumptionRow,
    EquityPoint,
    EquityResponse,
    FeaturesResponse,
    FillsResponse,
    FoldBoundary,
    ForecastPoint,
    ForecastsResponse,
    GreekAttributionItem,
    KillSwitchLimits,
    LegCostRow,
    MarginShortfallEvent,
    MetricScopeRecord,
    PaperStatusResponse,
    ParameterGridResponse,
    QualityAnomaliesResponse,
    QualityResponse,
    QualitySummary,
    RejectedOrdersResponse,
    ReportContentResponse,
    ReportListResponse,
    RunListItem,
    RunListResponse,
    RunSummaryResponse,
    SampleSizeMeta,
    SignalVsFillRow,
    StressResponse,
    TradeDetailResponse,
    TradesResponse,
    TradeSummaryRow,
    TradeTimelinePoint,
    WalkForwardMetricRow,
    YearlyAttributionRow,
    YearlyCostBreakdownRow,
)

_EULER_GAMMA = 0.5772156649015329
_TRADING_DAYS_PER_YEAR = 252.0


class RunNotFoundError(LookupError):
    """Raised when an unknown run id is requested."""


class TradeNotFoundError(LookupError):
    """Raised when an unknown trade/position id is requested."""


class ReportNotFoundError(LookupError):
    """Raised when an unknown or unsafe markdown report name is requested."""


class InvalidQueryParameterError(ValueError):
    """Raised on invalid query filters (e.g. ``from > to`` or unknown feature column)."""


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Acklam-style rational inverse standard normal CDF for DSR expected max benchmark."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _compute_drawdown_series_pct(
    equity: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return underwater drawdown in percent (``0.0`` at peak, negative below peak)."""
    if equity.size == 0:
        return np.empty(0, dtype=np.float64)
    running_max = np.maximum.accumulate(equity)
    dd = np.zeros_like(equity, dtype=np.float64)
    valid = running_max > 0.0
    dd[valid] = 100.0 * (equity[valid] / running_max[valid] - 1.0)
    return dd


def _compute_rolling_sharpe(
    returns: np.ndarray[Any, np.dtype[np.float64]],
    window: int,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    n = returns.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window or window < 2:
        return out
    sqrt_ann = math.sqrt(_TRADING_DAYS_PER_YEAR)
    for idx in range(window - 1, n):
        slice_r = returns[idx - window + 1 : idx + 1]
        std = float(np.std(slice_r, ddof=1))
        if std > 1e-12:
            out[idx] = sqrt_ann * float(np.mean(slice_r)) / std
    return out


def _compute_daily_pnl_stats(
    daily_pnl: np.ndarray[Any, np.dtype[np.float64]],
) -> DailyPnlDistribution | None:
    finite = daily_pnl[np.isfinite(daily_pnl)]
    n = int(finite.size)
    if n == 0:
        return None
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if n > 1 else 0.0
    skew: float | None = None
    kurt: float | None = None
    if n >= 3 and std > 1e-12:
        centered = (finite - mean) / std
        skew = float(np.mean(centered**3))
    if n >= 4 and std > 1e-12:
        centered = (finite - mean) / std
        kurt = float(np.mean(centered**4) - 3.0)
    return DailyPnlDistribution(
        count=n,
        mean_inr=mean,
        std_inr=std,
        skewness=skew,
        excess_kurtosis=kurt,
        min_inr=float(np.min(finite)),
        max_inr=float(np.max(finite)),
    )


def _build_dist_bins(
    arr: np.ndarray[Any, np.dtype[np.float64]],
    n_bins: int = 20,
) -> list[DistributionBin]:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return []
    lo = float(np.min(fin))
    hi = float(np.max(fin))
    if abs(hi - lo) < 1e-12:
        return [
            DistributionBin(
                label=f"{lo:.2f}",
                bin_min=lo,
                bin_max=hi,
                count=int(fin.size),
            )
        ]
    counts, edges = np.histogram(fin, bins=n_bins)
    out: list[DistributionBin] = []
    for i, cnt in enumerate(counts):
        b_lo = float(edges[i])
        b_hi = float(edges[i + 1])
        mid = 0.5 * (b_lo + b_hi)
        out.append(
            DistributionBin(
                label=f"{mid:.2f}",
                bin_min=b_lo,
                bin_max=b_hi,
                count=int(cnt),
            )
        )
    return out


def _compute_block_bootstrap_cis(
    daily_returns: np.ndarray[Any, np.dtype[np.float64]],
    *,
    seed: int = 42,
    n_bootstrap: int = 400,
    block_length: int = 20,
    confidence_level: float = 0.95,
) -> list[BootstrapCiBand]:
    finite = daily_returns[np.isfinite(daily_returns)]
    n = int(finite.size)
    if n < 10:
        return []
    eff_block = max(2, min(block_length, n // 2))
    num_blocks = math.ceil(n / eff_block)
    rng = np.random.default_rng(seed)
    sqrt_ann = math.sqrt(_TRADING_DAYS_PER_YEAR)

    base_std = float(np.std(finite, ddof=1))
    obs_sr = (sqrt_ann * float(np.mean(finite)) / base_std) if base_std > 1e-12 else 0.0
    base_eq = np.cumprod(1.0 + finite)
    obs_dd = float(-np.min(_compute_drawdown_series_pct(base_eq)))

    boot_srs = np.empty(n_bootstrap, dtype=np.float64)
    boot_dds = np.empty(n_bootstrap, dtype=np.float64)
    offsets = np.arange(eff_block)
    for b in range(n_bootstrap):
        starts = rng.integers(0, n, size=num_blocks)
        idx = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
        sample = finite[idx]
        s_std = float(np.std(sample, ddof=1))
        boot_srs[b] = (sqrt_ann * float(np.mean(sample)) / s_std) if s_std > 1e-12 else 0.0
        eq = np.cumprod(1.0 + sample)
        boot_dds[b] = float(-np.min(_compute_drawdown_series_pct(eq)))

    alpha = 0.5 * (1.0 - confidence_level)
    sr_lo, sr_hi = np.quantile(boot_srs, [alpha, 1.0 - alpha])
    dd_lo, dd_hi = np.quantile(boot_dds, [alpha, 1.0 - alpha])
    return [
        BootstrapCiBand(
            metric="sharpe_ratio",
            point_estimate=obs_sr,
            ci_lower=float(sr_lo),
            ci_upper=float(sr_hi),
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            block_length=eff_block,
            source="computed_daily_block_bootstrap",
            histogram_bins=_build_dist_bins(boot_srs, 20),
        ),
        BootstrapCiBand(
            metric="max_drawdown_pct",
            point_estimate=obs_dd,
            ci_lower=float(dd_lo),
            ci_upper=float(dd_hi),
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            block_length=eff_block,
            source="computed_daily_block_bootstrap",
            histogram_bins=_build_dist_bins(boot_dds, 20),
        ),
    ]


def _compute_dsr_table(
    daily_returns: np.ndarray[Any, np.dtype[np.float64]],
    observed_sharpe: float | None,
    grid_sharpes: list[float],
) -> list[DsrAssumptionRow]:
    finite = daily_returns[np.isfinite(daily_returns)]
    n = int(finite.size)
    if observed_sharpe is None or n < 5:
        return []
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1))
    if std <= 1e-12:
        return []
    centered = (finite - mean) / std
    skew = float(np.mean(centered**3))
    kurt_raw = float(np.mean(centered**4))

    sr_daily = observed_sharpe / math.sqrt(_TRADING_DAYS_PER_YEAR)
    var_term = 1.0 - skew * sr_daily + 0.25 * (kurt_raw - 1.0) * sr_daily * sr_daily
    sr_se = math.sqrt(max(var_term, 1e-9) / float(n - 1)) * math.sqrt(_TRADING_DAYS_PER_YEAR)

    assumptions: list[tuple[str, float]] = []
    if len(grid_sharpes) >= 2:
        emp_std = float(np.std(np.asarray(grid_sharpes, dtype=np.float64), ddof=1))
        if emp_std > 1e-6:
            assumptions.append(("emp_corr_grid", emp_std))
    assumptions.extend([("moderate_indep", 0.5), ("high_disp", 1.0)])

    trial_counts = sorted({max(2, len(grid_sharpes)) if grid_sharpes else 48, 91})
    out: list[DsrAssumptionRow] = []
    for n_trials in trial_counts:
        p1 = 1.0 - 1.0 / float(n_trials)
        p2 = 1.0 - 1.0 / (float(n_trials) * math.e)
        e_max_z = (1.0 - _EULER_GAMMA) * _norm_ppf_approx(p1) + _EULER_GAMMA * _norm_ppf_approx(p2)
        for label, trial_std in assumptions:
            bench = trial_std * e_max_z
            z = (observed_sharpe - bench) / sr_se if sr_se > 1e-12 else 0.0
            dsr = _norm_cdf(z)
            out.append(
                DsrAssumptionRow(
                    trials=n_trials,
                    trial_sr_std_label=label,
                    trial_sr_std=trial_std,
                    observed_sharpe=observed_sharpe,
                    benchmark_sharpe=bench,
                    dsr=dsr,
                    z_score=z,
                )
            )
    return out


def _validate_date_range(from_date: date | None, to_date: date | None) -> None:
    if from_date is not None and to_date is not None and from_date > to_date:
        raise InvalidQueryParameterError(
            f"Invalid date range: from={from_date.isoformat()} > to={to_date.isoformat()}."
        )


def _date_clause(
    col: str,
    from_date: date | None,
    to_date: date | None,
    params: list[Any],
) -> str:
    clauses: list[str] = []
    if from_date is not None:
        clauses.append(f'CAST("{col}" AS DATE) >= ?')
        params.append(from_date)
    if to_date is not None:
        clauses.append(f'CAST("{col}" AS DATE) <= ?')
        params.append(to_date)
    return f" WHERE {' AND '.join(clauses)}" if clauses else ""


class DashboardDataService:
    """Thread-safe, strictly read-only DuckDB query facade over configured run artifacts."""

    def __init__(
        self,
        config: DashboardRunsConfig,
        runs: dict[str, ResolvedRunPaths],
    ) -> None:
        self._config = config
        self._runs = runs
        self._cache = QueryCache(max_entries=config.cache_max_entries)

    @property
    def cache(self) -> QueryCache:
        """Expose LRU cache instance for observability and tests."""
        return self._cache

    def _get_run(self, run_id: str) -> ResolvedRunPaths:
        rp = self._runs.get(run_id)
        if rp is None:
            raise RunNotFoundError(
                f"Unknown run id {run_id!r}. Available runs: {sorted(self._runs)}"
            )
        return rp

    def _run_flags(self, rp: ResolvedRunPaths) -> tuple[bool, bool, list[str], dict[str, Any]]:
        meta = read_run_metadata_json(rp.metadata_json)
        if "is_synthetic" in meta and isinstance(meta["is_synthetic"], bool):
            is_synthetic = meta["is_synthetic"]
        elif rp.entry.is_synthetic is not None:
            is_synthetic = rp.entry.is_synthetic
        else:
            is_synthetic = False

        yaml_placeholder, yaml_versions = inspect_costs_yaml_placeholders(rp.costs_yaml)
        cb_placeholder = False
        if rp.cost_breakdown.exists():
            try:
                cols = inspect_parquet_columns(rp.cost_breakdown)
                if "is_placeholder_schedule" in cols:
                    rows = query_parquet_dicts(
                        "SELECT BOOL_OR(is_placeholder_schedule) AS any_ph FROM read_parquet(?)",
                        [str(rp.cost_breakdown)],
                    )
                    cb_placeholder = bool(rows and rows[0].get("any_ph"))
            except Exception:
                cb_placeholder = False

        meta_placeholder = bool(meta.get("is_placeholder_costs", False))
        is_placeholder_costs = yaml_placeholder or cb_placeholder or meta_placeholder
        return is_synthetic, is_placeholder_costs, yaml_versions, meta

    def _build_banners(
        self,
        *,
        is_synthetic: bool,
        is_placeholder_costs: bool,
        kind: Literal["backtest", "paper"],
    ) -> list[BannerMessage]:
        banners: list[BannerMessage] = []
        if is_synthetic:
            banners.append(
                BannerMessage(severity="warning", code="SYNTHETIC_DATA", message=SYNTHETIC_BANNER)
            )
        if is_placeholder_costs:
            banners.append(
                BannerMessage(
                    severity="caution",
                    code="PLACEHOLDER_COSTS",
                    message=PLACEHOLDER_COST_BANNER,
                )
            )
        if kind == "paper":
            banners.append(
                BannerMessage(
                    severity="info",
                    code="PAPER_RUN",
                    message="PAPER TRADING RUN - Simulated fills only; no real capital at risk.",
                )
            )
        return banners

    def _period_tag(
        self,
        date_iso: str,
        rp: ResolvedRunPaths,
        meta: dict[str, Any],
    ) -> Literal["in_sample", "holdout", "paper"]:
        if rp.entry.kind == "paper":
            return "paper"
        hs = meta.get("holdout_start") or rp.entry.holdout_start
        he = meta.get("holdout_end") or rp.entry.holdout_end
        if isinstance(hs, str) and isinstance(he, str) and hs <= date_iso <= he:
            return "holdout"
        return "in_sample"

    def _available_sources_map(self, rp: ResolvedRunPaths) -> dict[str, bool]:
        return {
            "equity_curve": rp.equity_curve.exists(),
            "trade_log": rp.trade_log.exists(),
            "cost_breakdown": rp.cost_breakdown.exists(),
            "metrics": rp.metrics.exists(),
            "rejected_orders": rp.rejected_orders.exists(),
            "stress_scenarios": rp.stress_scenarios.exists(),
            "cost_sensitivity": rp.cost_sensitivity.exists(),
            "parameter_grid": rp.parameter_grid.exists(),
            "paper_trades": rp.paper_trades.exists(),
            "forecasts": rp.forecasts is not None and rp.forecasts.exists(),
            "raw_predictions": rp.raw_predictions is not None and rp.raw_predictions.exists(),
            "walk_forward_metrics": (
                rp.walk_forward_metrics is not None and rp.walk_forward_metrics.exists()
            ),
            "features": rp.features is not None and resolve_parquet_target(rp.features) is not None,
            "quality": rp.quality is not None and rp.quality.exists(),
        }

    def list_runs(self) -> RunListResponse:
        """List every configured run with flags, period coverage, and source availability."""
        items: list[RunListItem] = []
        for rp in self._runs.values():
            is_syn, is_ph, _vers, meta = self._run_flags(rp)
            sources = self._available_sources_map(rp)
            available = any(
                sources[k]
                for k in ("equity_curve", "trade_log", "metrics", "paper_trades")
            )
            period_start: str | None = None
            period_end: str | None = None
            num_days: int | None = None
            num_trades: int | None = None

            if sources["equity_curve"]:
                try:
                    validate_parquet_schema(rp.equity_curve, EQUITY_CURVE_SCHEMA)
                    agg = query_parquet_dicts(
                        "SELECT MIN(trade_date) AS s, MAX(trade_date) AS e, COUNT(*) AS n "
                        "FROM read_parquet(?)",
                        [str(rp.equity_curve)],
                    )
                    if agg:
                        period_start = agg[0]["s"]
                        period_end = agg[0]["e"]
                        num_days = _safe_int(agg[0]["n"])
                except Exception:
                    pass

            if sources["trade_log"]:
                try:
                    validate_parquet_schema(rp.trade_log, TRADE_LOG_SCHEMA)
                    agg_t = query_parquet_dicts(
                        "SELECT COUNT(*) AS n FROM read_parquet(?)",
                        [str(rp.trade_log)],
                    )
                    if agg_t:
                        num_trades = _safe_int(agg_t[0]["n"])
                except Exception:
                    pass
            elif rp.entry.kind == "paper" and sources["paper_trades"]:
                try:
                    validate_parquet_schema(rp.paper_trades, PAPER_TRADES_SCHEMA)
                    agg_p = query_parquet_dicts(
                        "SELECT COUNT(*) AS n FROM read_parquet(?)",
                        [str(rp.paper_trades)],
                    )
                    if agg_p:
                        num_trades = _safe_int(agg_p[0]["n"])
                except Exception:
                    pass

            empty_msg: str | None = None
            if not available:
                empty_msg = rp.entry.empty_state_hint or (
                    f"No artifact files found in {rp.folder}."
                )
            elif rp.entry.kind == "paper" and not sources["equity_curve"]:
                empty_msg = rp.entry.empty_state_hint or (
                    "Paper folder has fills/state only (no equity_curve.parquet yet)."
                )

            items.append(
                RunListItem(
                    id=rp.entry.id,
                    name=rp.entry.name,
                    description=rp.entry.description,
                    kind=rp.entry.kind,
                    available=available,
                    is_synthetic=is_syn,
                    is_placeholder_costs=is_ph,
                    sample_status=str(meta.get("sample_status") or rp.entry.sample_status),
                    period_start=period_start,
                    period_end=period_end,
                    holdout_start=meta.get("holdout_start") or rp.entry.holdout_start,
                    holdout_end=meta.get("holdout_end") or rp.entry.holdout_end,
                    num_trading_days=num_days,
                    num_trades=num_trades,
                    banners=self._build_banners(
                        is_synthetic=is_syn,
                        is_placeholder_costs=is_ph,
                        kind=rp.entry.kind,
                    ),
                    available_sources=sources,
                    empty_state_message=empty_msg,
                    equity_curve_matches_trade_log=rp.entry.equity_curve_matches_trade_log,
                )
            )
        return RunListResponse(runs=items)

    def _list_reports_for_run(self, rp: ResolvedRunPaths) -> list[str]:
        if not rp.folder.exists():
            return []
        return sorted(p.name for p in rp.folder.glob("*.md") if p.is_file())

    def get_summary(self, run_id: str) -> RunSummaryResponse:
        """Return headline metrics, sample sizes, bootstrap CIs, DSR table, and banners."""
        rp = self._get_run(run_id)
        fp = compute_file_fingerprint(
            [
                rp.metrics,
                rp.equity_curve,
                rp.trade_log,
                rp.cost_breakdown,
                rp.parameter_grid,
                rp.metadata_json,
                rp.costs_yaml,
            ]
        )
        cache_key = ("summary", run_id, fp)
        hit, cached = self._cache.get(cache_key)
        if hit:
            return cached  # type: ignore[no-any-return]

        is_syn, is_ph, ph_versions, meta = self._run_flags(rp)
        sources = self._available_sources_map(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        missing_opt: dict[str, list[str]] = {}
        gross_rec: MetricScopeRecord | None = None
        net_rec: MetricScopeRecord | None = None

        if sources["metrics"]:
            _cols, m_miss = validate_parquet_schema(rp.metrics, METRICS_SCHEMA)
            if m_miss:
                missing_opt["metrics"] = m_miss
            m_rows = query_parquet_dicts(
                "SELECT * FROM read_parquet(?)",
                [str(rp.metrics)],
            )
            for row in m_rows:
                rec = MetricScopeRecord.model_validate(row)
                if rec.scope.upper() == "GROSS":
                    gross_rec = rec
                elif rec.scope.upper() == "NET":
                    net_rec = rec

        period_start: str | None = None
        period_end: str | None = None
        daily_returns = np.empty(0, dtype=np.float64)
        if sources["equity_curve"]:
            _e_cols, e_miss = validate_parquet_schema(rp.equity_curve, EQUITY_CURVE_SCHEMA)
            if e_miss:
                missing_opt["equity_curve"] = e_miss
            eq_rows = query_parquet_dicts(
                "SELECT trade_date, equity_net_inr, daily_net_pnl_inr "
                "FROM read_parquet(?) ORDER BY trade_date ASC",
                [str(rp.equity_curve)],
            )
            if eq_rows:
                period_start = eq_rows[0]["trade_date"]
                period_end = eq_rows[-1]["trade_date"]
                eq_vals = np.array(
                    [
                        r["equity_net_inr"] if r["equity_net_inr"] is not None else np.nan
                        for r in eq_rows
                    ],
                    dtype=np.float64,
                )
                pnl_vals = np.array(
                    [
                        r["daily_net_pnl_inr"] if r["daily_net_pnl_inr"] is not None else 0.0
                        for r in eq_rows
                    ],
                    dtype=np.float64,
                )
                if eq_vals.size > 1:
                    prev_eq = np.roll(eq_vals, 1)
                    prev_eq[0] = eq_vals[0] - pnl_vals[0]
                    valid = np.isfinite(prev_eq) & (prev_eq > 0.0)
                    daily_returns = np.zeros_like(pnl_vals)
                    daily_returns[valid] = pnl_vals[valid] / prev_eq[valid]

        grid_sharpes: list[float] = []
        if sources["parameter_grid"]:
            try:
                validate_parquet_schema(rp.parameter_grid, PARAMETER_GRID_SCHEMA)
                g_rows = query_parquet_dicts(
                    "SELECT net_sharpe FROM read_parquet(?)",
                    [str(rp.parameter_grid)],
                )
                grid_sharpes = [
                    float(r["net_sharpe"])
                    for r in g_rows
                    if _safe_float(r.get("net_sharpe")) is not None
                ]
            except Exception:
                grid_sharpes = []

        sample_size: SampleSizeMeta | None = None
        if net_rec is not None:
            sample_size = SampleSizeMeta(
                num_trades=net_rec.num_trades,
                num_trading_days=net_rec.num_trading_days,
                low_sample_warning=net_rec.num_trades < LOW_SAMPLE_TRADE_THRESHOLD,
            )
        elif sources["trade_log"]:
            validate_parquet_schema(rp.trade_log, TRADE_LOG_SCHEMA)
            t_cnt = query_parquet_dicts(
                "SELECT COUNT(*) AS n FROM read_parquet(?)",
                [str(rp.trade_log)],
            )
            n_tr = _safe_int(t_cnt[0]["n"]) or 0
            sample_size = SampleSizeMeta(
                num_trades=n_tr,
                num_trading_days=int(daily_returns.size),
                low_sample_warning=n_tr < LOW_SAMPLE_TRADE_THRESHOLD,
            )

        meta_cis = meta.get("bootstrap_cis")
        if isinstance(meta_cis, list) and meta_cis:
            bootstrap_cis = [BootstrapCiBand.model_validate(x) for x in meta_cis]
        else:
            bootstrap_cis = _compute_block_bootstrap_cis(daily_returns)

        obs_sr = net_rec.sharpe_ratio if net_rec is not None else None
        meta_dsr = meta.get("dsr_table")
        if isinstance(meta_dsr, list) and meta_dsr:
            dsr_table = [DsrAssumptionRow.model_validate(x) for x in meta_dsr]
        else:
            dsr_table = _compute_dsr_table(daily_returns, obs_sr, grid_sharpes)

        empty_msg: str | None = None
        if net_rec is None and not sources["equity_curve"]:
            empty_msg = rp.entry.empty_state_hint or (
                f"Run folder {rp.folder} lacks metrics.parquet and equity_curve.parquet."
            )

        resp = RunSummaryResponse(
            run_id=rp.entry.id,
            name=rp.entry.name,
            description=rp.entry.description,
            kind=rp.entry.kind,
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            placeholder_cost_versions=ph_versions,
            sample_status=str(meta.get("sample_status") or rp.entry.sample_status),
            in_sample_note=meta.get("in_sample_note") or rp.entry.in_sample_note,
            period_start=period_start,
            period_end=period_end,
            holdout_start=meta.get("holdout_start") or rp.entry.holdout_start,
            holdout_end=meta.get("holdout_end") or rp.entry.holdout_end,
            banners=banners,
            sample_size=sample_size,
            metrics_gross=gross_rec,
            metrics_net=net_rec,
            bootstrap_cis=bootstrap_cis,
            dsr_table=dsr_table,
            missing_optional_columns=missing_opt,
            available_sources=sources,
            available_reports=self._list_reports_for_run(rp),
            empty_state_message=empty_msg,
            equity_curve_matches_trade_log=rp.entry.equity_curve_matches_trade_log,
        )
        self._cache.set(cache_key, resp)
        return resp

    def get_equity(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        max_points: int = 2000,
    ) -> EquityResponse:
        """Return equity curve, drawdown, rolling Sharpe, margin series, and shortfall events."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        fp = compute_file_fingerprint([rp.equity_curve, rp.metadata_json, rp.costs_yaml])
        cache_key = (
            "equity",
            run_id,
            from_date.isoformat() if from_date else None,
            to_date.isoformat() if to_date else None,
            max_points,
            fp,
        )
        hit, cached = self._cache.get(cache_key)
        if hit:
            return cached  # type: ignore[no-any-return]

        if not rp.equity_curve.exists():
            return EquityResponse(
                run_id=run_id,
                available=False,
                total_points=0,
                filtered_points=0,
                returned_points=0,
                downsampled=False,
                points=[],
                banners=banners,
            )

        _actual, missing_opt = validate_parquet_schema(rp.equity_curve, EQUITY_CURVE_SCHEMA)
        all_rows = query_parquet_dicts(
            "SELECT * FROM read_parquet(?) ORDER BY trade_date ASC",
            [str(rp.equity_curve)],
        )
        total_points = len(all_rows)
        if not all_rows:
            return EquityResponse(
                run_id=run_id,
                available=True,
                total_points=0,
                filtered_points=0,
                returned_points=0,
                downsampled=False,
                missing_optional_columns=missing_opt,
                points=[],
                banners=banners,
            )

        eq_net = np.array(
            [r["equity_net_inr"] if r["equity_net_inr"] is not None else np.nan for r in all_rows],
            dtype=np.float64,
        )
        eq_gross = np.array(
            [
                r["equity_gross_inr"] if r["equity_gross_inr"] is not None else np.nan
                for r in all_rows
            ],
            dtype=np.float64,
        )
        pnl_net = np.array(
            [
                r["daily_net_pnl_inr"] if r["daily_net_pnl_inr"] is not None else 0.0
                for r in all_rows
            ],
            dtype=np.float64,
        )
        dd_net = _compute_drawdown_series_pct(eq_net)
        dd_gross = _compute_drawdown_series_pct(eq_gross)

        prev_eq = np.roll(eq_net, 1)
        prev_eq[0] = eq_net[0] - pnl_net[0]
        rets = np.zeros_like(pnl_net)
        valid_prev = np.isfinite(prev_eq) & (prev_eq > 0.0)
        rets[valid_prev] = pnl_net[valid_prev] / prev_eq[valid_prev]
        rs63 = _compute_rolling_sharpe(rets, 63)
        rs252 = _compute_rolling_sharpe(rets, 252)

        from_iso = from_date.isoformat() if from_date else None
        to_iso = to_date.isoformat() if to_date else None

        enriched: list[dict[str, Any]] = []
        shortfalls: list[MarginShortfallEvent] = []
        filtered_pnl_vals: list[float] = []

        for idx, row in enumerate(all_rows):
            d_iso = str(row["trade_date"])
            if from_iso is not None and d_iso < from_iso:
                continue
            if to_iso is not None and d_iso > to_iso:
                continue
            merged = dict(row)
            merged["trade_date"] = d_iso
            merged["drawdown_net_pct"] = _safe_float(dd_net[idx])
            merged["drawdown_gross_pct"] = _safe_float(dd_gross[idx])
            merged["rolling_sharpe_63d"] = _safe_float(rs63[idx])
            merged["rolling_sharpe_252d"] = _safe_float(rs252[idx])
            merged["period_tag"] = self._period_tag(d_iso, rp, meta)
            enriched.append(merged)

            pnl_v = _safe_float(row.get("daily_net_pnl_inr"))
            if pnl_v is not None:
                filtered_pnl_vals.append(pnl_v)

            exit_rsn = str(row.get("exit_reason") or "")
            margin_ok = row.get("margin_approved")
            if margin_ok is False or "SHORTFALL" in exit_rsn.upper():
                shortfalls.append(
                    MarginShortfallEvent(
                        trade_date=d_iso,
                        open_position_id=row.get("open_position_id"),
                        total_required_margin_inr=_safe_float(row.get("total_required_margin_inr")),
                        margin_utilization_pct=_safe_float(row.get("margin_utilization_pct")),
                        exit_reason=row.get("exit_reason"),
                    )
                )

        filtered_points = len(enriched)
        pnl_stats = _compute_daily_pnl_stats(np.asarray(filtered_pnl_vals, dtype=np.float64))
        sampled, downsampled = downsample_rows_minmax(
            enriched,
            y_keys=("equity_net_inr", "drawdown_net_pct", "margin_utilization_pct"),
            max_points=max_points,
        )
        points = [
            EquityPoint(
                trade_date=r["trade_date"],
                underlying_spot=_safe_float(r.get("underlying_spot")),
                cash_inr=_safe_float(r.get("cash_inr")),
                option_mtm_inr=_safe_float(r.get("option_mtm_inr")),
                equity_net_inr=_safe_float(r.get("equity_net_inr")),
                equity_gross_inr=_safe_float(r.get("equity_gross_inr")),
                drawdown_net_pct=_safe_float(r.get("drawdown_net_pct")),
                drawdown_gross_pct=_safe_float(r.get("drawdown_gross_pct")),
                daily_gross_pnl_inr=_safe_float(r.get("daily_gross_pnl_inr")),
                daily_net_pnl_inr=_safe_float(r.get("daily_net_pnl_inr")),
                daily_option_gross_pnl_inr=_safe_float(r.get("daily_option_gross_pnl_inr")),
                daily_hedge_gross_pnl_inr=_safe_float(r.get("daily_hedge_gross_pnl_inr")),
                daily_explicit_charges_inr=_safe_float(r.get("daily_explicit_charges_inr")),
                daily_slippage_inr=_safe_float(r.get("daily_slippage_inr")),
                daily_total_costs_inr=_safe_float(r.get("daily_total_costs_inr")),
                theta_pnl_inr=_safe_float(r.get("theta_pnl_inr")),
                vega_pnl_inr=_safe_float(r.get("vega_pnl_inr")),
                option_delta_pnl_inr=_safe_float(r.get("option_delta_pnl_inr")),
                option_gamma_pnl_inr=_safe_float(r.get("option_gamma_pnl_inr")),
                hedged_delta_gamma_pnl_inr=_safe_float(r.get("hedged_delta_gamma_pnl_inr")),
                residual_higher_order_pnl_inr=_safe_float(r.get("residual_higher_order_pnl_inr")),
                rolling_sharpe_63d=_safe_float(r.get("rolling_sharpe_63d")),
                rolling_sharpe_252d=_safe_float(r.get("rolling_sharpe_252d")),
                has_open_position=bool(r.get("has_open_position", False)),
                open_position_id=r.get("open_position_id"),
                hedge_signed_lots=_safe_int(r.get("hedge_signed_lots")),
                net_delta_lots=_safe_float(r.get("net_delta_lots")),
                portfolio_gamma_units=_safe_float(r.get("portfolio_gamma_units")),
                portfolio_theta_per_day_inr=_safe_float(r.get("portfolio_theta_per_day_inr")),
                portfolio_vega_inr=_safe_float(r.get("portfolio_vega_inr")),
                required_span_inr=_safe_float(r.get("required_span_inr")),
                required_exposure_inr=_safe_float(r.get("required_exposure_inr")),
                total_required_margin_inr=_safe_float(r.get("total_required_margin_inr")),
                margin_utilization_pct=_safe_float(r.get("margin_utilization_pct")),
                margin_approved=(
                    bool(r["margin_approved"]) if r.get("margin_approved") is not None else None
                ),
                signal_action=r.get("signal_action"),
                entry_skip_reason=r.get("entry_skip_reason"),
                exit_reason=r.get("exit_reason"),
                period_tag=r["period_tag"],
            )
            for r in sampled
        ]
        resp = EquityResponse(
            run_id=run_id,
            available=True,
            total_points=total_points,
            filtered_points=filtered_points,
            returned_points=len(points),
            downsampled=downsampled,
            missing_optional_columns=missing_opt,
            points=points,
            margin_shortfall_events=shortfalls,
            daily_pnl_stats=pnl_stats,
            banners=banners,
        )
        self._cache.set(cache_key, resp)
        return resp

    def get_trades(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        exit_reason: str | None = None,
        structure_type: str | None = None,
        offset: int = 0,
        limit: int = 200,
    ) -> TradesResponse:
        """Return paginated trades with explicit signal vs actual t+1 fill dates."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        fp = compute_file_fingerprint(
            [rp.trade_log, rp.paper_trades, rp.metadata_json, rp.costs_yaml]
        )
        cache_key = (
            "trades",
            run_id,
            from_date.isoformat() if from_date else None,
            to_date.isoformat() if to_date else None,
            exit_reason,
            structure_type,
            offset,
            limit,
            fp,
        )
        hit, cached = self._cache.get(cache_key)
        if hit:
            return cached  # type: ignore[no-any-return]

        if rp.trade_log.exists():
            _cols, missing_opt = validate_parquet_schema(rp.trade_log, TRADE_LOG_SCHEMA)
            params: list[Any] = [str(rp.trade_log)]
            clauses: list[str] = []
            if from_date is not None:
                clauses.append("CAST(entry_date AS DATE) >= ?")
                params.append(from_date)
            if to_date is not None:
                clauses.append("CAST(entry_date AS DATE) <= ?")
                params.append(to_date)
            if exit_reason:
                clauses.append("exit_reason = ?")
                params.append(exit_reason)
            if structure_type:
                clauses.append("structure_type = ?")
                params.append(structure_type)
            where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            cnt_rows = query_parquet_dicts(
                f"SELECT COUNT(*) AS n FROM read_parquet(?){where_sql}",
                params,
            )
            total_trades = _safe_int(cnt_rows[0]["n"]) or 0
            page_params = [*params, limit, offset]
            rows = query_parquet_dicts(
                f"SELECT * FROM read_parquet(?){where_sql} "
                "ORDER BY entry_date ASC, position_id ASC LIMIT ? OFFSET ?",
                page_params,
            )
            trades = [
                TradeSummaryRow(
                    position_id=str(r["position_id"]),
                    structure_type=str(r["structure_type"]),
                    entry_signal_date=str(r["entry_signal_date"]),
                    entry_date=str(r["entry_date"]),
                    exit_date=r.get("exit_date"),
                    exit_reason=r.get("exit_reason"),
                    target_expiry=r.get("target_expiry"),
                    atm_strike=_safe_float(r.get("atm_strike")),
                    lots=_safe_int(r.get("lots")),
                    lot_size=_safe_int(r.get("lot_size")),
                    initial_credit_ref_inr=_safe_float(r.get("initial_credit_ref_inr")),
                    initial_credit_exec_inr=_safe_float(r.get("initial_credit_exec_inr")),
                    gross_option_pnl_inr=_safe_float(r.get("gross_option_pnl_inr")),
                    gross_hedge_pnl_inr=_safe_float(r.get("gross_hedge_pnl_inr")),
                    explicit_charges_inr=_safe_float(r.get("explicit_charges_inr")),
                    slippage_inr=_safe_float(r.get("slippage_inr")),
                    total_costs_inr=_safe_float(r.get("total_costs_inr")),
                    net_pnl_inr=_safe_float(r.get("net_pnl_inr")),
                    holding_trading_days=_safe_int(r.get("holding_trading_days")),
                    hedge_rebalance_count=_safe_int(r.get("hedge_rebalance_count")),
                    is_closed=bool(r.get("is_closed", False)),
                    period_tag=self._period_tag(str(r["entry_date"]), rp, meta),
                )
                for r in rows
            ]
            resp = TradesResponse(
                run_id=run_id,
                available=True,
                is_paper=(rp.entry.kind == "paper"),
                total_trades=total_trades,
                offset=offset,
                limit=limit,
                trades=trades,
                missing_optional_columns=missing_opt,
                banners=banners,
            )
            self._cache.set(cache_key, resp)
            return resp

        if rp.entry.kind == "paper" and rp.paper_trades.exists():
            _p_cols, p_miss = validate_parquet_schema(rp.paper_trades, PAPER_TRADES_SCHEMA)
            p_params: list[Any] = [str(rp.paper_trades)]
            p_where = _date_clause("trade_date", from_date, to_date, p_params)
            cnt_p = query_parquet_dicts(
                f"SELECT COUNT(*) AS n FROM read_parquet(?){p_where}",
                p_params,
            )
            total_p = _safe_int(cnt_p[0]["n"]) or 0
            p_rows = query_parquet_dicts(
                f"SELECT * FROM read_parquet(?){p_where} "
                "ORDER BY trade_date ASC, fill_id ASC LIMIT ? OFFSET ?",
                [*p_params, limit, offset],
            )
            empty_msg = (
                rp.entry.empty_state_hint
                if total_p == 0
                else "Showing raw paper fills (no closed straddle trade_log.parquet yet)."
            )
            resp = TradesResponse(
                run_id=run_id,
                available=True,
                is_paper=True,
                total_trades=total_p,
                offset=offset,
                limit=limit,
                trades=[],
                paper_fills=p_rows,
                missing_optional_columns=p_miss,
                empty_state_message=empty_msg,
                banners=banners,
            )
            self._cache.set(cache_key, resp)
            return resp

        return TradesResponse(
            run_id=run_id,
            available=False,
            is_paper=(rp.entry.kind == "paper"),
            total_trades=0,
            offset=offset,
            limit=limit,
            trades=[],
            empty_state_message=rp.entry.empty_state_hint
            or f"No trade log found in {rp.folder}.",
            banners=banners,
        )

    def get_trade_detail(self, run_id: str, trade_id: str) -> TradeDetailResponse:
        """Return full trade inspector data: timeline, legs/hedges, itemized costs, attribution."""
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.trade_log.exists():
            raise TradeNotFoundError(f"Run {run_id!r} has no trade_log.parquet.")
        validate_parquet_schema(rp.trade_log, TRADE_LOG_SCHEMA)

        t_rows = query_parquet_dicts(
            "SELECT * FROM read_parquet(?) WHERE position_id = ?",
            [str(rp.trade_log), trade_id],
        )
        if not t_rows:
            raise TradeNotFoundError(f"Trade {trade_id!r} not found in run {run_id!r}.")
        tr = t_rows[0]
        trade_summary = TradeSummaryRow(
            position_id=str(tr["position_id"]),
            structure_type=str(tr["structure_type"]),
            entry_signal_date=str(tr["entry_signal_date"]),
            entry_date=str(tr["entry_date"]),
            exit_date=tr.get("exit_date"),
            exit_reason=tr.get("exit_reason"),
            target_expiry=tr.get("target_expiry"),
            atm_strike=_safe_float(tr.get("atm_strike")),
            lots=_safe_int(tr.get("lots")),
            lot_size=_safe_int(tr.get("lot_size")),
            initial_credit_ref_inr=_safe_float(tr.get("initial_credit_ref_inr")),
            initial_credit_exec_inr=_safe_float(tr.get("initial_credit_exec_inr")),
            gross_option_pnl_inr=_safe_float(tr.get("gross_option_pnl_inr")),
            gross_hedge_pnl_inr=_safe_float(tr.get("gross_hedge_pnl_inr")),
            explicit_charges_inr=_safe_float(tr.get("explicit_charges_inr")),
            slippage_inr=_safe_float(tr.get("slippage_inr")),
            total_costs_inr=_safe_float(tr.get("total_costs_inr")),
            net_pnl_inr=_safe_float(tr.get("net_pnl_inr")),
            holding_trading_days=_safe_int(tr.get("holding_trading_days")),
            hedge_rebalance_count=_safe_int(tr.get("hedge_rebalance_count")),
            is_closed=bool(tr.get("is_closed", False)),
            period_tag=self._period_tag(str(tr["entry_date"]), rp, meta),
        )

        # Daily timeline from equity_curve.parquet
        timeline_source: Literal["open_position_id", "date_range_fallback", "unavailable"] = (
            "unavailable"
        )
        timeline: list[TradeTimelinePoint] = []
        theta_sum = 0.0
        vega_sum = 0.0
        delta_gamma_sum = 0.0
        hedge_sum = 0.0
        residual_sum = 0.0

        if rp.equity_curve.exists():
            e_cols, _ = validate_parquet_schema(rp.equity_curve, EQUITY_CURVE_SCHEMA)
            tl_rows: list[dict[str, Any]] = []
            if "open_position_id" in e_cols:
                tl_rows = query_parquet_dicts(
                    "SELECT * FROM read_parquet(?) WHERE open_position_id = ? "
                    "ORDER BY trade_date ASC",
                    [str(rp.equity_curve), trade_id],
                )
                if tl_rows:
                    timeline_source = "open_position_id"
            if not tl_rows and trade_summary.exit_date is not None:
                tl_rows = query_parquet_dicts(
                    "SELECT * FROM read_parquet(?) "
                    "WHERE CAST(trade_date AS DATE) >= CAST(? AS DATE) "
                    "AND CAST(trade_date AS DATE) <= CAST(? AS DATE) "
                    "ORDER BY trade_date ASC",
                    [str(rp.equity_curve), trade_summary.entry_date, trade_summary.exit_date],
                )
                if tl_rows:
                    timeline_source = "date_range_fallback"

            cum_net = 0.0
            for r in tl_rows:
                d_net = _safe_float(r.get("daily_net_pnl_inr")) or 0.0
                cum_net += d_net
                th = _safe_float(r.get("theta_pnl_inr")) or 0.0
                vg = _safe_float(r.get("vega_pnl_inr")) or 0.0
                opt_dg = (_safe_float(r.get("option_delta_pnl_inr")) or 0.0) + (
                    _safe_float(r.get("option_gamma_pnl_inr")) or 0.0
                )
                hg = _safe_float(r.get("daily_hedge_gross_pnl_inr")) or 0.0
                rs = _safe_float(r.get("residual_higher_order_pnl_inr")) or 0.0
                theta_sum += th
                vega_sum += vg
                delta_gamma_sum += opt_dg
                hedge_sum += hg
                residual_sum += rs

                timeline.append(
                    TradeTimelinePoint(
                        trade_date=str(r["trade_date"]),
                        underlying_spot=_safe_float(r.get("underlying_spot")),
                        daily_gross_pnl_inr=_safe_float(r.get("daily_gross_pnl_inr")),
                        daily_net_pnl_inr=d_net,
                        cumulative_net_pnl_inr=cum_net,
                        net_delta_lots=_safe_float(r.get("net_delta_lots")),
                        hedge_signed_lots=_safe_int(r.get("hedge_signed_lots")),
                        margin_utilization_pct=_safe_float(r.get("margin_utilization_pct")),
                        theta_pnl_inr=th,
                        vega_pnl_inr=vg,
                        hedged_delta_gamma_pnl_inr=_safe_float(r.get("hedged_delta_gamma_pnl_inr")),
                        daily_hedge_gross_pnl_inr=hg,
                        residual_higher_order_pnl_inr=rs,
                        daily_total_costs_inr=_safe_float(r.get("daily_total_costs_inr")),
                    )
                )

        # Itemized fills & costs from cost_breakdown.parquet
        legs: list[LegCostRow] = []
        sig_vs_fill: list[SignalVsFillRow] = []
        cost_totals: dict[str, float] = {
            "brokerage_inr": 0.0,
            "stt_inr": 0.0,
            "exchange_txn_inr": 0.0,
            "sebi_turnover_inr": 0.0,
            "stamp_duty_inr": 0.0,
            "gst_inr": 0.0,
            "total_charges_inr": 0.0,
            "slippage_inr": 0.0,
            "total_cost_with_slippage_inr": 0.0,
        }
        if rp.cost_breakdown.exists():
            validate_parquet_schema(rp.cost_breakdown, COST_BREAKDOWN_SCHEMA)
            cb_rows = query_parquet_dicts(
                "SELECT * FROM read_parquet(?) WHERE position_id = ? "
                "ORDER BY fill_date ASC, fill_id ASC",
                [str(rp.cost_breakdown), trade_id],
            )
            for c in cb_rows:
                ref_p = _safe_float(c.get("reference_price")) or 0.0
                eff_p = _safe_float(c.get("effective_fill_price")) or 0.0
                slip = _safe_float(c.get("slippage_inr")) or 0.0
                row = LegCostRow(
                    fill_id=str(c["fill_id"]),
                    leg_id=c.get("leg_id"),
                    trade_tag=c.get("trade_tag"),
                    signal_date=str(c["signal_date"]),
                    fill_date=str(c["fill_date"]),
                    quote_date=c.get("quote_date"),
                    contract_symbol=str(c["contract_symbol"]),
                    instrument_type=str(c["instrument_type"]),
                    side=str(c["side"]),
                    execution_channel=c.get("execution_channel"),
                    quantity_lots=int(c["quantity_lots"]),
                    lot_size=int(c["lot_size"]),
                    quantity_units=_safe_int(c.get("quantity_units")),
                    reference_price=ref_p,
                    effective_fill_price=eff_p,
                    turnover_inr=_safe_float(c.get("turnover_inr")),
                    slippage_per_unit_inr=_safe_float(c.get("slippage_per_unit_inr")),
                    slippage_inr=slip,
                    brokerage_inr=_safe_float(c.get("brokerage_inr")) or 0.0,
                    stt_inr=_safe_float(c.get("stt_inr")) or 0.0,
                    exchange_txn_inr=_safe_float(c.get("exchange_txn_inr")) or 0.0,
                    sebi_turnover_inr=_safe_float(c.get("sebi_turnover_inr")) or 0.0,
                    stamp_duty_inr=_safe_float(c.get("stamp_duty_inr")) or 0.0,
                    gst_inr=_safe_float(c.get("gst_inr")) or 0.0,
                    total_charges_inr=_safe_float(c.get("total_charges_inr")) or 0.0,
                    total_cost_with_slippage_inr=(
                        _safe_float(c.get("total_cost_with_slippage_inr")) or 0.0
                    ),
                    cost_schedule_version=c.get("cost_schedule_version"),
                    is_placeholder_schedule=c.get("is_placeholder_schedule"),
                )
                legs.append(row)
                cost_totals["brokerage_inr"] += row.brokerage_inr
                cost_totals["stt_inr"] += row.stt_inr
                cost_totals["exchange_txn_inr"] += row.exchange_txn_inr
                cost_totals["sebi_turnover_inr"] += row.sebi_turnover_inr
                cost_totals["stamp_duty_inr"] += row.stamp_duty_inr
                cost_totals["gst_inr"] += row.gst_inr
                cost_totals["total_charges_inr"] += row.total_charges_inr
                cost_totals["slippage_inr"] += row.slippage_inr
                cost_totals["total_cost_with_slippage_inr"] += row.total_cost_with_slippage_inr

                sig_vs_fill.append(
                    SignalVsFillRow(
                        fill_id=row.fill_id,
                        trade_tag=row.trade_tag,
                        contract_symbol=row.contract_symbol,
                        side=row.side,
                        signal_date=row.signal_date,
                        fill_date=row.fill_date,
                        reference_price=ref_p,
                        effective_fill_price=eff_p,
                        price_diff_inr=eff_p - ref_p,
                        slippage_inr=slip,
                    )
                )

        explicit_chg = (
            cost_totals["total_charges_inr"]
            if legs
            else (trade_summary.explicit_charges_inr or 0.0)
        )
        slip_chg = (
            cost_totals["slippage_inr"] if legs else (trade_summary.slippage_inr or 0.0)
        )
        if not timeline:
            # No matching timeline -> report exact trade-level gross split
            delta_gamma_sum = trade_summary.gross_option_pnl_inr or 0.0
            hedge_sum = trade_summary.gross_hedge_pnl_inr or 0.0

        waterfall = [
            GreekAttributionItem(component="theta", label="Theta", value_inr=theta_sum),
            GreekAttributionItem(component="vega", label="Vega", value_inr=vega_sum),
            GreekAttributionItem(
                component="option_delta_gamma",
                label="Option Delta/Gamma",
                value_inr=delta_gamma_sum,
            ),
            GreekAttributionItem(component="hedge", label="Futures Hedge", value_inr=hedge_sum),
            GreekAttributionItem(component="residual", label="Residual", value_inr=residual_sum),
            GreekAttributionItem(
                component="explicit_charges",
                label="Explicit Charges",
                value_inr=-explicit_chg,
            ),
            GreekAttributionItem(component="slippage", label="Slippage", value_inr=-slip_chg),
            GreekAttributionItem(
                component="net_pnl",
                label="Net PnL",
                value_inr=trade_summary.net_pnl_inr or 0.0,
            ),
        ]

        return TradeDetailResponse(
            run_id=run_id,
            trade=trade_summary,
            timeline_source=timeline_source,
            timeline=timeline,
            legs_and_hedges=legs,
            cost_totals=cost_totals,
            greek_attribution=waterfall,
            signal_vs_fill=sig_vs_fill,
            banners=banners,
        )

    def get_features(
        self,
        run_id: str,
        *,
        cols: list[str] | None = None,
        from_date: date | None = None,
        to_date: date | None = None,
        max_points: int = 2000,
    ) -> FeaturesResponse:
        """Query daily features Parquet directly with column validation and downsampling."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        target = resolve_parquet_target(rp.features) if rp.features is not None else None
        if target is None or rp.features is None:
            return FeaturesResponse(
                run_id=run_id,
                available=False,
                requested_columns=cols or [],
                resolved_columns={},
                available_columns=[],
                total_points=0,
                returned_points=0,
                downsampled=False,
                rows=[],
                empty_state_message=(
                    f"No daily features Parquet configured or found for run {run_id!r}."
                ),
                banners=banners,
            )

        actual_cols, missing_opt = validate_parquet_schema(rp.features, DAILY_FEATURES_SCHEMA)
        actual_set = set(actual_cols)

        resolved_map: dict[str, str] = {}
        requested = cols if cols else [c for c in actual_cols if c != "trade_date"]
        unknown_cols: list[str] = []
        for req_col in requested:
            clean = req_col.strip()
            if not clean or clean == "trade_date":
                continue
            if clean in actual_set:
                resolved_map[clean] = clean
                continue
            candidates = FEATURE_COLUMN_ALIASES.get(clean, ())
            matched = next((cand for cand in candidates if cand in actual_set), None)
            if matched is not None:
                resolved_map[clean] = matched
            else:
                unknown_cols.append(clean)
        if unknown_cols:
            raise InvalidQueryParameterError(
                f"Unknown feature column(s) {unknown_cols}. Available columns: {actual_cols}."
            )

        select_cols = ["trade_date", *dict.fromkeys(resolved_map.values())]
        quoted_select = ", ".join(f'"{c}"' for c in select_cols)
        use_hive = rp.features.is_dir()
        read_expr = "read_parquet(?, hive_partitioning=true)" if use_hive else "read_parquet(?)"
        params: list[Any] = [target]
        where_sql = _date_clause("trade_date", from_date, to_date, params)

        raw_rows = query_parquet_dicts(
            f"SELECT {quoted_select} FROM {read_expr}{where_sql} ORDER BY trade_date ASC",
            params,
        )
        total_points = len(raw_rows)
        numeric_y = [c for c in select_cols if c != "trade_date"]
        sampled, downsampled = downsample_rows_minmax(
            raw_rows,
            y_keys=numeric_y[:4],
            max_points=max_points,
        )

        # Include requested alias keys alongside canonical column names when aliased.
        final_rows: list[dict[str, Any]] = []
        for r in sampled:
            item = dict(r)
            for req_alias, canonical in resolved_map.items():
                if req_alias != canonical and canonical in item:
                    item[req_alias] = item[canonical]
            final_rows.append(item)

        return FeaturesResponse(
            run_id=run_id,
            available=True,
            requested_columns=list(requested),
            resolved_columns=resolved_map,
            available_columns=actual_cols,
            missing_optional_columns=missing_opt,
            total_points=total_points,
            returned_points=len(final_rows),
            downsampled=downsampled,
            rows=final_rows,
            banners=banners,
        )

    def get_forecasts(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        max_points: int = 2000,
    ) -> ForecastsResponse:
        """Return OOS volatility forecasts strictly anchored at the date MADE."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if rp.forecasts is None or not rp.forecasts.exists():
            return ForecastsResponse(
                run_id=run_id,
                available=False,
                total_points=0,
                returned_points=0,
                downsampled=False,
                folds=[],
                points=[],
                empty_state_message=f"No oos_rv_forecasts.parquet configured for run {run_id!r}.",
                banners=banners,
            )

        validate_parquet_schema(rp.forecasts, FORECASTS_SCHEMA)
        params: list[Any] = [str(rp.forecasts)]
        where_sql = _date_clause("date", from_date, to_date, params)
        raw_fc = query_parquet_dicts(
            f'SELECT "date", rv_forecast, fold_id FROM read_parquet(?){where_sql} '
            'ORDER BY "date" ASC',
            params,
        )

        # Optional join of y_true & forecast_error from raw_oos_predictions.parquet (HAR-RV).
        err_map: dict[tuple[str, int], tuple[float | None, float | None, float | None]] = {}
        if rp.raw_predictions is not None and rp.raw_predictions.exists():
            validate_parquet_schema(rp.raw_predictions, RAW_PREDICTIONS_SCHEMA)
            pred_rows = query_parquet_dicts(
                'SELECT "date", fold_id, model_name, y_true, y_pred FROM read_parquet(?) '
                "WHERE lower(model_name) LIKE '%har%'",
                [str(rp.raw_predictions)],
            )
            for pr in pred_rows:
                yt = _safe_float(pr.get("y_true"))
                yp = _safe_float(pr.get("y_pred"))
                err = (yt - yp) if (yt is not None and yp is not None) else None
                f_minus_r = (yp - yt) if (yt is not None and yp is not None) else None
                fid = _safe_int(pr.get("fold_id"))
                if fid is not None:
                    err_map[(str(pr["date"]), fid)] = (yt, err, f_minus_r)

        horizon = (
            _safe_int(_meta.get("label_horizon_days"))
            if _meta.get("label_horizon_days") is not None
            else rp.entry.label_horizon_days
        )
        purge_days = (
            _safe_int(_meta.get("purge_days"))
            if _meta.get("purge_days") is not None
            else rp.entry.purge_days
        )
        embargo_days = (
            _safe_int(_meta.get("embargo_days"))
            if _meta.get("embargo_days") is not None
            else rp.entry.embargo_days
        )

        # Resolve trading-day calendar for outcome_known_date = date[idx + horizon].
        trading_cal: list[str] = []
        if horizon is not None and horizon > 0:
            if rp.equity_curve.exists():
                cal_rows = query_parquet_dicts(
                    'SELECT DISTINCT CAST(trade_date AS DATE) AS d '
                    'FROM read_parquet(?) ORDER BY d ASC',
                    [str(rp.equity_curve)],
                )
                trading_cal = [str(cr["d"]) for cr in cal_rows]
            if not trading_cal:
                cal_rows = query_parquet_dicts(
                    'SELECT DISTINCT CAST("date" AS DATE) AS d '
                    'FROM read_parquet(?) ORDER BY d ASC',
                    [str(rp.forecasts)],
                )
                trading_cal = [str(cr["d"]) for cr in cal_rows]
        cal_index = {d: i for i, d in enumerate(trading_cal)}

        enriched: list[dict[str, Any]] = []
        fold_buckets: dict[int, list[str]] = {}
        for row in raw_fc:
            d_iso = str(row["date"])
            fid = int(row["fold_id"])
            yt, err, f_minus_r = err_map.get((d_iso, fid), (None, None, None))
            known_dt: str | None = None
            if horizon is not None and horizon > 0:
                idx_d = cal_index.get(d_iso)
                if idx_d is not None and idx_d + horizon < len(trading_cal):
                    known_dt = trading_cal[idx_d + horizon]
            enriched.append(
                {
                    "date": d_iso,
                    "rv_forecast": _safe_float(row.get("rv_forecast")),
                    "fold_id": fid,
                    "y_true": yt,
                    "forecast_error": err,
                    "forecast_minus_realized": f_minus_r,
                    "outcome_known_date": known_dt,
                }
            )
            fold_buckets.setdefault(fid, []).append(d_iso)

        folds = [
            FoldBoundary(
                fold_id=fid,
                start_date=dates[0],
                end_date=dates[-1],
                n_obs=len(dates),
            )
            for fid, dates in sorted(fold_buckets.items())
        ]
        total_points = len(enriched)
        sampled, downsampled = downsample_rows_minmax(
            enriched,
            y_keys=("rv_forecast", "forecast_error"),
            max_points=max_points,
        )
        points = [ForecastPoint.model_validate(r) for r in sampled]

        wf_metrics: list[WalkForwardMetricRow] = []
        if rp.walk_forward_metrics is not None and rp.walk_forward_metrics.exists():
            validate_parquet_schema(rp.walk_forward_metrics, WALK_FORWARD_METRICS_SCHEMA)
            wm_rows = query_parquet_dicts(
                "SELECT * FROM read_parquet(?) WHERE scope = 'AGGREGATE' OR fold_id <= 20 "
                "ORDER BY scope ASC, fold_id ASC, model_name ASC LIMIT 200",
                [str(rp.walk_forward_metrics)],
            )
            wf_metrics = [WalkForwardMetricRow.model_validate(r) for r in wm_rows]

        return ForecastsResponse(
            run_id=run_id,
            available=True,
            total_points=total_points,
            returned_points=len(points),
            downsampled=downsampled,
            label_horizon_days=horizon,
            purge_days=purge_days,
            embargo_days=embargo_days,
            folds=folds,
            points=points,
            walk_forward_metrics=wf_metrics,
            banners=banners,
        )

    def get_fills(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        trade_tag: str | None = None,
        offset: int = 0,
        limit: int = 2000,
    ) -> FillsResponse:
        """Return paginated per-fill rows from ``cost_breakdown.parquet``."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.cost_breakdown.exists():
            return FillsResponse(
                run_id=run_id,
                available=False,
                total_fills=0,
                offset=offset,
                limit=limit,
                fills=[],
                empty_state_message=f"No cost_breakdown.parquet found for run {run_id!r}.",
                banners=banners,
            )

        validate_parquet_schema(rp.cost_breakdown, COST_BREAKDOWN_SCHEMA)
        params: list[Any] = [str(rp.cost_breakdown)]
        clauses: list[str] = []
        if from_date is not None:
            clauses.append("CAST(fill_date AS DATE) >= ?")
            params.append(from_date)
        if to_date is not None:
            clauses.append("CAST(fill_date AS DATE) <= ?")
            params.append(to_date)
        if trade_tag:
            clauses.append("UPPER(trade_tag) = UPPER(?)")
            params.append(trade_tag)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""

        cnt_rows = query_parquet_dicts(
            f"SELECT COUNT(*) AS n FROM read_parquet(?){where_sql}",
            params,
        )
        total_fills = _safe_int(cnt_rows[0]["n"]) or 0
        rows = query_parquet_dicts(
            f"SELECT * FROM read_parquet(?){where_sql} "
            "ORDER BY fill_date ASC, fill_id ASC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
        fills = [
            LegCostRow(
                fill_id=str(c["fill_id"]),
                leg_id=c.get("leg_id"),
                trade_tag=c.get("trade_tag"),
                signal_date=str(c["signal_date"]),
                fill_date=str(c["fill_date"]),
                quote_date=c.get("quote_date"),
                contract_symbol=str(c["contract_symbol"]),
                instrument_type=str(c["instrument_type"]),
                side=str(c["side"]),
                execution_channel=c.get("execution_channel"),
                quantity_lots=int(c["quantity_lots"]),
                lot_size=int(c["lot_size"]),
                quantity_units=_safe_int(c.get("quantity_units")),
                reference_price=_safe_float(c.get("reference_price")) or 0.0,
                effective_fill_price=_safe_float(c.get("effective_fill_price")) or 0.0,
                turnover_inr=_safe_float(c.get("turnover_inr")),
                slippage_per_unit_inr=_safe_float(c.get("slippage_per_unit_inr")),
                slippage_inr=_safe_float(c.get("slippage_inr")) or 0.0,
                brokerage_inr=_safe_float(c.get("brokerage_inr")) or 0.0,
                stt_inr=_safe_float(c.get("stt_inr")) or 0.0,
                exchange_txn_inr=_safe_float(c.get("exchange_txn_inr")) or 0.0,
                sebi_turnover_inr=_safe_float(c.get("sebi_turnover_inr")) or 0.0,
                stamp_duty_inr=_safe_float(c.get("stamp_duty_inr")) or 0.0,
                gst_inr=_safe_float(c.get("gst_inr")) or 0.0,
                total_charges_inr=_safe_float(c.get("total_charges_inr")) or 0.0,
                total_cost_with_slippage_inr=(
                    _safe_float(c.get("total_cost_with_slippage_inr")) or 0.0
                ),
                cost_schedule_version=c.get("cost_schedule_version"),
                is_placeholder_schedule=c.get("is_placeholder_schedule"),
            )
            for c in rows
        ]
        return FillsResponse(
            run_id=run_id,
            available=True,
            total_fills=total_fills,
            offset=offset,
            limit=limit,
            fills=fills,
            banners=banners,
        )

    def get_quality(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        offset: int = 0,
        limit: int = 500,
    ) -> QualityResponse:
        """Return paginated daily data-quality report and aggregate failure metrics."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if rp.quality is None or not rp.quality.exists():
            return QualityResponse(
                run_id=run_id,
                available=False,
                total_days=0,
                offset=offset,
                limit=limit,
                rows=[],
                empty_state_message=(
                    f"No daily_quality_report.parquet configured for run {run_id!r}."
                ),
                banners=banners,
            )

        actual_cols, missing_opt = validate_parquet_schema(rp.quality, DAILY_QUALITY_SCHEMA)
        params: list[Any] = [str(rp.quality)]
        where_sql = _date_clause("trade_date", from_date, to_date, params)
        parity_expr = (
            "SUM(CASE WHEN parity_flagged THEN 1 ELSE 0 END)"
            if "parity_flagged" in actual_cols
            else "0"
        )
        agg = query_parquet_dicts(
            "SELECT COUNT(*) AS n, "
            "SUM(CASE WHEN quality_gate_passed THEN 1 ELSE 0 END) AS passed, "
            "SUM(CASE WHEN NOT quality_gate_passed THEN 1 ELSE 0 END) AS failed, "
            f"{parity_expr} AS pflag, "
            "AVG(iv_solver_failure_rate) AS mean_fail, "
            "MAX(iv_solver_failure_rate) AS max_fail "
            f"FROM read_parquet(?){where_sql}",
            params,
        )
        total_days = _safe_int(agg[0]["n"]) or 0
        summary = QualitySummary(
            total_days=total_days,
            passed_days=_safe_int(agg[0]["passed"]) or 0,
            failed_days=_safe_int(agg[0]["failed"]) or 0,
            parity_flagged_days=_safe_int(agg[0]["pflag"]) or 0,
            mean_iv_solver_failure_rate=_safe_float(agg[0]["mean_fail"]),
            max_iv_solver_failure_rate=_safe_float(agg[0]["max_fail"]),
        )
        rows = query_parquet_dicts(
            f"SELECT * FROM read_parquet(?){where_sql} "
            "ORDER BY trade_date ASC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
        cache_freshness: dict[str, Any] | None = None
        manifest_path = nse_fo_silver_dir() / "_cache_manifest.json"
        if manifest_path.exists():
            try:
                import json

                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                files_map = payload.get("files") if isinstance(payload, dict) else None
                cache_freshness = {
                    "manifest_present": True,
                    "manifest_path": str(manifest_path),
                    "cached_file_count": len(files_map) if isinstance(files_map, dict) else 0,
                    "reference_price_mode": payload.get("reference_price_mode"),
                    "symbols": payload.get("symbols"),
                }
            except Exception:
                cache_freshness = {"manifest_present": True, "parse_error": True}
        return QualityResponse(
            run_id=run_id,
            available=True,
            total_days=total_days,
            offset=offset,
            limit=limit,
            summary=summary,
            missing_optional_columns=missing_opt,
            rows=rows,
            cache_freshness=cache_freshness,
            banners=banners,
        )

    def get_quality_anomalies(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        check_name: str | None = None,
        offset: int = 0,
        limit: int = 200,
    ) -> QualityAnomaliesResponse:
        """Return paginated rows from sibling ``quality_anomalies.parquet`` when present."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        anomalies_path = (
            rp.quality.parent / "quality_anomalies.parquet" if rp.quality is not None else None
        )
        if anomalies_path is None or not anomalies_path.exists():
            return QualityAnomaliesResponse(
                run_id=run_id,
                available=False,
                total_anomalies=0,
                offset=offset,
                limit=limit,
                rows=[],
                empty_state_message=(
                    f"No quality_anomalies.parquet found for run {run_id!r}."
                ),
                banners=banners,
            )

        validate_parquet_schema(anomalies_path, QUALITY_ANOMALIES_SCHEMA)
        params_base: list[Any] = [str(anomalies_path)]
        clauses: list[str] = []
        if from_date is not None:
            clauses.append("CAST(trade_date AS DATE) >= ?")
            params_base.append(from_date)
        if to_date is not None:
            clauses.append("CAST(trade_date AS DATE) <= ?")
            params_base.append(to_date)
        base_where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        cnt_rows = query_parquet_dicts(
            f"SELECT check_name, COUNT(*) AS cnt FROM read_parquet(?){base_where} "
            "GROUP BY check_name",
            params_base,
        )
        check_counts = {str(r["check_name"]): int(r["cnt"]) for r in cnt_rows}

        params_page = list(params_base)
        page_clauses = list(clauses)
        if check_name:
            page_clauses.append("UPPER(check_name) = UPPER(?)")
            params_page.append(check_name)
        page_where = f" WHERE {' AND '.join(page_clauses)}" if page_clauses else ""
        total_match = sum(
            v for k, v in check_counts.items() if not check_name or k.upper() == check_name.upper()
        )
        rows = query_parquet_dicts(
            f"SELECT * FROM read_parquet(?){page_where} "
            "ORDER BY trade_date ASC, check_name ASC, contract_symbol ASC LIMIT ? OFFSET ?",
            [*params_page, limit, offset],
        )
        return QualityAnomaliesResponse(
            run_id=run_id,
            available=True,
            total_anomalies=total_match,
            offset=offset,
            limit=limit,
            check_counts=check_counts,
            rows=rows,
            banners=banners,
        )

    def get_paper_status(
        self,
        run_id: str,
        *,
        compare_run_id: str | None = None,
    ) -> PaperStatusResponse:
        """Return paper kill-switch config, realized vs placeholder spreads, and BT overlay."""
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        kill_switches: KillSwitchLimits | None = None
        prereg_path = CONFIGS_STRATEGIES_DIR / "w2_preregistered_paper.yaml"
        if prereg_path.exists():
            try:
                raw_pr = read_yaml_mapping(prereg_path)
                eval_req = raw_pr.get("evaluation_requirements", {})
                crit = raw_pr.get("kill_and_invalidation_criteria", {})
                kill_switches = KillSwitchLimits(
                    strategy_id=str(raw_pr.get("strategy_id") or "W2_PAPER"),
                    registration_date=(
                        str(raw_pr["registration_date"])
                        if raw_pr.get("registration_date") is not None
                        else None
                    ),
                    sample_status=str(raw_pr.get("sample_status") or "FORWARD_ONLY"),
                    min_closed_trades=int(eval_req.get("minimum_closed_trades", 30)),
                    min_calendar_weeks=int(eval_req.get("minimum_calendar_weeks", 26)),
                    max_drawdown_pct=float(crit.get("drop_if_max_drawdown_pct_gt", 10.0)),
                    min_spread_adjusted_net_pnl_inr=float(
                        crit.get("drop_if_spread_adjusted_net_pnl_inr_lte_at_min_trades", 0.0)
                    ),
                    max_consecutive_stop_losses=int(
                        crit.get("drop_if_consecutive_stop_losses_gte", 5)
                    ),
                    max_forced_margin_shortfalls=int(
                        crit.get("drop_if_forced_margin_shortfalls_gt", 0)
                    ),
                    max_p75_fut_spread_bps=_safe_float(
                        crit.get("drop_if_calibrated_p75_fut_spread_bps_gt")
                    ),
                    max_p75_opt_spread_bps=_safe_float(
                        crit.get("drop_if_calibrated_p75_opt_spread_bps_gt")
                    ),
                )
            except (ConfigLoadError, KeyError, TypeError, ValueError):
                kill_switches = None

        cost_ph: dict[str, Any] = {}
        if rp.costs_yaml is not None and rp.costs_yaml.exists():
            try:
                raw_c = read_yaml_mapping(rp.costs_yaml)
                versions = raw_c.get("versions")
                if isinstance(versions, list) and versions:
                    active_v = versions[-1]
                    opts = active_v.get("options", {}).get("slippage", {})
                    futs = active_v.get("futures", {}).get("slippage", {})
                    cost_ph = {
                        "version": str(active_v.get("version") or "unknown"),
                        "is_placeholder": bool(active_v.get("is_placeholder", False)),
                        "options_spread_fraction": _safe_float(opts.get("spread_fraction")),
                        "futures_spread_fraction": _safe_float(futs.get("spread_fraction")),
                    }
            except ConfigLoadError:
                cost_ph = {}

        spread_summary: list[dict[str, Any]] = []
        spread_report: dict[str, Any] = {}
        sp_dir = gold_spreads_dir()
        sp_pq = rp.folder / "spread_summary.parquet"
        if not sp_pq.exists():
            sp_pq = sp_dir / "spread_summary.parquet"
        if sp_pq.exists():
            try:
                spread_summary = query_parquet_dicts(
                    "SELECT * FROM read_parquet(?) ORDER BY trade_date DESC LIMIT 100",
                    [str(sp_pq)],
                )
            except Exception:
                spread_summary = []

        sp_json = rp.folder / "spread_calibration_report.json"
        if not sp_json.exists():
            sp_json = sp_dir / "spread_calibration_report.json"
        if sp_json.exists():
            try:
                import json

                loaded = json.loads(sp_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    spread_report = loaded
            except Exception:
                spread_report = {}

        paper_vs_bt: list[dict[str, Any]] = []
        eff_cmp = compare_run_id if compare_run_id and compare_run_id in self._runs else None
        if rp.equity_curve.exists() and eff_cmp is not None:
            cmp_rp = self._runs[eff_cmp]
            if cmp_rp.equity_curve.exists():
                p_rows = query_parquet_dicts(
                    "SELECT CAST(trade_date AS DATE) AS d, equity_net_inr, daily_net_pnl_inr "
                    "FROM read_parquet(?) ORDER BY d ASC",
                    [str(rp.equity_curve)],
                )
                c_rows = query_parquet_dicts(
                    "SELECT CAST(trade_date AS DATE) AS d, equity_net_inr, daily_net_pnl_inr "
                    "FROM read_parquet(?) ORDER BY d ASC",
                    [str(cmp_rp.equity_curve)],
                )
                c_map = {str(r["d"]): r for r in c_rows}
                p_cum = 0.0
                b_cum = 0.0
                for pr in p_rows:
                    d_str = str(pr["d"])
                    p_day = _safe_float(pr.get("daily_net_pnl_inr")) or 0.0
                    p_cum += p_day
                    cr = c_map.get(d_str)
                    b_day = _safe_float(cr.get("daily_net_pnl_inr")) if cr is not None else None
                    if b_day is not None:
                        b_cum += b_day
                    paper_vs_bt.append(
                        {
                            "trade_date": d_str,
                            "paper_cum_pnl_inr": p_cum,
                            "backtest_cum_pnl_inr": b_cum if cr is not None else None,
                            "diff_inr": (p_cum - b_cum) if cr is not None else None,
                        }
                    )

        has_paper_data = (
            rp.equity_curve.exists() or rp.trade_log.exists() or rp.paper_trades.exists()
        )
        empty_msg: str | None = None
        if not has_paper_data:
            empty_msg = rp.entry.empty_state_hint or (
                f"No paper trading data found in {rp.folder}. Point a run entry with "
                "kind: 'paper' in configs/dashboard/runs.yaml at your paper export folder."
            )

        return PaperStatusResponse(
            run_id=run_id,
            is_paper_run=(rp.entry.kind == "paper"),
            has_paper_data=has_paper_data,
            kill_switches=kill_switches,
            cost_placeholder_spreads=cost_ph,
            observed_spread_summary=spread_summary,
            spread_calibration_report=spread_report,
            paper_vs_backtest=paper_vs_bt,
            compare_run_id=eff_cmp,
            empty_state_message=empty_msg,
            banners=banners,
        )

    def get_stress(self, run_id: str) -> StressResponse:
        """Return stress-scenario replay table."""
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.stress_scenarios.exists():
            return StressResponse(
                run_id=run_id,
                available=False,
                rows=[],
                empty_state_message=f"No stress_scenarios.parquet found for run {run_id!r}.",
                banners=banners,
            )
        _cols, missing_opt = validate_parquet_schema(rp.stress_scenarios, STRESS_SCENARIOS_SCHEMA)
        rows = query_parquet_dicts(
            "SELECT * FROM read_parquet(?)",
            [str(rp.stress_scenarios)],
        )
        return StressResponse(
            run_id=run_id,
            available=True,
            rows=rows,
            missing_optional_columns=missing_opt,
            banners=banners,
        )

    def get_cost_sensitivity(self, run_id: str) -> CostSensitivityResponse:
        """Return cost multiplier sensitivity sweep."""
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.cost_sensitivity.exists():
            return CostSensitivityResponse(
                run_id=run_id,
                available=False,
                rows=[],
                empty_state_message=f"No cost_sensitivity.parquet found for run {run_id!r}.",
                banners=banners,
            )
        _cols, missing_opt = validate_parquet_schema(rp.cost_sensitivity, COST_SENSITIVITY_SCHEMA)
        rows = query_parquet_dicts(
            "SELECT * FROM read_parquet(?) ORDER BY cost_multiplier ASC",
            [str(rp.cost_sensitivity)],
        )
        return CostSensitivityResponse(
            run_id=run_id,
            available=True,
            rows=rows,
            missing_optional_columns=missing_opt,
            banners=banners,
        )

    def get_rejected_orders(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        offset: int = 0,
        limit: int = 200,
    ) -> RejectedOrdersResponse:
        """Return paginated rejected order intents and reason counts."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.rejected_orders.exists():
            return RejectedOrdersResponse(
                run_id=run_id,
                available=False,
                total_rejected=0,
                offset=offset,
                limit=limit,
                reason_counts={},
                rows=[],
                empty_state_message=f"No rejected_orders.parquet found for run {run_id!r}.",
                banners=banners,
            )
        _cols, missing_opt = validate_parquet_schema(rp.rejected_orders, REJECTED_ORDERS_SCHEMA)
        params: list[Any] = [str(rp.rejected_orders)]
        where_sql = _date_clause("trade_date", from_date, to_date, params)
        rc_rows = query_parquet_dicts(
            f"SELECT rejection_reason, COUNT(*) AS cnt FROM read_parquet(?){where_sql} "
            "GROUP BY rejection_reason",
            params,
        )
        reason_counts = {str(r["rejection_reason"]): int(r["cnt"]) for r in rc_rows}
        total = sum(reason_counts.values())
        rows = query_parquet_dicts(
            f"SELECT * FROM read_parquet(?){where_sql} "
            "ORDER BY trade_date ASC, intent_id ASC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
        return RejectedOrdersResponse(
            run_id=run_id,
            available=True,
            total_rejected=total,
            offset=offset,
            limit=limit,
            reason_counts=reason_counts,
            rows=rows,
            missing_optional_columns=missing_opt,
            banners=banners,
        )

    def get_attribution(
        self,
        run_id: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        max_points: int = 2000,
    ) -> AttributionResponse:
        """Return cumulative daily PnL attribution and yearly stacked totals."""
        _validate_date_range(from_date, to_date)
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.equity_curve.exists():
            return AttributionResponse(
                run_id=run_id,
                available=False,
                total_points=0,
                returned_points=0,
                downsampled=False,
                totals={},
                series=[],
                yearly=[],
                banners=banners,
            )

        eq_cols, eq_missing = validate_parquet_schema(rp.equity_curve, EQUITY_CURVE_SCHEMA)
        attr_cols = (
            "theta_pnl_inr",
            "vega_pnl_inr",
            "hedged_delta_gamma_pnl_inr",
            "daily_hedge_gross_pnl_inr",
            "residual_higher_order_pnl_inr",
        )
        missing_attr = [c for c in attr_cols if c not in eq_cols]
        has_attr_cols = len(missing_attr) == 0

        params: list[Any] = [str(rp.equity_curve)]
        where_sql = _date_clause("trade_date", from_date, to_date, params)
        rows = query_parquet_dicts(
            f"SELECT * FROM read_parquet(?){where_sql} ORDER BY trade_date ASC",
            params,
        )

        cum = {
            "theta": 0.0,
            "vega": 0.0,
            "hedged_dg": 0.0,
            "hedge": 0.0,
            "residual": 0.0,
            "explicit": 0.0,
            "slippage": 0.0,
            "gross": 0.0,
            "net": 0.0,
        }
        yearly_acc: dict[int, dict[str, float]] = {}
        series_dicts: list[dict[str, Any]] = []

        for r in rows:
            d_iso = str(r["trade_date"])
            yr = int(d_iso[:4])
            th = _safe_float(r.get("theta_pnl_inr")) or 0.0
            vg = _safe_float(r.get("vega_pnl_inr")) or 0.0
            hdg = _safe_float(r.get("hedged_delta_gamma_pnl_inr")) or 0.0
            hg = _safe_float(r.get("daily_hedge_gross_pnl_inr")) or 0.0
            rs = _safe_float(r.get("residual_higher_order_pnl_inr")) or 0.0
            ex = _safe_float(r.get("daily_explicit_charges_inr")) or 0.0
            sl = _safe_float(r.get("daily_slippage_inr")) or 0.0
            gr = _safe_float(r.get("daily_gross_pnl_inr")) or 0.0
            nt = _safe_float(r.get("daily_net_pnl_inr")) or 0.0

            cum["theta"] += th
            cum["vega"] += vg
            cum["hedged_dg"] += hdg
            cum["hedge"] += hg
            cum["residual"] += rs
            cum["explicit"] += ex
            cum["slippage"] += sl
            cum["gross"] += gr
            cum["net"] += nt

            bucket = yearly_acc.setdefault(
                yr,
                {
                    "theta": 0.0,
                    "vega": 0.0,
                    "hedged_dg": 0.0,
                    "hedge": 0.0,
                    "residual": 0.0,
                    "explicit": 0.0,
                    "slippage": 0.0,
                    "gross": 0.0,
                    "net": 0.0,
                },
            )
            bucket["theta"] += th
            bucket["vega"] += vg
            bucket["hedged_dg"] += hdg
            bucket["hedge"] += hg
            bucket["residual"] += rs
            bucket["explicit"] += ex
            bucket["slippage"] += sl
            bucket["gross"] += gr
            bucket["net"] += nt

            series_dicts.append(
                {
                    "trade_date": d_iso,
                    "cum_theta_pnl_inr": cum["theta"],
                    "cum_vega_pnl_inr": cum["vega"],
                    "cum_hedged_delta_gamma_pnl_inr": cum["hedged_dg"],
                    "cum_hedge_pnl_inr": cum["hedge"],
                    "cum_residual_pnl_inr": cum["residual"],
                    "cum_explicit_charges_inr": -cum["explicit"],
                    "cum_slippage_inr": -cum["slippage"],
                    "cum_net_pnl_inr": cum["net"],
                }
            )

        total_points = len(series_dicts)
        sampled, downsampled = downsample_rows_minmax(
            series_dicts,
            y_keys=("cum_net_pnl_inr", "cum_theta_pnl_inr", "cum_vega_pnl_inr"),
            max_points=max_points,
        )
        yearly = [
            YearlyAttributionRow(
                year=yr,
                theta_pnl_inr=b["theta"],
                vega_pnl_inr=b["vega"],
                hedged_delta_gamma_pnl_inr=b["hedged_dg"],
                hedge_pnl_inr=b["hedge"],
                residual_pnl_inr=b["residual"],
                explicit_charges_inr=-b["explicit"],
                slippage_inr=-b["slippage"],
                net_pnl_inr=b["net"],
                gross_pnl_inr=b["gross"],
                option_delta_gamma_pnl_inr=b["hedged_dg"] - b["hedge"],
            )
            for yr, b in sorted(yearly_acc.items())
        ]

        cost_by_type: dict[str, float] = {
            "brokerage_inr": 0.0,
            "stt_inr": 0.0,
            "exchange_txn_inr": 0.0,
            "sebi_turnover_inr": 0.0,
            "stamp_duty_inr": 0.0,
            "gst_inr": 0.0,
            "slippage_inr": 0.0,
            "total_charges_inr": 0.0,
            "total_cost_with_slippage_inr": 0.0,
        }
        cost_by_type_yearly: list[YearlyCostBreakdownRow] = []
        if rp.cost_breakdown.exists():
            validate_parquet_schema(rp.cost_breakdown, COST_BREAKDOWN_SCHEMA)
            cb_params: list[Any] = [str(rp.cost_breakdown)]
            cb_where = _date_clause("fill_date", from_date, to_date, cb_params)
            cb_yearly_rows = query_parquet_dicts(
                "SELECT CAST(EXTRACT(YEAR FROM CAST(fill_date AS DATE)) AS INTEGER) AS yr, "
                "SUM(brokerage_inr) AS brokerage_inr, "
                "SUM(stt_inr) AS stt_inr, "
                "SUM(exchange_txn_inr) AS exchange_txn_inr, "
                "SUM(sebi_turnover_inr) AS sebi_turnover_inr, "
                "SUM(stamp_duty_inr) AS stamp_duty_inr, "
                "SUM(gst_inr) AS gst_inr, "
                "SUM(slippage_inr) AS slippage_inr, "
                "SUM(total_charges_inr) AS total_charges_inr, "
                "SUM(total_cost_with_slippage_inr) AS total_cost_with_slippage_inr "
                f"FROM read_parquet(?){cb_where} "
                "GROUP BY yr ORDER BY yr ASC",
                cb_params,
            )
            for cb_r in cb_yearly_rows:
                yr_i = int(cb_r["yr"])
                gross_yr = yearly_acc.get(yr_i, {}).get("gross", 0.0)
                brk = _safe_float(cb_r.get("brokerage_inr")) or 0.0
                stt = _safe_float(cb_r.get("stt_inr")) or 0.0
                exc = _safe_float(cb_r.get("exchange_txn_inr")) or 0.0
                sebi = _safe_float(cb_r.get("sebi_turnover_inr")) or 0.0
                stamp = _safe_float(cb_r.get("stamp_duty_inr")) or 0.0
                gst = _safe_float(cb_r.get("gst_inr")) or 0.0
                slip = _safe_float(cb_r.get("slippage_inr")) or 0.0
                tot_chg = _safe_float(cb_r.get("total_charges_inr")) or 0.0
                tot_all = _safe_float(cb_r.get("total_cost_with_slippage_inr")) or 0.0
                pct_g = (100.0 * tot_all / abs(gross_yr)) if abs(gross_yr) > 1e-6 else None

                cost_by_type["brokerage_inr"] += brk
                cost_by_type["stt_inr"] += stt
                cost_by_type["exchange_txn_inr"] += exc
                cost_by_type["sebi_turnover_inr"] += sebi
                cost_by_type["stamp_duty_inr"] += stamp
                cost_by_type["gst_inr"] += gst
                cost_by_type["slippage_inr"] += slip
                cost_by_type["total_charges_inr"] += tot_chg
                cost_by_type["total_cost_with_slippage_inr"] += tot_all

                cost_by_type_yearly.append(
                    YearlyCostBreakdownRow(
                        year=yr_i,
                        brokerage_inr=brk,
                        stt_inr=stt,
                        exchange_txn_inr=exc,
                        sebi_turnover_inr=sebi,
                        stamp_duty_inr=stamp,
                        gst_inr=gst,
                        slippage_inr=slip,
                        total_charges_inr=tot_chg,
                        total_cost_with_slippage_inr=tot_all,
                        gross_pnl_inr=gross_yr,
                        cost_pct_of_gross=pct_g,
                    )
                )

        totals = {
            "theta_pnl_inr": cum["theta"],
            "vega_pnl_inr": cum["vega"],
            "hedged_delta_gamma_pnl_inr": cum["hedged_dg"],
            "option_delta_gamma_pnl_inr": cum["hedged_dg"] - cum["hedge"],
            "hedge_pnl_inr": cum["hedge"],
            "residual_pnl_inr": cum["residual"],
            "explicit_charges_inr": -cum["explicit"],
            "slippage_inr": -cum["slippage"],
            "gross_pnl_inr": cum["gross"],
            "net_pnl_inr": cum["net"],
        }
        return AttributionResponse(
            run_id=run_id,
            available=True,
            has_attribution_columns=has_attr_cols,
            missing_optional_columns=eq_missing,
            total_points=total_points,
            returned_points=len(sampled),
            downsampled=downsampled,
            totals=totals,
            series=[AttributionSeriesPoint.model_validate(s) for s in sampled],
            yearly=yearly,
            cost_by_type=cost_by_type,
            cost_by_type_yearly=cost_by_type_yearly,
            banners=banners,
        )

    def get_parameter_grid(self, run_id: str) -> ParameterGridResponse:
        """Return parameter sensitivity grid strictly tagged as in-sample."""
        rp = self._get_run(run_id)
        is_syn, is_ph, _vers, _meta = self._run_flags(rp)
        banners = self._build_banners(
            is_synthetic=is_syn,
            is_placeholder_costs=is_ph,
            kind=rp.entry.kind,
        )
        if not rp.parameter_grid.exists():
            return ParameterGridResponse(
                run_id=run_id,
                available=False,
                in_sample_label=IN_SAMPLE_GRID_LABEL,
                rows=[],
                empty_state_message=f"No parameter grid Parquet found for run {run_id!r}.",
                banners=banners,
            )
        _cols, missing_opt = validate_parquet_schema(rp.parameter_grid, PARAMETER_GRID_SCHEMA)
        rows = query_parquet_dicts(
            "SELECT * FROM read_parquet(?) "
            "ORDER BY iv_rank_threshold ASC, iv_rv_threshold ASC, stop_loss_multiple ASC",
            [str(rp.parameter_grid)],
        )
        return ParameterGridResponse(
            run_id=run_id,
            available=True,
            is_in_sample=True,
            in_sample_label=IN_SAMPLE_GRID_LABEL,
            rows=rows,
            missing_optional_columns=missing_opt,
            banners=banners,
        )

    def list_reports(self, run_id: str) -> ReportListResponse:
        """List markdown reports available inside the run folder."""
        rp = self._get_run(run_id)
        return ReportListResponse(run_id=run_id, reports=self._list_reports_for_run(rp))

    def get_report(self, run_id: str, report_name: str) -> ReportContentResponse:
        """Read one allow-listed markdown report (blocks path traversal)."""
        rp = self._get_run(run_id)
        allowed = set(self._list_reports_for_run(rp))
        if report_name not in allowed:
            raise ReportNotFoundError(
                f"Report {report_name!r} not found in run {run_id!r}. Available: {sorted(allowed)}"
            )
        content = (rp.folder / report_name).read_text(encoding="utf-8")
        return ReportContentResponse(
            run_id=run_id,
            report_name=report_name,
            content_markdown=content,
        )
