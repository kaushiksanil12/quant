"""Strictly READ-ONLY FastAPI application factory exposing GET endpoints only."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from dashboard_api.config import DEFAULT_RUNS_CONFIG_PATH, load_dashboard_config
from dashboard_api.db import ParquetSchemaMismatchError
from dashboard_api.schemas import (
    FOOTER_DISCLAIMER,
    AttributionResponse,
    CostSensitivityResponse,
    EquityResponse,
    ErrorDetailResponse,
    FeaturesResponse,
    FillsResponse,
    ForecastsResponse,
    HealthResponse,
    PaperStatusResponse,
    ParameterGridResponse,
    QualityAnomaliesResponse,
    QualityResponse,
    RejectedOrdersResponse,
    ReportContentResponse,
    ReportListResponse,
    RunListResponse,
    RunSummaryResponse,
    StressResponse,
    TradeDetailResponse,
    TradesResponse,
)
from dashboard_api.service import (
    DashboardDataService,
    InvalidQueryParameterError,
    ReportNotFoundError,
    RunNotFoundError,
    TradeNotFoundError,
)


def create_app(
    *,
    config_path: Path = DEFAULT_RUNS_CONFIG_PATH,
    base_dir: Path | None = None,
) -> FastAPI:
    """Create the configured read-only FastAPI research dashboard backend."""
    cfg, resolved_runs = load_dashboard_config(config_path, base_dir=base_dir)
    service = DashboardDataService(cfg, resolved_runs)

    app = FastAPI(
        title="NSE NIFTY Quant Research Dashboard API (Read-Only)",
        description=(
            "Strictly read-only DuckDB + Parquet API serving research backtest, "
            "volatility forecast, data-quality, and paper-trading views. "
            f"{FOOTER_DISCLAIMER}"
        ),
        version="0.1.0",
    )
    app.state.dashboard_service = service
    app.state.dashboard_config = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["Accept", "Content-Type"],
    )

    @app.exception_handler(RunNotFoundError)
    async def _handle_run_not_found(_request: object, exc: RunNotFoundError) -> JSONResponse:
        body = ErrorDetailResponse(error="run_not_found", message=str(exc))
        return JSONResponse(status_code=404, content=body.model_dump())

    @app.exception_handler(TradeNotFoundError)
    async def _handle_trade_not_found(_request: object, exc: TradeNotFoundError) -> JSONResponse:
        body = ErrorDetailResponse(error="trade_not_found", message=str(exc))
        return JSONResponse(status_code=404, content=body.model_dump())

    @app.exception_handler(ReportNotFoundError)
    async def _handle_report_not_found(_request: object, exc: ReportNotFoundError) -> JSONResponse:
        body = ErrorDetailResponse(error="report_not_found", message=str(exc))
        return JSONResponse(status_code=404, content=body.model_dump())

    @app.exception_handler(InvalidQueryParameterError)
    async def _handle_invalid_query(
        _request: object,
        exc: InvalidQueryParameterError,
    ) -> JSONResponse:
        body = ErrorDetailResponse(error="invalid_query", message=str(exc))
        return JSONResponse(status_code=400, content=body.model_dump())

    @app.exception_handler(ParquetSchemaMismatchError)
    async def _handle_schema_mismatch(
        _request: object,
        exc: ParquetSchemaMismatchError,
    ) -> JSONResponse:
        body = ErrorDetailResponse(
            error="schema_mismatch",
            message=str(exc),
            details={
                "table": exc.table_name,
                "file_path": exc.file_path,
                "missing_columns": exc.missing_columns,
                "expected_required": exc.expected_required,
                "actual_columns": exc.actual_columns,
            },
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def get_health() -> HealthResponse:
        """Return API health status and read-only disclaimer."""
        return HealthResponse()

    @app.get("/runs", response_model=RunListResponse, tags=["runs"])
    def list_runs() -> RunListResponse:
        """List all configured research, holdout, fixture, and paper runs."""
        return service.list_runs()

    @app.get("/runs/{run_id}/summary", response_model=RunSummaryResponse, tags=["runs"])
    def get_run_summary(run_id: str) -> RunSummaryResponse:
        """Return headline metrics, sample sizes, bootstrap CIs, DSR table, and banners."""
        return service.get_summary(run_id)

    @app.get("/runs/{run_id}/equity", response_model=EquityResponse, tags=["series"])
    def get_run_equity(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        max_points: Annotated[int, Query(ge=1, le=20_000)] = 2000,
    ) -> EquityResponse:
        """Return equity curve, drawdown, rolling Sharpe, margin, and shortfall events."""
        return service.get_equity(
            run_id,
            from_date=from_date,
            to_date=to_date,
            max_points=max_points,
        )

    @app.get("/runs/{run_id}/trades", response_model=TradesResponse, tags=["trades"])
    def get_run_trades(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        exit_reason: Annotated[str | None, Query()] = None,
        structure_type: Annotated[str | None, Query()] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=5000)] = 200,
    ) -> TradesResponse:
        """Return paginated trades with explicit signal vs t+1 fill dates."""
        return service.get_trades(
            run_id,
            from_date=from_date,
            to_date=to_date,
            exit_reason=exit_reason,
            structure_type=structure_type,
            offset=offset,
            limit=limit,
        )

    @app.get(
        "/runs/{run_id}/trades/{trade_id}",
        response_model=TradeDetailResponse,
        tags=["trades"],
    )
    def get_run_trade_detail(run_id: str, trade_id: str) -> TradeDetailResponse:
        """Return trade inspector timeline, legs/hedges, itemized costs, and attribution."""
        return service.get_trade_detail(run_id, trade_id)

    @app.get("/runs/{run_id}/fills", response_model=FillsResponse, tags=["trades"])
    def get_run_fills(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        trade_tag: Annotated[str | None, Query()] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=5000)] = 2000,
    ) -> FillsResponse:
        """Return paginated per-fill cost_breakdown rows (entries, exits, delta hedges)."""
        return service.get_fills(
            run_id,
            from_date=from_date,
            to_date=to_date,
            trade_tag=trade_tag,
            offset=offset,
            limit=limit,
        )

    @app.get("/runs/{run_id}/features", response_model=FeaturesResponse, tags=["series"])
    def get_run_features(
        run_id: str,
        cols: Annotated[
            str | None,
            Query(description="Comma-separated feature column names."),
        ] = None,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        max_points: Annotated[int, Query(ge=1, le=20_000)] = 2000,
    ) -> FeaturesResponse:
        """Query daily options/futures features Parquet directly with validation."""
        parsed_cols = [c.strip() for c in cols.split(",") if c.strip()] if cols else None
        return service.get_features(
            run_id,
            cols=parsed_cols,
            from_date=from_date,
            to_date=to_date,
            max_points=max_points,
        )

    @app.get("/runs/{run_id}/forecasts", response_model=ForecastsResponse, tags=["series"])
    def get_run_forecasts(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        max_points: Annotated[int, Query(ge=1, le=20_000)] = 2000,
    ) -> ForecastsResponse:
        """Return OOS volatility forecasts strictly anchored at the date MADE."""
        return service.get_forecasts(
            run_id,
            from_date=from_date,
            to_date=to_date,
            max_points=max_points,
        )

    @app.get("/runs/{run_id}/quality", response_model=QualityResponse, tags=["quality"])
    def get_run_quality(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    ) -> QualityResponse:
        """Return daily data-quality status report and failure-rate aggregates."""
        return service.get_quality(
            run_id,
            from_date=from_date,
            to_date=to_date,
            offset=offset,
            limit=limit,
        )

    @app.get(
        "/runs/{run_id}/quality/anomalies",
        response_model=QualityAnomaliesResponse,
        tags=["quality"],
    )
    def get_run_quality_anomalies(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        check_name: Annotated[str | None, Query()] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=2000)] = 200,
    ) -> QualityAnomaliesResponse:
        """Return paginated rows from sibling quality_anomalies.parquet."""
        return service.get_quality_anomalies(
            run_id,
            from_date=from_date,
            to_date=to_date,
            check_name=check_name,
            offset=offset,
            limit=limit,
        )

    @app.get(
        "/runs/{run_id}/paper/status",
        response_model=PaperStatusResponse,
        tags=["paper"],
    )
    def get_run_paper_status(
        run_id: str,
        compare_run_id: Annotated[str | None, Query(alias="compare")] = None,
    ) -> PaperStatusResponse:
        """Return pre-registered kill criteria, realized vs placeholder spreads, and comparison."""
        return service.get_paper_status(run_id, compare_run_id=compare_run_id)

    @app.get("/runs/{run_id}/stress", response_model=StressResponse, tags=["robustness"])
    def get_run_stress(run_id: str) -> StressResponse:
        """Return stress-scenario replay table."""
        return service.get_stress(run_id)

    @app.get(
        "/runs/{run_id}/cost-sensitivity",
        response_model=CostSensitivityResponse,
        tags=["robustness"],
    )
    def get_run_cost_sensitivity(run_id: str) -> CostSensitivityResponse:
        """Return cost & slippage multiplier sensitivity table."""
        return service.get_cost_sensitivity(run_id)

    @app.get(
        "/runs/{run_id}/rejected-orders",
        response_model=RejectedOrdersResponse,
        tags=["risk"],
    )
    def get_run_rejected_orders(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=5000)] = 200,
    ) -> RejectedOrdersResponse:
        """Return paginated rejected order intents and counts by reason."""
        return service.get_rejected_orders(
            run_id,
            from_date=from_date,
            to_date=to_date,
            offset=offset,
            limit=limit,
        )

    @app.get("/runs/{run_id}/attribution", response_model=AttributionResponse, tags=["series"])
    def get_run_attribution(
        run_id: str,
        from_date: Annotated[date | None, Query(alias="from")] = None,
        to_date: Annotated[date | None, Query(alias="to")] = None,
        max_points: Annotated[int, Query(ge=1, le=20_000)] = 2000,
    ) -> AttributionResponse:
        """Return cumulative daily PnL attribution and yearly stacked totals."""
        return service.get_attribution(
            run_id,
            from_date=from_date,
            to_date=to_date,
            max_points=max_points,
        )

    @app.get(
        "/runs/{run_id}/parameter-grid",
        response_model=ParameterGridResponse,
        tags=["robustness"],
    )
    def get_run_parameter_grid(run_id: str) -> ParameterGridResponse:
        """Return parameter sensitivity grid explicitly labeled as IN-SAMPLE."""
        return service.get_parameter_grid(run_id)

    @app.get("/runs/{run_id}/reports", response_model=ReportListResponse, tags=["reports"])
    def list_run_reports(run_id: str) -> ReportListResponse:
        """List markdown report files inside the run artifact folder."""
        return service.list_reports(run_id)

    @app.get(
        "/runs/{run_id}/reports/{report_name}",
        response_model=ReportContentResponse,
        tags=["reports"],
    )
    def get_run_report(run_id: str, report_name: str) -> ReportContentResponse:
        """Read one allow-listed markdown report file."""
        return service.get_report(run_id, report_name)

    return app


app = create_app()
