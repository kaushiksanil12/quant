# Adding a New Chart or View

This dashboard is strictly **read-only**, **GET-only** (only exception: `POST /auth/login` and `POST /auth/logout` for `HttpOnly` cookie auth on private `/live/*` SSE), and isolated from domain packages (`tach.toml`). Follow these steps to add a chart or page without breaking honesty, security, or boundary guarantees.

## 1. Backend (`backend/api/`, optional)
1. **Never import domain services** (`backend.broker`, `backend.paper`, `ml`, `scripts`). Only `core.contracts` is permitted (`tach check`).
2. **Schema contract first**: if reading a new Parquet file, declare a `TableSchemaSpec` in `backend/api/schemas.py` and validate it via `validate_parquet_schema(...)` before running any query.
3. **Read-only DuckDB only**: execute queries through `query_parquet_dicts(...)` in `backend/api/db.py` (enforces `assert_readonly_sql`). Never take filesystem paths from query parameters — resolve paths solely via `configs/dashboard/runs.yaml`.
4. **GET routes only**: register `@app.get(...)` in `backend/api/app.py`. Unauthorized non-GET routes fail `test_api_routes_get_only_and_deliberate_post_break_is_caught` (only `/auth/login` and `/auth/logout` are allowlisted).
5. **Add contract + endpoint tests** in `tests/unit/test_dashboard_api.py` and `tests/unit/test_dashboard_pass_f.py`.

## 2. Frontend (`frontend/src/`)
1. **Typed client & hook**: add response interfaces in `frontend/src/api/types.ts`, a `getJson(...)` method in `frontend/src/api/client.ts`, and a TanStack Query hook in `frontend/src/api/hooks.ts`. For live SSE views, subscribe via the shared `useLiveStream()` context (`LiveStreamContext.tsx`).
2. **Build the view component** in `frontend/src/views/<Name>Page.tsx`:
   - Wrap charts using `ChartFrame` (Lightweight Charts time series) or `EChartFrame` (Apache ECharts heatmaps/histograms/bars), reading shared tokens from `frontend/src/utils/chartTheme.ts`. Both supply `ErrorBoundary scope="chart"`, `role="img"` + `aria-label`, and CSV/PNG export.
   - Display sample sizes (`numTrades`, `numTradingDays`) on every `MetricCard` and table header; use `< 100` low-sample chips.
   - Anchor trade markers strictly at **fill date** (`t+1`), never signal date; anchor volatility forecasts strictly at the date **MADE**.
   - Avoid promotional phrases — `test_frontend_ui_copy_lint_and_deliberate_break` blocks phrases like `"signal to buy"`, `"AI predicts"`, or `"guaranteed return"`.
   - Handle zero rows, single trade, stale, disconnected, market-closed, and missing optional columns gracefully.
3. **Register the route**:
   - Add the view ID to `DashboardViewId` in `frontend/src/store/urlState.ts`.
   - Add a `NAV_ITEMS` entry (with `group` and keyboard shortcut) in `frontend/src/components/AppShell.tsx`.
   - Lazy-load the page inside `frontend/src/App.tsx` (automatically wrapped in `<ErrorBoundary scope="page">` and `<PageSkeleton />`).
4. **Add tests**:
   - Pure helper unit tests (+ `fast-check` properties where invariants hold) in `frontend/src/utils/`.
   - Component tests in `frontend/src/views/` or `frontend/src/components/`.
   - Extend `frontend/e2e/pass_f.spec.ts` so Playwright verifies navigation, persistent honesty banners, and zero critical `axe-core` violations.

## 3. Verify & Document
Run the full quality gate:

```powershell
.venv\Scripts\python.exe scripts\check.py --all
```

Update `docs/artifact_schemas.md` if any table columns are newly consumed, and run `npm.cmd --prefix frontend run bundle:report` to confirm chunk budgets stay within limits.
