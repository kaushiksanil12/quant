// Aligned strictly with backend/api/schemas.py (Pydantic v2 models).

export type RunKind = "backtest" | "paper";
export type BannerSeverity = "warning" | "caution" | "info";
export type PeriodTag = "in_sample" | "holdout" | "paper";

export interface BannerMessage {
  severity: BannerSeverity;
  code: string;
  message: string;
}

export interface SchemaMismatchDetails {
  table?: string;
  file_path?: string;
  missing_columns?: string[];
  expected_required?: string[];
  actual_columns?: string[];
}

export interface ErrorDetailResponse {
  error: string;
  message: string;
  details: SchemaMismatchDetails;
}

export interface HealthResponse {
  status: "ok";
  read_only: boolean;
  version: string;
  disclaimer: string;
}

export interface RunListItem {
  id: string;
  name: string;
  description: string;
  kind: RunKind;
  available: boolean;
  is_synthetic: boolean;
  is_placeholder_costs: boolean;
  sample_status: string;
  period_start: string | null;
  period_end: string | null;
  holdout_start: string | null;
  holdout_end: string | null;
  num_trading_days: number | null;
  num_trades: number | null;
  banners: BannerMessage[];
  available_sources: Record<string, boolean>;
  empty_state_message: string | null;
  equity_curve_matches_trade_log: boolean;
}

export interface RunListResponse {
  runs: RunListItem[];
  footer_disclaimer: string;
}

export interface SampleSizeMeta {
  num_trades: number;
  num_trading_days: number;
  low_sample_warning: boolean;
  threshold: number;
}

export interface MetricScopeRecord {
  scope: string;
  num_trading_days: number;
  starting_capital_inr: number | null;
  ending_equity_inr: number | null;
  total_pnl_inr: number | null;
  total_return_pct: number | null;
  cagr_pct: number | null;
  annualized_vol_pct: number | null;
  sharpe_ratio: number | null;
  excess_sharpe_ratio: number | null;
  excess_cagr_pct: number | null;
  excess_risk_free_rate_annual: number | null;
  collateralized_total_return_pct: number | null;
  collateralized_cagr_pct: number | null;
  return_on_avg_active_margin_pct: number | null;
  ann_return_on_avg_active_margin_pct: number | null;
  ann_return_on_avg_margin_pct: number | null;
  sortino_ratio: number | null;
  max_drawdown_pct: number | null;
  max_drawdown_duration_days: number | null;
  calmar_ratio: number | null;
  num_trades: number;
  winning_trades: number | null;
  losing_trades: number | null;
  win_rate_pct: number | null;
  profit_factor: number | null;
  avg_win_inr: number | null;
  avg_loss_inr: number | null;
  expectancy_inr: number | null;
  time_in_market_pct: number | null;
  avg_margin_utilization_pct: number | null;
  avg_active_margin_utilization_pct: number | null;
  max_margin_utilization_pct: number | null;
  total_explicit_charges_inr: number | null;
  total_slippage_inr: number | null;
  total_costs_with_slippage_inr: number | null;
}

export interface DistributionBin {
  label: string;
  bin_min: number;
  bin_max: number;
  count: number;
}

export interface BootstrapCiBand {
  metric: string;
  point_estimate: number | null;
  ci_lower: number | null;
  ci_upper: number | null;
  confidence_level: number;
  n_bootstrap: number;
  block_length: number;
  source: "metadata" | "computed_daily_block_bootstrap";
  histogram_bins?: DistributionBin[];
}

export interface DsrAssumptionRow {
  trials: number;
  trial_sr_std_label: string;
  trial_sr_std: number;
  observed_sharpe: number;
  benchmark_sharpe: number;
  dsr: number;
  z_score: number;
}

export interface RunSummaryResponse {
  run_id: string;
  name: string;
  description: string;
  kind: RunKind;
  is_synthetic: boolean;
  is_placeholder_costs: boolean;
  placeholder_cost_versions: string[];
  sample_status: string;
  in_sample_note: string | null;
  period_start: string | null;
  period_end: string | null;
  holdout_start: string | null;
  holdout_end: string | null;
  banners: BannerMessage[];
  sample_size: SampleSizeMeta | null;
  metrics_gross: MetricScopeRecord | null;
  metrics_net: MetricScopeRecord | null;
  bootstrap_cis: BootstrapCiBand[];
  dsr_table: DsrAssumptionRow[];
  missing_optional_columns: Record<string, string[]>;
  available_sources: Record<string, boolean>;
  available_reports: string[];
  empty_state_message: string | null;
  equity_curve_matches_trade_log: boolean;
  model_role_label: string;
  footer_disclaimer: string;
}

export interface EquityPoint {
  trade_date: string;
  underlying_spot: number | null;
  cash_inr: number | null;
  option_mtm_inr: number | null;
  equity_net_inr: number | null;
  equity_gross_inr: number | null;
  drawdown_net_pct: number | null;
  drawdown_gross_pct: number | null;
  daily_gross_pnl_inr: number | null;
  daily_net_pnl_inr: number | null;
  daily_option_gross_pnl_inr: number | null;
  daily_hedge_gross_pnl_inr: number | null;
  daily_explicit_charges_inr: number | null;
  daily_slippage_inr: number | null;
  daily_total_costs_inr: number | null;
  theta_pnl_inr: number | null;
  vega_pnl_inr: number | null;
  option_delta_pnl_inr: number | null;
  option_gamma_pnl_inr: number | null;
  hedged_delta_gamma_pnl_inr: number | null;
  residual_higher_order_pnl_inr: number | null;
  rolling_sharpe_63d: number | null;
  rolling_sharpe_252d: number | null;
  has_open_position: boolean;
  open_position_id: string | null;
  hedge_signed_lots: number | null;
  net_delta_lots: number | null;
  portfolio_gamma_units: number | null;
  portfolio_theta_per_day_inr: number | null;
  portfolio_vega_inr: number | null;
  required_span_inr: number | null;
  required_exposure_inr: number | null;
  total_required_margin_inr: number | null;
  margin_utilization_pct: number | null;
  margin_approved: boolean | null;
  signal_action: string | null;
  entry_skip_reason: string | null;
  exit_reason: string | null;
  period_tag: PeriodTag;
}

export interface MarginShortfallEvent {
  trade_date: string;
  open_position_id: string | null;
  total_required_margin_inr: number | null;
  margin_utilization_pct: number | null;
  exit_reason: string | null;
}

export interface DailyPnlDistribution {
  count: number;
  mean_inr: number | null;
  std_inr: number | null;
  skewness: number | null;
  excess_kurtosis: number | null;
  min_inr: number | null;
  max_inr: number | null;
}

export interface EquityResponse {
  run_id: string;
  available: boolean;
  total_points: number;
  filtered_points: number;
  returned_points: number;
  downsampled: boolean;
  missing_optional_columns: string[];
  points: EquityPoint[];
  margin_shortfall_events: MarginShortfallEvent[];
  daily_pnl_stats: DailyPnlDistribution | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface TradeSummaryRow {
  position_id: string;
  structure_type: string;
  entry_signal_date: string;
  entry_date: string;
  exit_date: string | null;
  exit_reason: string | null;
  target_expiry: string | null;
  atm_strike: number | null;
  lots: number | null;
  lot_size: number | null;
  initial_credit_ref_inr: number | null;
  initial_credit_exec_inr: number | null;
  gross_option_pnl_inr: number | null;
  gross_hedge_pnl_inr: number | null;
  explicit_charges_inr: number | null;
  slippage_inr: number | null;
  total_costs_inr: number | null;
  net_pnl_inr: number | null;
  holding_trading_days: number | null;
  hedge_rebalance_count: number | null;
  is_closed: boolean;
  period_tag: PeriodTag;
}

export interface TradesResponse {
  run_id: string;
  available: boolean;
  is_paper: boolean;
  total_trades: number;
  offset: number;
  limit: number;
  trades: TradeSummaryRow[];
  paper_fills: Record<string, unknown>[];
  missing_optional_columns: string[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface FoldBoundary {
  fold_id: number;
  start_date: string;
  end_date: string;
  n_obs: number;
}

export interface ForecastPoint {
  date: string;
  rv_forecast: number | null;
  fold_id: number;
  y_true: number | null;
  forecast_error: number | null;
  forecast_minus_realized: number | null;
  outcome_known_date: string | null;
}

export interface WalkForwardMetricRow {
  scope: string;
  fold_id: number | null;
  model_name: string;
  n_obs: number;
  rmse: number | null;
  qlike: number | null;
  mz_alpha: number | null;
  mz_beta: number | null;
  mz_r2: number | null;
  mz_wald_stat: number | null;
  mz_wald_pvalue: number | null;
}

export interface ForecastsResponse {
  run_id: string;
  available: boolean;
  model_role_label: string;
  date_semantics: string;
  total_points: number;
  returned_points: number;
  downsampled: boolean;
  label_horizon_days: number | null;
  purge_days: number | null;
  embargo_days: number | null;
  folds: FoldBoundary[];
  points: ForecastPoint[];
  walk_forward_metrics: WalkForwardMetricRow[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface LegCostRow {
  fill_id: string;
  leg_id: string | null;
  trade_tag: string | null;
  signal_date: string;
  fill_date: string;
  quote_date: string | null;
  contract_symbol: string;
  instrument_type: string;
  side: string;
  execution_channel: string | null;
  quantity_lots: number;
  lot_size: number;
  quantity_units: number | null;
  reference_price: number;
  effective_fill_price: number;
  turnover_inr: number | null;
  slippage_per_unit_inr: number | null;
  slippage_inr: number;
  brokerage_inr: number;
  stt_inr: number;
  exchange_txn_inr: number;
  sebi_turnover_inr: number;
  stamp_duty_inr: number;
  gst_inr: number;
  total_charges_inr: number;
  total_cost_with_slippage_inr: number;
  cost_schedule_version: string | null;
  is_placeholder_schedule: boolean | null;
}

export interface FillsResponse {
  run_id: string;
  available: boolean;
  total_fills: number;
  offset: number;
  limit: number;
  fills: LegCostRow[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface FeaturesResponse {
  run_id: string;
  available: boolean;
  requested_columns: string[];
  resolved_columns: Record<string, string>;
  available_columns: string[];
  missing_optional_columns: string[];
  total_points: number;
  returned_points: number;
  downsampled: boolean;
  rows: Record<string, string | number | boolean | null>[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface TradeTimelinePoint {
  trade_date: string;
  underlying_spot: number | null;
  daily_gross_pnl_inr: number | null;
  daily_net_pnl_inr: number | null;
  cumulative_net_pnl_inr: number | null;
  net_delta_lots: number | null;
  hedge_signed_lots: number | null;
  margin_utilization_pct: number | null;
  theta_pnl_inr: number | null;
  vega_pnl_inr: number | null;
  hedged_delta_gamma_pnl_inr: number | null;
  daily_hedge_gross_pnl_inr: number | null;
  residual_higher_order_pnl_inr: number | null;
  daily_total_costs_inr: number | null;
}

export interface SignalVsFillRow {
  fill_id: string;
  trade_tag: string | null;
  contract_symbol: string;
  side: string;
  signal_date: string;
  fill_date: string;
  reference_price: number;
  effective_fill_price: number;
  price_diff_inr: number;
  slippage_inr: number;
}

export interface GreekAttributionItem {
  component: string;
  label: string;
  value_inr: number;
}

export interface TradeDetailResponse {
  run_id: string;
  trade: TradeSummaryRow;
  timeline_source: "open_position_id" | "date_range_fallback" | "unavailable";
  timeline: TradeTimelinePoint[];
  legs_and_hedges: LegCostRow[];
  cost_totals: Record<string, number>;
  greek_attribution: GreekAttributionItem[];
  signal_vs_fill: SignalVsFillRow[];
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface AttributionSeriesPoint {
  trade_date: string;
  cum_theta_pnl_inr: number;
  cum_vega_pnl_inr: number;
  cum_hedged_delta_gamma_pnl_inr: number;
  cum_hedge_pnl_inr: number;
  cum_residual_pnl_inr: number;
  cum_explicit_charges_inr: number;
  cum_slippage_inr: number;
  cum_net_pnl_inr: number;
}

export interface YearlyAttributionRow {
  year: number;
  theta_pnl_inr: number;
  vega_pnl_inr: number;
  hedged_delta_gamma_pnl_inr: number;
  hedge_pnl_inr: number;
  residual_pnl_inr: number;
  explicit_charges_inr: number;
  slippage_inr: number;
  net_pnl_inr: number;
  gross_pnl_inr?: number;
  option_delta_gamma_pnl_inr?: number;
}

export interface YearlyCostBreakdownRow {
  year: number;
  brokerage_inr: number;
  stt_inr: number;
  exchange_txn_inr: number;
  sebi_turnover_inr: number;
  stamp_duty_inr: number;
  gst_inr: number;
  slippage_inr: number;
  total_charges_inr: number;
  total_cost_with_slippage_inr: number;
  gross_pnl_inr: number;
  cost_pct_of_gross: number | null;
}

export interface AttributionResponse {
  run_id: string;
  available: boolean;
  has_attribution_columns?: boolean;
  missing_optional_columns?: string[];
  total_points: number;
  returned_points: number;
  downsampled: boolean;
  totals: Record<string, number>;
  series: AttributionSeriesPoint[];
  yearly: YearlyAttributionRow[];
  cost_by_type?: Record<string, number>;
  cost_by_type_yearly?: YearlyCostBreakdownRow[];
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface QualitySummary {
  total_days: number;
  passed_days: number;
  failed_days: number;
  parity_flagged_days: number;
  mean_iv_solver_failure_rate: number | null;
  max_iv_solver_failure_rate: number | null;
}

export interface QualityResponse {
  run_id: string;
  available: boolean;
  total_days: number;
  offset: number;
  limit: number;
  summary: QualitySummary | null;
  missing_optional_columns: string[];
  rows: Record<string, string | number | boolean | null>[];
  cache_freshness?: Record<string, unknown> | null;
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface QualityAnomaliesResponse {
  run_id: string;
  available: boolean;
  total_anomalies: number;
  offset: number;
  limit: number;
  check_counts: Record<string, number>;
  rows: Record<string, string | number | boolean | null>[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface ParameterGridResponse {
  run_id: string;
  available: boolean;
  is_in_sample: boolean;
  in_sample_label: string;
  rows: Record<string, string | number | boolean | null>[];
  missing_optional_columns: string[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface CostSensitivityResponse {
  run_id: string;
  available: boolean;
  rows: Record<string, string | number | boolean | null>[];
  missing_optional_columns: string[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface StressResponse {
  run_id: string;
  available: boolean;
  rows: Record<string, string | number | boolean | null>[];
  missing_optional_columns: string[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface RejectedOrdersResponse {
  run_id: string;
  available: boolean;
  total_rejected: number;
  offset: number;
  limit: number;
  reason_counts: Record<string, number>;
  rows: Record<string, string | number | boolean | null>[];
  missing_optional_columns: string[];
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface ReportListResponse {
  run_id: string;
  reports: string[];
}

export interface ReportContentResponse {
  run_id: string;
  report_name: string;
  content_markdown: string;
}

export interface KillSwitchLimits {
  strategy_id: string;
  registration_date: string | null;
  sample_status: string;
  min_closed_trades: number;
  min_calendar_weeks: number;
  max_drawdown_pct: number;
  min_spread_adjusted_net_pnl_inr: number;
  max_consecutive_stop_losses: number;
  max_forced_margin_shortfalls: number;
  max_p75_fut_spread_bps: number | null;
  max_p75_opt_spread_bps: number | null;
}

export interface PaperStatusResponse {
  run_id: string;
  is_paper_run: boolean;
  has_paper_data: boolean;
  kill_switches: KillSwitchLimits | null;
  cost_placeholder_spreads: Record<string, string | number | boolean | null>;
  observed_spread_summary: Record<string, string | number | boolean | null>[];
  spread_calibration_report: Record<string, unknown>;
  paper_vs_backtest: Record<string, string | number | boolean | null>[];
  compare_run_id: string | null;
  empty_state_message: string | null;
  banners: BannerMessage[];
  footer_disclaimer: string;
}

export interface AuthStatusResponse {
  auth_enabled: boolean;
  authenticated: boolean;
}

export interface ClosedSpotBar {
  trade_date: string;
  bar_start_ist: string;
  bar_close_ist: string;
  open: number;
  high: number;
  low: number;
  close: number;
  tick_count: number;
  emitted_at_ist: string | null;
}

export interface GapEvent {
  gap_start_ist: string;
  gap_end_ist: string;
  duration_ms: number;
  reason: string;
}

export interface LiveHealthResponse {
  status: "healthy" | "degraded" | "stale" | "no_data";
  updated_at_ist: string | null;
  trade_date: string | null;
  collector_data_dir: string | null;
  day_dir_exists: boolean;
  parts_seen_count: number;
  last_part_name: string | null;
  last_part_age_seconds: number | null;
  flush_lag_ms: number | null;
  rows_ingested: number;
  new_rows_last_poll: number;
  stale_rows: number;
  stale_rate: number;
  market_is_open: boolean;
  market_session_label: string;
  market_is_expiry_day: boolean;
  market_open_ist: string | null;
  market_close_ist: string | null;
  gaps_today_count: number;
  gaps_today_seconds: number;
  gaps_today: GapEvent[];
  quality_report_status: string | null;
  quality_report: Record<string, unknown> | null;
  compacted_fallback_used: boolean;
  compacted_fallback_count: number;
  last_bar_close_ist: string | null;
  bars_emitted_last_poll: number;
  disk_free_gb: number | null;
  mem_available_mb: number | null;
  model_status: "no_model" | "shadow" | "display_only" | "active";
  last_error: string | null;
}

export interface LiveMarketResponse {
  updated_at_ist: string | null;
  trade_date: string | null;
  last_epoch_ms: number;
  spot: { ltp?: number; received_at_ist?: string | null; received_epoch_ms?: number } | null;
  future: {
    trading_symbol?: string | null;
    ltp?: number | null;
    bid?: number | null;
    ask?: number | null;
    spread_pts?: number | null;
    basis_pts?: number | null;
    received_at_ist?: string | null;
  } | null;
  vix: { ltp?: number; received_at_ist?: string | null } | null;
  basis_pts: number | null;
  bars_closed_count: number;
  last_bar_close_ist: string | null;
  closed_bars_session_label: "CURRENT_SESSION" | "PREVIOUS_SESSION" | "NONE";
  closed_bars_trade_date: string | null;
  closed_spot_5m: ClosedSpotBar[];
  options_snapshot: Record<string, string | number | null>[];
  model_status: "no_model" | "shadow" | "display_only" | "active";
}

export interface LiveVolatilityResponse {
  updated_at_ist: string | null;
  trade_date: string | null;
  closed_bars_count: number;
  return_intervals_count: number;
  realized_var_intraday_so_far: number | null;
  realized_vol_intraday_pace_ann: number | null;
  realized_vol_reason: string | null;
  spot_ltp: number | null;
  india_vix_level: number | null;
  basis_pts: number | null;
  atm_expiry_date: string | null;
  atm_strike: number | null;
  atm_iv_ce: number | null;
  atm_iv_pe: number | null;
  atm_iv_mid: number | null;
  atm_iv_reason: string | null;
  next_expiry_date: string | null;
  next_atm_iv_mid: number | null;
  iv_term_slope: number | null;
  rv_to_atm_iv_ratio: number | null;
  vol_regime: "LOW_VOL" | "NORMAL_VOL" | "HIGH_VOL" | "UNKNOWN";
  vol_regime_source: string | null;
  vol_regime_thresholds: Record<string, number>;
  hmm_status: string;
  model_status: "no_model" | "shadow" | "display_only" | "active";
  model_version: string | null;
  trained_cutoff: string | null;
  har_rv_display_only?: boolean;
  har_rv_model_id?: string | null;
  har_rv_qlike_var?: number | null;
  har_rv_h1_forecast_ann: number | null;
  har_rv_h1_forecast_source: string | null;
  cheapness_allow_entry: boolean | null;
  cheapness_ratio: number | null;
  cheapness_reason: string | null;
}

export interface LiveRegimeResponse {
  updated_at_ist: string | null;
  trade_date: string | null;
  vol_regime: "LOW_VOL" | "NORMAL_VOL" | "HIGH_VOL" | "UNKNOWN";
  vol_regime_source: string | null;
  vol_regime_thresholds: Record<string, number>;
  atm_iv_mid: number | null;
  india_vix_level: number | null;
  basis_pts: number | null;
  iv_term_slope: number | null;
  rv_to_atm_iv_ratio: number | null;
  hmm_status: string;
  model_status: "no_model" | "shadow" | "display_only" | "active";
}

export const SYNTHETIC_BANNER_TEXT = "SYNTHETIC DATA - NOT EVIDENCE OF EDGE";
export const PLACEHOLDER_COST_BANNER_TEXT = "COST AND SPREAD ASSUMPTIONS ARE PLACEHOLDERS";
export const FOOTER_DISCLAIMER_TEXT = "Research tool, not investment advice.";
