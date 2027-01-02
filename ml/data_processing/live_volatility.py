"""Pure causal intraday volatility, term-structure, and regime snapshot builder (Stage 2).

Shared by offline evaluation and the low-memory EC2 live tailer. Zero I/O side effects
beyond read-only loading of an optional ``har_rv_h1`` or Stage 1 log-space HAR-RV bundle.
Stage 1 log-space HAR-RV bundles are strictly **display only** and never gate entries.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import exp, isfinite, log, sqrt
from pathlib import Path
from typing import Any, Literal

TRADING_DAYS_PER_YEAR: float = 252.0
CAS2_BARS_PER_SESSION: float = 78.0  # 09:15-15:45 IST F&O session (390 min / 5 min)
CM_SPOT_RETURNS_PER_SESSION: float = 74.0  # 09:15-15:30 IST CM spot = 75 bars = 74 returns
LOW_VOL_THRESHOLD: float = 0.12
HIGH_VOL_THRESHOLD: float = 0.20

VolRegimeLabel = Literal["LOW_VOL", "NORMAL_VOL", "HIGH_VOL", "UNKNOWN"]
ModelStatusLabel = Literal["no_model", "shadow", "display_only", "active"]


@dataclass(frozen=True, slots=True)
class HarRvH1Artifact:
    """Validated read-only ``har_rv_h1`` or Stage 1 log-space HAR-RV model artifact."""

    model_version: str
    trained_cutoff: str | None
    intercept: float
    beta_daily: float
    beta_weekly: float
    beta_monthly: float
    n_obs: int
    recent_daily_rv: tuple[float, ...] = ()
    latest_rv_h1_forecast_ann: float | None = None
    mode: Literal["shadow", "display_only", "active"] = "shadow"
    is_log_space: bool = False
    residual_variance_log_space: float = 0.0
    display_only: bool = False
    model_id: str | None = None
    qlike_var: float | None = None


def discover_latest_stage1_har_rv_model(data_root: Path | None = None) -> Path | None:
    """Return latest Stage 1 HAR-RV ``model.json`` (prefers 5m, falls back to 1m), if present."""
    root = (
        data_root
        if data_root is not None
        else Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    )
    models_root = root / "gold" / "models"
    for family in ("har_rv_5m_log_h1", "har_rv_1m_log_h1"):
        fam_dir = models_root / family
        if not fam_dir.is_dir():
            continue
        candidates = sorted(
            (
                p / "model.json"
                for p in fam_dir.iterdir()
                if p.is_dir() and (p / "model.json").is_file()
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def _load_stage1_log_har_artifact(
    path: Path,
    raw_bytes: bytes,
    data: dict[str, Any],
) -> tuple[HarRvH1Artifact | None, str]:
    """Load a Stage 1 ``har_rv_*_log_h1`` ``model.json`` strictly as display-only."""
    try:
        intercept = float(data["log_space_intercept"])
        coefs = data["log_space_coefficients"]
        if not isinstance(coefs, list) or len(coefs) != 3:
            return None, "invalid_log_space_coefficients"
        beta_d, beta_w, beta_m = (float(coefs[0]), float(coefs[1]), float(coefs[2]))
        resid_var = float(data.get("residual_variance_log_space", 0.0))
        n_obs = int(data.get("n_final_train_obs", 0))
    except (KeyError, TypeError, ValueError):
        return None, "invalid_stage1_model_params"

    if not all(isfinite(v) for v in (intercept, beta_d, beta_w, beta_m, resid_var)) or n_obs < 24:
        return None, "invalid_stage1_model_params"

    recent_rv: tuple[float, ...] = ()
    recent_raw = data.get("recent_daily_total_rv")
    if isinstance(recent_raw, list) and len(recent_raw) >= 22:
        try:
            vals = tuple(float(x) for x in recent_raw[-22:])
            if all(isfinite(x) and x > 0.0 for x in vals):
                recent_rv = vals
        except (TypeError, ValueError):
            recent_rv = ()

    latest_fc: float | None = None
    raw_fc = data.get("latest_forecast_ann_vol")
    if isinstance(raw_fc, (int, float)) and not isinstance(raw_fc, bool):
        f_fc = float(raw_fc)
        if isfinite(f_fc) and f_fc >= 0.0:
            latest_fc = f_fc

    qlike_var: float | None = None
    metrics_path = path.parent / "metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            q_raw = metrics.get("models", {}).get("har_rv_log_jensen", {}).get("qlike_var")
            if (
                isinstance(q_raw, (int, float))
                and not isinstance(q_raw, bool)
                and isfinite(float(q_raw))
            ):
                qlike_var = round(float(q_raw), 6)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            qlike_var = None

    model_id_raw = data.get("model_id")
    model_id = str(model_id_raw) if model_id_raw else None
    digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
    cutoff_raw = data.get("last_feature_date")
    trained_cutoff = str(cutoff_raw) if cutoff_raw is not None else None
    model_name = str(data.get("model_name") or "har_rv_log_h1")

    return (
        HarRvH1Artifact(
            model_version=model_id or f"{model_name}_{digest}",
            trained_cutoff=trained_cutoff,
            intercept=intercept,
            beta_daily=beta_d,
            beta_weekly=beta_w,
            beta_monthly=beta_m,
            n_obs=n_obs,
            recent_daily_rv=recent_rv,
            latest_rv_h1_forecast_ann=latest_fc,
            mode="display_only",
            is_log_space=True,
            residual_variance_log_space=resid_var,
            display_only=True,
            model_id=model_id,
            qlike_var=qlike_var,
        ),
        "ok",
    )


def load_har_rv_h1_artifact(path: Path | None) -> tuple[HarRvH1Artifact | None, str]:
    """Load and validate a HAR-RV artifact JSON; fail closed to ``(None, reason)``.

    Supports both Stage 1 log-space bundles (``model.json``, forced ``display_only``)
    and legacy ``har_rv_h1`` JSON files (``shadow`` by default).
    """
    if path is None:
        return None, "no_model"
    if not path.exists() or not path.is_file():
        return None, "artifact_not_found"
    try:
        raw_bytes = path.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, "artifact_unreadable"

    if not isinstance(data, dict):
        return None, "invalid_model_type"

    if (
        isinstance(data.get("model_name"), str)
        and str(data["model_name"]).startswith("har_rv_")
        and "log_space_intercept" in data
    ):
        return _load_stage1_log_har_artifact(path, raw_bytes, data)

    if data.get("model") != "har_rv_h1":
        return None, "invalid_model_type"

    params = data.get("final_params")
    if not isinstance(params, dict):
        return None, "missing_final_params"

    try:
        intercept = float(params["intercept"])
        beta_d = float(params["beta_daily"])
        beta_w = float(params["beta_weekly"])
        beta_m = float(params["beta_monthly"])
        n_obs = int(params["n_obs"])
    except (KeyError, TypeError, ValueError):
        return None, "invalid_final_params"

    if not all(isfinite(v) for v in (intercept, beta_d, beta_w, beta_m)) or n_obs < 24:
        return None, "invalid_final_params"

    recent_rv_raw = data.get("recent_daily_rv")
    recent_rv: tuple[float, ...] = ()
    if isinstance(recent_rv_raw, list) and len(recent_rv_raw) >= 22:
        try:
            vals = tuple(float(x) for x in recent_rv_raw[-22:])
            if all(isfinite(x) and x >= 0.0 for x in vals):
                recent_rv = vals
        except (TypeError, ValueError):
            recent_rv = ()

    latest_fc: float | None = None
    raw_fc = data.get("latest_rv_h1_forecast_ann")
    if isinstance(raw_fc, (int, float)) and not isinstance(raw_fc, bool):
        f_fc = float(raw_fc)
        if isfinite(f_fc) and f_fc >= 0.0:
            latest_fc = f_fc

    digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
    cutoff_raw = data.get("last_oos_date") or data.get("trained_cutoff")
    trained_cutoff = str(cutoff_raw) if cutoff_raw is not None else None
    raw_mode = str(data.get("mode") or "shadow")
    mode: Literal["shadow", "active"] = "active" if raw_mode == "active" else "shadow"

    return (
        HarRvH1Artifact(
            model_version=f"har_rv_h1_{digest}",
            trained_cutoff=trained_cutoff,
            intercept=intercept,
            beta_daily=beta_d,
            beta_weekly=beta_w,
            beta_monthly=beta_m,
            n_obs=n_obs,
            recent_daily_rv=recent_rv,
            latest_rv_h1_forecast_ann=latest_fc,
            mode=mode,
        ),
        "ok",
    )


def _predict_from_artifact(
    artifact: HarRvH1Artifact,
    *,
    trading_days: float = TRADING_DAYS_PER_YEAR,
) -> tuple[float | None, str]:
    if artifact.is_log_space:
        if len(artifact.recent_daily_rv) >= 22:
            arr = artifact.recent_daily_rv[-22:]
            rv_d = arr[-1]
            rv_w = sum(arr[-5:]) / 5.0
            rv_m = sum(arr) / float(len(arr))
            if rv_d > 0.0 and rv_w > 0.0 and rv_m > 0.0:
                pred_log = (
                    artifact.intercept
                    + artifact.beta_daily * log(rv_d)
                    + artifact.beta_weekly * log(rv_w)
                    + artifact.beta_monthly * log(rv_m)
                )
                pred_var = exp(pred_log + 0.5 * artifact.residual_variance_log_space)
                return round(sqrt(max(pred_var, 0.0) * trading_days), 6), "stage1_log_space_jensen"
        if artifact.latest_rv_h1_forecast_ann is not None:
            return round(artifact.latest_rv_h1_forecast_ann, 6), "from_artifact_latest_forecast"
        return None, "missing_recent_daily_rv"
    if len(artifact.recent_daily_rv) >= 22:
        arr = artifact.recent_daily_rv[-22:]
        rv_d = arr[-1]
        rv_w = sum(arr[-5:]) / 5.0
        rv_m = sum(arr) / float(len(arr))
        pred_rv = (
            artifact.intercept
            + artifact.beta_daily * rv_d
            + artifact.beta_weekly * rv_w
            + artifact.beta_monthly * rv_m
        )
        return round(sqrt(max(pred_rv, 0.0) * trading_days), 6), "computed_from_recent_rv"
    if artifact.latest_rv_h1_forecast_ann is not None:
        return round(artifact.latest_rv_h1_forecast_ann, 6), "from_artifact_latest_forecast"
    return None, "missing_recent_daily_rv"


def _to_pos_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if isfinite(f) and f > 0.0:
            return f
    return None


def _compute_atm_iv_for_expiry(
    options: Sequence[Mapping[str, Any]],
    *,
    expiry: str,
    spot: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(atm_strike, ce_iv, pe_iv, mid_iv)`` for the strike closest to ``spot``."""
    exp_opts = [
        o
        for o in options
        if str(o.get("expiry_date") or "") == expiry
        and _to_pos_float(o.get("strike_price")) is not None
        and _to_pos_float(o.get("iv")) is not None
    ]
    if not exp_opts:
        return None, None, None, None
    best_strike = min(
        (_to_pos_float(o.get("strike_price")) or spot for o in exp_opts),
        key=lambda k: abs(k - spot),
    )
    ce_iv: float | None = None
    pe_iv: float | None = None
    for opt in exp_opts:
        k = _to_pos_float(opt.get("strike_price"))
        iv = _to_pos_float(opt.get("iv"))
        if k is None or iv is None or abs(k - best_strike) > 1e-6:
            continue
        ot = str(opt.get("option_type") or "").upper()
        if ot == "CE":
            ce_iv = iv
        elif ot == "PE":
            pe_iv = iv
    mid_iv: float | None
    if ce_iv is not None and pe_iv is not None:
        mid_iv = 0.5 * (ce_iv + pe_iv)
    else:
        mid_iv = ce_iv if ce_iv is not None else pe_iv
    return best_strike, ce_iv, pe_iv, mid_iv


def classify_vol_regime(
    *,
    atm_iv_mid: float | None,
    india_vix_level: float | None,
    low_threshold: float = LOW_VOL_THRESHOLD,
    high_threshold: float = HIGH_VOL_THRESHOLD,
) -> tuple[VolRegimeLabel, str | None]:
    """Transparent rule-based volatility regime label (no fabricated HMM)."""
    ref_vol: float | None = None
    source: str | None = None
    if atm_iv_mid is not None and atm_iv_mid > 0.0:
        ref_vol = atm_iv_mid
        source = "atm_iv_mid"
    elif india_vix_level is not None and india_vix_level > 0.0:
        ref_vol = india_vix_level / 100.0
        source = "india_vix"
    if ref_vol is None:
        return "UNKNOWN", None
    if ref_vol < low_threshold:
        return "LOW_VOL", source
    if ref_vol > high_threshold:
        return "HIGH_VOL", source
    return "NORMAL_VOL", source


def build_live_volatility_snapshot(
    *,
    updated_at_ist: str,
    trade_date: str,
    closed_spot_bars: Sequence[Mapping[str, Any]],
    options_snapshot: Sequence[Mapping[str, Any]],
    spot_ltp: float | None,
    india_vix_level: float | None,
    basis_pts: float | None = None,
    artifact: HarRvH1Artifact | None = None,
    artifact_reason: str = "no_model",
    min_iv_cheapness_ratio: float = 1.0,
) -> dict[str, Any]:
    """Compute strictly causal intraday volatility, term slope, regime, and vol-gate snapshot."""
    closes = [
        float(b["close"])
        for b in closed_spot_bars
        if isinstance(b.get("close"), (int, float))
        and not isinstance(b.get("close"), bool)
        and isfinite(float(b["close"]))
        and float(b["close"]) > 0.0
    ]
    n_bars = len(closes)
    n_returns = max(0, n_bars - 1)
    rv_so_far: float | None = None
    rv_pace_ann: float | None = None
    rv_reason: str | None = None

    if n_returns >= 1:
        rv_val = 0.0
        for prev_px, curr_px in pairwise(closes):
            r = log(curr_px / prev_px)
            rv_val += r * r
        rv_so_far = round(rv_val, 10)
        # Scale intraday RV to full-session CM spot equivalent (75 bars = 74 close returns).
        full_session_rv = rv_val * (CM_SPOT_RETURNS_PER_SESSION / float(n_returns))
        rv_pace_ann = round(sqrt(max(full_session_rv, 0.0) * TRADING_DAYS_PER_YEAR), 6)
    else:
        rv_reason = "insufficient_closed_bars"

    # Nearest & next expiry ATM IV (from non-stale quotes received so far).
    expiries = sorted(
        {
            str(o["expiry_date"])
            for o in options_snapshot
            if o.get("expiry_date") and _to_pos_float(o.get("iv")) is not None
        }
    )
    atm_expiry: str | None = expiries[0] if expiries else None
    atm_strike: float | None = None
    atm_iv_ce: float | None = None
    atm_iv_pe: float | None = None
    atm_iv_mid: float | None = None
    next_atm_iv_mid: float | None = None
    iv_term_slope: float | None = None
    atm_iv_reason: str | None = None

    if spot_ltp is not None and spot_ltp > 0.0 and atm_expiry is not None:
        atm_strike, atm_iv_ce, atm_iv_pe, atm_iv_mid = _compute_atm_iv_for_expiry(
            options_snapshot, expiry=atm_expiry, spot=spot_ltp
        )
        if atm_iv_mid is None:
            atm_iv_reason = "no_valid_atm_iv_quote"
        elif len(expiries) >= 2:
            _, _, _, next_atm_iv_mid = _compute_atm_iv_for_expiry(
                options_snapshot, expiry=expiries[1], spot=spot_ltp
            )
            if next_atm_iv_mid is not None:
                iv_term_slope = round(next_atm_iv_mid - atm_iv_mid, 6)
    elif spot_ltp is None or spot_ltp <= 0.0:
        atm_iv_reason = "missing_spot"
    else:
        atm_iv_reason = "no_option_iv_quotes"

    rv_to_iv_ratio: float | None = None
    if rv_pace_ann is not None and atm_iv_mid is not None and atm_iv_mid > 0.0:
        rv_to_iv_ratio = round(rv_pace_ann / atm_iv_mid, 6)

    vol_regime, regime_source = classify_vol_regime(
        atm_iv_mid=atm_iv_mid,
        india_vix_level=india_vix_level,
    )

    # Optional HAR-RV forecast — Stage 1 log-space bundles are strictly display-only (no gating).
    model_status: ModelStatusLabel = "no_model"
    model_version: str | None = None
    trained_cutoff: str | None = None
    har_fc_ann: float | None = None
    har_fc_source: str | None = None
    har_display_only = False
    har_model_id: str | None = None
    har_qlike_var: float | None = None
    cheapness_allow: bool | None = None
    cheapness_ratio: float | None = None
    cheapness_reason = artifact_reason

    if artifact is not None:
        model_status = artifact.mode
        model_version = artifact.model_version
        trained_cutoff = artifact.trained_cutoff
        har_display_only = artifact.display_only
        har_model_id = artifact.model_id
        har_qlike_var = artifact.qlike_var
        har_fc_ann, har_fc_source = _predict_from_artifact(artifact)
        if artifact.display_only:
            # Display only: never gate/allow/block trade entries.
            cheapness_allow = None
            cheapness_ratio = (
                round(har_fc_ann / atm_iv_mid, 6)
                if har_fc_ann is not None and atm_iv_mid is not None and atm_iv_mid > 0.0
                else None
            )
            cheapness_reason = "display_only" if har_fc_ann is not None else har_fc_source
        elif har_fc_ann is not None and atm_iv_mid is not None and atm_iv_mid > 0.0:
            cheapness_ratio = round(har_fc_ann / atm_iv_mid, 6)
            cheapness_allow = cheapness_ratio > min_iv_cheapness_ratio
            cheapness_reason = "vol_cheap_pass" if cheapness_allow else "iv_expensive_block"
        elif har_fc_ann is None:
            cheapness_reason = har_fc_source
        else:
            cheapness_reason = "missing_atm_iv"

    return {
        "updated_at_ist": updated_at_ist,
        "trade_date": trade_date,
        "closed_bars_count": n_bars,
        "return_intervals_count": n_returns,
        "realized_var_intraday_so_far": rv_so_far,
        "realized_vol_intraday_pace_ann": rv_pace_ann,
        "realized_vol_reason": rv_reason,
        "spot_ltp": spot_ltp,
        "india_vix_level": india_vix_level,
        "basis_pts": basis_pts,
        "atm_expiry_date": atm_expiry,
        "atm_strike": atm_strike,
        "atm_iv_ce": round(atm_iv_ce, 6) if atm_iv_ce is not None else None,
        "atm_iv_pe": round(atm_iv_pe, 6) if atm_iv_pe is not None else None,
        "atm_iv_mid": round(atm_iv_mid, 6) if atm_iv_mid is not None else None,
        "atm_iv_reason": atm_iv_reason,
        "next_expiry_date": expiries[1] if len(expiries) >= 2 else None,
        "next_atm_iv_mid": round(next_atm_iv_mid, 6) if next_atm_iv_mid is not None else None,
        "iv_term_slope": iv_term_slope,
        "rv_to_atm_iv_ratio": rv_to_iv_ratio,
        "vol_regime": vol_regime,
        "vol_regime_source": regime_source,
        "vol_regime_thresholds": {
            "low_below": LOW_VOL_THRESHOLD,
            "high_above": HIGH_VOL_THRESHOLD,
        },
        "hmm_status": "disabled_pending_positive_oos_ev",
        "model_status": model_status,
        "model_version": model_version,
        "trained_cutoff": trained_cutoff,
        "har_rv_display_only": har_display_only,
        "har_rv_model_id": har_model_id,
        "har_rv_qlike_var": har_qlike_var,
        "har_rv_h1_forecast_ann": har_fc_ann,
        "har_rv_h1_forecast_source": har_fc_source,
        "cheapness_allow_entry": cheapness_allow,
        "cheapness_ratio": cheapness_ratio,
        "cheapness_reason": cheapness_reason,
    }
