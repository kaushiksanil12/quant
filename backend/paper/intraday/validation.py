"""Step 5: Deflated Sharpe Ratio (DSR) reporting and gated HMM regime filter stub."""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

EULER_MASCHERONI: float = 0.5772156649015329


@dataclass(frozen=True, slots=True)
class DsrReport:
    """Deflated Sharpe Ratio result accounting for multiple-testing trials."""

    observed_sharpe: float
    n_obs: int
    n_trials: int
    sharpe_benchmark: float
    dsr: float
    passed: bool


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Acklam-free simple Beasley-Springer-free approximation for tail quantiles."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p must be in (0, 1).")
    # Use inverse-erf series-free bisection for exactness and zero extra deps.
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_deflated_sharpe_ratio(
    observed_sharpe: float,
    n_obs: int,
    n_trials: int,
    sharpe_std_across_trials: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    pass_threshold: float = 0.95,
) -> DsrReport:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio."""
    if n_obs < 2:
        return DsrReport(
            observed_sharpe=observed_sharpe,
            n_obs=n_obs,
            n_trials=n_trials,
            sharpe_benchmark=0.0,
            dsr=0.0,
            passed=False,
        )
    trials = max(1, n_trials)
    if trials == 1 or sharpe_std_across_trials <= 0.0:
        sr_star = 0.0
    else:
        z1 = _norm_ppf_approx(1.0 - 1.0 / trials)
        z2 = _norm_ppf_approx(1.0 - 1.0 / (trials * 2.718281828459045))
        sr_star = sharpe_std_across_trials * (
            (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
        )

    denom_sq = (
        1.0
        - skewness * observed_sharpe
        + ((kurtosis - 1.0) / 4.0) * (observed_sharpe**2)
    )
    if denom_sq <= 1e-12:
        dsr = 0.0
    else:
        z_stat = (observed_sharpe - sr_star) * sqrt(n_obs - 1) / sqrt(denom_sq)
        dsr = _norm_cdf(z_stat)

    return DsrReport(
        observed_sharpe=round(observed_sharpe, 4),
        n_obs=n_obs,
        n_trials=trials,
        sharpe_benchmark=round(sr_star, 4),
        dsr=round(dsr, 4),
        passed=dsr >= pass_threshold,
    )


def should_enable_hmm_addon(baseline_oos_ev_inr: float) -> bool:
    """Gate the v2 3-state walk-forward HMM regime filter on positive baseline EV."""
    return baseline_oos_ev_inr > 0.0
