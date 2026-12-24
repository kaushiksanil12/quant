"""Step 3: Triple-Barrier labeling, 6-feature builder, Purged Walk-Forward CV,
L2-regularized Logistic Regression, and Platt scaling calibration.

Strictly causal: no look-ahead bias, no random K-fold.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import exp

import numpy as np


@dataclass(frozen=True, slots=True)
class TripleBarrierConfig:
    """Exit barriers matching intraday long-option rules."""

    take_profit_pct: float = 0.30  # +25% to +35%
    stop_loss_pct: float = 0.15  # -12% to -15%
    max_hold_bars: int = 6  # 6 x 5-min bars = 30 minutes


@dataclass(frozen=True, slots=True)
class IntradayFeatureRow:
    """Six-feature vector aligned to the 15:40 IST NSE F&O close."""

    opening_momentum_30m: float  # 09:15-09:45 return vs prev close
    spot_return_15m: float
    spot_return_30m: float
    vwap_distance_atr: float  # (Price - VWAP) / Intraday_ATR
    order_flow_imbalance: float  # Multi-level L8 OFI (30-60s)
    book_pressure: float  # (V_bid - V_ask) / (V_bid + V_ask)
    session_time_bucket: float  # 0.0 (09:15) to 1.0 (15:40 IST)

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.opening_momentum_30m,
                self.spot_return_15m,
                self.spot_return_30m,
                self.vwap_distance_atr,
                self.order_flow_imbalance,
                self.book_pressure,
                self.session_time_bucket,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class WalkForwardSplit:
    """Single purged walk-forward fold with a 1-day embargo gap."""

    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray


@dataclass(frozen=True, slots=True)
class L2LogRegModel:
    """Minimal L2-regularized multinomial/binary logistic model with Platt scaling."""

    weights: np.ndarray
    bias: float
    platt_a: float = 1.0
    platt_b: float = 0.0
    mean: np.ndarray | None = None
    std: np.ndarray | None = None


def label_triple_barrier(
    option_prices: Sequence[float],
    config: TripleBarrierConfig = TripleBarrierConfig(),
) -> np.ndarray:
    """Label each bar with +1 (TP first), -1 (SL first), or 0 (timeout).

    Uses future bars strictly for offline labeling only.
    """
    prices = np.asarray(option_prices, dtype=np.float64)
    labels = np.zeros(prices.size, dtype=np.int8)
    for i in range(prices.size):
        entry = prices[i]
        if entry <= 0.0:
            labels[i] = 0
            continue
        tp_level = entry * (1.0 + config.take_profit_pct)
        sl_level = entry * (1.0 - config.stop_loss_pct)
        end = min(i + config.max_hold_bars + 1, prices.size)
        outcome = 0
        for j in range(i + 1, end):
            px = prices[j]
            if px <= sl_level:
                outcome = -1
                break
            if px >= tp_level:
                outcome = 1
                break
        labels[i] = outcome
    return labels


def compute_session_time_bucket(minute_of_day_ist: int) -> float:
    """Normalize IST minute-of-day onto [0, 1] for 09:15 (555) to 15:40 (940)."""
    start_min = 9 * 60 + 15
    end_min = 15 * 60 + 40
    clamped = max(start_min, min(end_min, minute_of_day_ist))
    return (clamped - start_min) / (end_min - start_min)


def iter_purged_walk_forward_splits(
    session_ids: Sequence[int],
    n_splits: int = 4,
    min_train_sessions: int = 5,
    embargo_sessions: int = 1,
) -> Iterator[WalkForwardSplit]:
    """Generate expanding-window walk-forward CV splits with embargo gap."""
    arr = np.asarray(session_ids)
    unique_sessions = np.unique(arr)
    n_sess = unique_sessions.size
    if n_sess <= min_train_sessions + embargo_sessions:
        raise ValueError("Not enough sessions for purged walk-forward CV.")

    remaining = n_sess - min_train_sessions - embargo_sessions
    step = max(1, remaining // max(n_splits, 1))
    for fold_id in range(n_splits):
        train_end_idx = min_train_sessions + fold_id * step
        test_start_idx = train_end_idx + embargo_sessions
        if test_start_idx >= n_sess:
            break
        test_end_idx = min(test_start_idx + step, n_sess)
        train_sessions = set(unique_sessions[:train_end_idx].tolist())
        test_sessions = set(unique_sessions[test_start_idx:test_end_idx].tolist())
        train_idx = np.flatnonzero([s in train_sessions for s in arr])
        test_idx = np.flatnonzero([s in test_sessions for s in arr])
        if train_idx.size > 0 and test_idx.size > 0:
            yield WalkForwardSplit(
                fold_id=fold_id,
                train_indices=train_idx,
                test_indices=test_idx,
            )


def _sigmoid(z: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-arr))


def fit_l2_logreg(
    x_train: np.ndarray,
    y_binary: np.ndarray,
    l2_lambda: float = 1.0,
    lr: float = 0.05,
    epochs: int = 400,
) -> L2LogRegModel:
    """Fit binary L2-regularized logistic regression (TP=+1 vs non-TP)."""
    mean = np.mean(x_train, axis=0)
    std = np.where(np.std(x_train, axis=0) < 1e-8, 1.0, np.std(x_train, axis=0))
    xs = (x_train - mean) / std
    y = np.asarray(y_binary, dtype=np.float64)

    n_samples, n_features = xs.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    for _ in range(epochs):
        probs = _sigmoid(xs @ w + b)
        err = probs - y
        grad_w = (xs.T @ err) / n_samples + (l2_lambda / n_samples) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return L2LogRegModel(weights=w, bias=b, mean=mean, std=std)


def _raw_logit(model: L2LogRegModel, x: np.ndarray) -> np.ndarray:
    xs = (x - model.mean) / model.std if model.mean is not None and model.std is not None else x
    return np.asarray(xs @ model.weights + model.bias, dtype=np.float64)


def fit_platt_scaling(
    model: L2LogRegModel,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    lr: float = 0.05,
    epochs: int = 300,
) -> L2LogRegModel:
    """Calibrate logits on a held-out fold using Platt scaling."""
    logits = _raw_logit(model, x_cal)
    y = np.asarray(y_cal, dtype=np.float64)
    a = 1.0
    b = 0.0
    for _ in range(epochs):
        probs = _sigmoid(a * logits + b)
        err = probs - y
        a -= lr * float(np.mean(err * logits))
        b -= lr * float(np.mean(err))
    return L2LogRegModel(
        weights=model.weights,
        bias=model.bias,
        platt_a=a,
        platt_b=b,
        mean=model.mean,
        std=model.std,
    )


def predict_calibrated_proba(model: L2LogRegModel, x: np.ndarray) -> np.ndarray:
    """Return Platt-calibrated probabilities in [0, 1]."""
    logits = _raw_logit(model, x)
    return _sigmoid(model.platt_a * logits + model.platt_b)


def safe_scalar_sigmoid(x: float) -> float:
    """Scalar sigmoid helper with overflow protection."""
    z = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + exp(-z))
