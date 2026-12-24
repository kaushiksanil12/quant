"""Purged and embargoed walk-forward cross-validation splitter and leakage detectors."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import polars as pl

from core.contracts.models import StrategyConfig

logger = logging.getLogger(__name__)

DEFAULT_HOLDING_HORIZON_DAYS: int = 21
DEFAULT_MAX_TARGET_CORR_THRESHOLD: float = 0.995


class DataLeakageError(RuntimeError):
    """Raised when purge/embargo invariants fail or future-data leakage is detected."""


@dataclass(frozen=True, slots=True)
class PurgedWalkForwardConfig:
    """Configuration for purged and embargoed walk-forward splitting."""

    train_window_days: int
    test_window_days: int
    step_days: int
    horizon_days: int = DEFAULT_HOLDING_HORIZON_DAYS
    purge_days: int | None = None
    embargo_days: int | None = None
    expanding: bool = False

    def __post_init__(self) -> None:
        if self.train_window_days < 2:
            raise ValueError("train_window_days must be >= 2.")
        if self.test_window_days < 1:
            raise ValueError("test_window_days must be >= 1.")
        if self.step_days < 1:
            raise ValueError("step_days must be >= 1.")
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be >= 1.")

        eff_purge = self.horizon_days if self.purge_days is None else self.purge_days
        eff_embargo = self.horizon_days if self.embargo_days is None else self.embargo_days
        if eff_purge < self.horizon_days:
            raise DataLeakageError(
                f"purge_days ({eff_purge}) must be >= horizon_days ({self.horizon_days})."
            )
        if eff_embargo != self.horizon_days:
            raise DataLeakageError(
                f"embargo_days ({eff_embargo}) must equal horizon_days ({self.horizon_days})."
            )
        object.__setattr__(self, "purge_days", eff_purge)
        object.__setattr__(self, "embargo_days", eff_embargo)

    @property
    def effective_purge_days(self) -> int:
        assert self.purge_days is not None
        return self.purge_days

    @property
    def effective_embargo_days(self) -> int:
        assert self.embargo_days is not None
        return self.embargo_days

    @classmethod
    def from_strategy_config(
        cls,
        config: StrategyConfig,
        *,
        horizon_days: int = DEFAULT_HOLDING_HORIZON_DAYS,
        expanding: bool = False,
    ) -> PurgedWalkForwardConfig:
        """Build splitter config from ``StrategyConfig`` using holding horizon ``h``."""
        wf = config.walk_forward
        eff_purge = max(wf.purge_days, horizon_days)
        return cls(
            train_window_days=wf.train_window_days,
            test_window_days=wf.test_window_days,
            step_days=wf.step_days,
            horizon_days=horizon_days,
            purge_days=eff_purge,
            embargo_days=horizon_days,
            expanding=expanding,
        )


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single purged and embargoed train/test walk-forward fold."""

    fold_id: int
    train_indices: npt.NDArray[np.int64]
    purged_indices: npt.NDArray[np.int64]
    test_indices: npt.NDArray[np.int64]
    embargo_indices: npt.NDArray[np.int64]
    train_start_date: date | None = None
    train_end_date: date | None = None
    test_start_date: date | None = None
    test_end_date: date | None = None


def verify_fold_no_leakage(
    fold: WalkForwardFold,
    *,
    horizon_days: int,
    dates: Sequence[date] | None = None,
    label_end_indices: npt.NDArray[np.int64] | None = None,
) -> None:
    """Verify strict purge, embargo, and temporal separation invariants on a fold.

    Raises ``DataLeakageError`` if any training sample's label horizon overlaps the
    test window or if train/test/purged/embargo index sets intersect.
    """
    if fold.train_indices.size == 0 or fold.test_indices.size == 0:
        raise DataLeakageError(f"Fold {fold.fold_id} contains empty train or test indices.")

    train_set = set(int(i) for i in fold.train_indices)
    test_set = set(int(i) for i in fold.test_indices)
    purged_set = set(int(i) for i in fold.purged_indices)
    embargo_set = set(int(i) for i in fold.embargo_indices)

    if train_set & test_set:
        raise DataLeakageError(f"Fold {fold.fold_id}: train and test indices overlap.")
    if train_set & purged_set:
        raise DataLeakageError(f"Fold {fold.fold_id}: train indices overlap purged indices.")
    if train_set & embargo_set:
        raise DataLeakageError(f"Fold {fold.fold_id}: train indices overlap embargo indices.")

    test_start = int(np.min(fold.test_indices))
    test_end = int(np.max(fold.test_indices))
    max_train = int(np.max(fold.train_indices))

    if max_train >= test_start:
        raise DataLeakageError(
            f"Fold {fold.fold_id}: max_train ({max_train}) >= test_start ({test_start})."
        )
    if max_train + horizon_days >= test_start:
        raise DataLeakageError(
            f"Fold {fold.fold_id}: label window of train index {max_train} extends to "
            f"{max_train + horizon_days}, overlapping test_start {test_start}."
        )
    if label_end_indices is not None:
        max_lbl_end = int(np.max(label_end_indices[fold.train_indices]))
        if max_lbl_end >= test_start:
            raise DataLeakageError(
                f"Fold {fold.fold_id}: explicit label_end_indices reach {max_lbl_end} >= "
                f"test_start {test_start}."
            )

    expected_purge_gap = test_start - max_train - 1
    if expected_purge_gap < horizon_days:
        raise DataLeakageError(
            f"Fold {fold.fold_id}: purge gap ({expected_purge_gap}) < horizon ({horizon_days})."
        )

    if fold.embargo_indices.size > 0:
        min_emb = int(np.min(fold.embargo_indices))
        if min_emb != test_end + 1:
            raise DataLeakageError(
                f"Fold {fold.fold_id}: embargo starts at {min_emb}, expected {test_end + 1}."
            )

    if dates is not None:
        max_tr_date = dates[max_train]
        min_te_date = dates[test_start]
        if max_tr_date >= min_te_date:
            raise DataLeakageError(
                f"Fold {fold.fold_id}: max train date {max_tr_date} >= min test date {min_te_date}."
            )


def generate_purged_walk_forward_folds(
    num_samples: int,
    wf_config: PurgedWalkForwardConfig,
    *,
    dates: Sequence[date] | None = None,
    valid_mask: npt.NDArray[np.bool_] | None = None,
    min_train_samples: int = 30,
) -> list[WalkForwardFold]:
    """Generate sequential purged & embargoed walk-forward folds and log fold boundaries.

    Every training sample ``i`` in ``train_indices`` satisfies ``i + horizon_days < test_start``,
    ensuring zero overlap between training forward labels ``[i + 1, i + h]`` and the
    out-of-sample test window ``[test_start, test_end]``.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if dates is not None and len(dates) != num_samples:
        raise ValueError(f"dates length ({len(dates)}) must match num_samples ({num_samples}).")
    if valid_mask is not None and valid_mask.shape != (num_samples,):
        raise ValueError(
            f"valid_mask shape {valid_mask.shape} must match ({num_samples},)."
        )

    train_win = wf_config.train_window_days
    test_win = wf_config.test_window_days
    step = wf_config.step_days
    purge = wf_config.effective_purge_days
    embargo = wf_config.effective_embargo_days

    folds: list[WalkForwardFold] = []
    fold_id = 0
    cursor_train_end = train_win - 1

    while True:
        test_start = cursor_train_end + purge + 1
        test_end = test_start + test_win - 1
        if test_end >= num_samples:
            break

        train_start = 0 if wf_config.expanding else cursor_train_end - train_win + 1
        raw_train = np.arange(train_start, cursor_train_end + 1, dtype=np.int64)
        raw_purge = np.arange(cursor_train_end + 1, test_start, dtype=np.int64)
        raw_test = np.arange(test_start, test_end + 1, dtype=np.int64)
        emb_end = min(num_samples - 1, test_end + embargo)
        raw_embargo = (
            np.arange(test_end + 1, emb_end + 1, dtype=np.int64)
            if emb_end >= test_end + 1
            else np.empty(0, dtype=np.int64)
        )

        if valid_mask is not None:
            train_idx = raw_train[valid_mask[raw_train]]
            test_idx = raw_test[valid_mask[raw_test]]
        else:
            train_idx = raw_train
            test_idx = raw_test

        if train_idx.size >= min_train_samples and test_idx.size > 0:
            tr_s_date = dates[int(train_idx[0])] if dates is not None else None
            tr_e_date = dates[int(train_idx[-1])] if dates is not None else None
            te_s_date = dates[int(test_idx[0])] if dates is not None else None
            te_e_date = dates[int(test_idx[-1])] if dates is not None else None

            fold = WalkForwardFold(
                fold_id=fold_id,
                train_indices=train_idx,
                purged_indices=raw_purge,
                test_indices=test_idx,
                embargo_indices=raw_embargo,
                train_start_date=tr_s_date,
                train_end_date=tr_e_date,
                test_start_date=te_s_date,
                test_end_date=te_e_date,
            )
            verify_fold_no_leakage(fold, horizon_days=wf_config.horizon_days, dates=dates)
            folds.append(fold)
            logger.info(
                "Fold %d | train=[%d..%d] (%s..%s, n=%d) | purged=[%d..%d] (n=%d) | "
                "test=[%d..%d] (%s..%s, n=%d) | embargo=[%s] (h=%d)",
                fold.fold_id,
                int(train_idx[0]),
                int(train_idx[-1]),
                tr_s_date,
                tr_e_date,
                int(train_idx.size),
                int(raw_purge[0]),
                int(raw_purge[-1]),
                int(raw_purge.size),
                int(test_idx[0]),
                int(test_idx[-1]),
                te_s_date,
                te_e_date,
                int(test_idx.size),
                f"{int(raw_embargo[0])}..{int(raw_embargo[-1])}" if raw_embargo.size else "empty",
                wf_config.horizon_days,
            )
            fold_id += 1

        cursor_train_end += step

    if not folds:
        raise ValueError(
            f"No valid walk-forward folds could be constructed for num_samples={num_samples} "
            f"with train={train_win}, purge={purge}, test={test_win}."
        )
    return folds


def detect_future_feature_leakage(
    raw_df: pl.DataFrame,
    feature_builder: Callable[[pl.DataFrame], npt.NDArray[np.float64]],
    *,
    cutoff_idx: int,
    feature_names: Sequence[str] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> None:
    """Detect lookahead leakage by comparing features at ``<= cutoff_idx`` against truncated
    and future-perturbed copies of ``raw_df``.

    Catches lead shifts (``shift(-k)``), centered rolling windows, and global full-sample
    scalers/imputers fitted across train+test boundaries. Raises ``DataLeakageError``.
    """
    n = raw_df.height
    if not (0 <= cutoff_idx < n - 1):
        raise ValueError(f"cutoff_idx must satisfy 0 <= cutoff_idx < {n - 1}, got {cutoff_idx}.")

    x_full = np.asarray(feature_builder(raw_df), dtype=np.float64)
    if x_full.ndim == 1:
        x_full = x_full[:, np.newaxis]

    df_trunc = raw_df.slice(0, cutoff_idx + 1)
    x_trunc = np.asarray(feature_builder(df_trunc), dtype=np.float64)
    if x_trunc.ndim == 1:
        x_trunc = x_trunc[:, np.newaxis]

    if x_trunc.shape[0] != cutoff_idx + 1 or x_trunc.shape[1] != x_full.shape[1]:
        raise DataLeakageError(
            f"Feature shape mismatch under truncation: full={x_full.shape}, trunc={x_trunc.shape}."
        )

    # Perturb numeric columns strictly after cutoff_idx
    pert_exprs: list[pl.Expr] = []
    idx_col = "_leak_check_row_idx"
    with_idx = raw_df.with_row_index(idx_col)
    numeric_dtypes = (pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64)
    for col_name, dtype in raw_df.schema.items():
        if dtype in numeric_dtypes:
            pert_exprs.append(
                pl.when(pl.col(idx_col) > cutoff_idx)
                .then(pl.col(col_name) * 7.5 + 100.0)
                .otherwise(pl.col(col_name))
                .cast(dtype)
                .alias(col_name)
            )
    df_pert = with_idx.with_columns(pert_exprs).drop(idx_col)
    x_pert = np.asarray(feature_builder(df_pert), dtype=np.float64)
    if x_pert.ndim == 1:
        x_pert = x_pert[:, np.newaxis]

    prefix_full = x_full[: cutoff_idx + 1]
    prefix_pert = x_pert[: cutoff_idx + 1]

    for col_i in range(x_full.shape[1]):
        col_label = feature_names[col_i] if feature_names is not None else f"col_{col_i}"
        same_trunc = np.allclose(
            prefix_full[:, col_i], x_trunc[:, col_i], rtol=rtol, atol=atol, equal_nan=True
        )
        same_pert = np.allclose(
            prefix_full[:, col_i], prefix_pert[:, col_i], rtol=rtol, atol=atol, equal_nan=True
        )
        if not (same_trunc and same_pert):
            raise DataLeakageError(
                f"Future-data lookahead leak detected in feature {col_label!r} "
                f"for rows <= {cutoff_idx}: trunc_match={same_trunc}, pert_match={same_pert}."
            )


def detect_target_leakage_in_features(
    features: npt.NDArray[np.float64],
    targets: npt.NDArray[np.float64],
    train_indices: npt.NDArray[np.int64],
    *,
    feature_names: Sequence[str] | None = None,
    max_abs_corr: float = DEFAULT_MAX_TARGET_CORR_THRESHOLD,
) -> None:
    """Detect direct target/future-label leakage inside a precomputed feature matrix.

    Flags feature columns that reproduce the forward target ``y`` (exact copy or
    ``|corr(X_col, y)| >= max_abs_corr``) inside the training slice.
    """
    x_tr = np.asarray(features, dtype=np.float64)[train_indices]
    y_tr = np.asarray(targets, dtype=np.float64)[train_indices]
    if x_tr.ndim == 1:
        x_tr = x_tr[:, np.newaxis]

    for col_i in range(x_tr.shape[1]):
        col_vals = x_tr[:, col_i]
        valid = np.isfinite(col_vals) & np.isfinite(y_tr)
        if np.sum(valid) < 5:
            continue
        xc = col_vals[valid]
        yc = y_tr[valid]
        col_label = feature_names[col_i] if feature_names is not None else f"col_{col_i}"

        if np.allclose(xc, yc, rtol=1e-6, atol=1e-6):
            raise DataLeakageError(
                f"Target leakage detected: feature {col_label!r} equals forward target y."
            )
        xc_std = float(np.std(xc))
        yc_std = float(np.std(yc))
        if xc_std > 1e-12 and yc_std > 1e-12:
            corr = abs(float(np.corrcoef(xc, yc)[0, 1]))
            if corr >= max_abs_corr:
                raise DataLeakageError(
                    f"Suspected future-label leakage in feature {col_label!r}: "
                    f"|corr(X, y)|={corr:.6f} >= {max_abs_corr:.4f}."
                )
