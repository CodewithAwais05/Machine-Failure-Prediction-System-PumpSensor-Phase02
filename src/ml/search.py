"""Cross-validation strategy and hyper-parameter search.

Cross-validation
----------------
Minute-level rows are near-duplicates of their neighbours, so ordinary
row-wise folds would leak information between training and validation.

We use expanding-window chronological validation. Each failure episode
stays together, and a validation episode is always later than its
training episodes. The first group provides initial training history;
healthy-only groups are not used as validation folds.

Only the training portion of the data ever reaches this module.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline

from src.ml.data import FeatureSpec
from src.ml.errors import DataValidationError
from src.ml.logging_utils import get_logger
from src.ml.models import ModelSpec
from src.ml.pipelines import build_pipeline
from src.ml.settings import TrainConfig

log = get_logger("search")

Split = Tuple[np.ndarray, np.ndarray]


@dataclass
class SearchResult:
    """Outcome of the hyper-parameter search for one model."""

    model_key: str
    label: str
    search_type: str
    best_params: Dict[str, object]
    best_cv_score: float
    primary_scoring: str
    cv_metrics: Dict[str, Dict[str, float]]
    n_candidates: int
    cv_folds: int
    search_rows: int
    seconds: float
    top_candidates: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model_key": self.model_key,
            "label": self.label,
            "search_type": self.search_type,
            "best_params": _jsonable_params(self.best_params),
            "best_cv_score": self.best_cv_score,
            "primary_scoring": self.primary_scoring,
            "cv_metrics": self.cv_metrics,
            "n_candidates": self.n_candidates,
            "cv_folds": self.cv_folds,
            "search_rows": self.search_rows,
            "seconds": round(self.seconds, 2),
            "top_candidates": self.top_candidates,
        }


def _jsonable_params(params: Dict[str, object]) -> Dict[str, object]:
    out = {}
    for k, v in params.items():
        out[k] = v.item() if isinstance(v, np.generic) else v
    return out


# ----------------------------------------------------------------------------
# data thinning + folds
# ----------------------------------------------------------------------------
def stride_subsample(
    X: pd.DataFrame, y: pd.Series, groups: np.ndarray, stride: int
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Keep every ``stride``-th row (uniform in time) for the search phase."""
    if stride <= 1:
        return X, y, groups
    return X.iloc[::stride], y.iloc[::stride], groups[::stride]


def build_cv_splits(
    y: Sequence[int], groups: np.ndarray, requested_folds: int, seed: int
) -> List[Split]:
    """Build expanding-window chronological validation folds.

    Each validation fold contains one complete failure episode.
    Training uses only groups that occurred before that episode.

    The seed is retained for backward-compatible function calls but is
    intentionally unused because chronological folds are deterministic.
    """
    del seed

    y = np.asarray(y)
    groups = np.asarray(groups)

    if len(y) != len(groups):
        raise ValueError("y and groups must have the same length")
    if len(y) == 0:
        raise DataValidationError("Cannot build CV folds from empty data.")

    unique_groups = np.unique(groups)
    positive_groups = np.unique(groups[y == 1])

    if len(positive_groups) < 2:
        raise DataValidationError(
            f"Cross-validation needs at least 2 failure episodes in the training data, "
            f"found {len(positive_groups)}."
        )

    # Each positive group becomes a validation fold, except the first
    # positive group, which is needed as initial training history.
    validation_groups = positive_groups[1:]

    # Keep the most recent requested folds if there are more than requested.
    validation_groups = validation_groups[-requested_folds:]

    splits = []

    for validation_group in validation_groups:
        train_idx = np.flatnonzero(groups < validation_group)
        valid_idx = np.flatnonzero(groups == validation_group)

        if len(train_idx) == 0 or len(valid_idx) == 0:
            continue

        y_train = y[train_idx]
        y_valid = y[valid_idx]

        if len(np.unique(y_train)) < 2 or len(np.unique(y_valid)) < 2:
            continue

        if groups[train_idx].max() >= groups[valid_idx].min():
            raise DataValidationError(
                "Chronological CV error: training groups must precede validation groups."
            )

        splits.append((train_idx, valid_idx))

    if len(splits) < 2:
        raise DataValidationError(
            f"Could build only {len(splits)} valid chronological CV folds. "
            f"At least 2 are required."
        )

    if len(unique_groups) == 0:
        raise DataValidationError("No groups available for cross-validation.")

    return splits


def make_scoring() -> Dict[str, object]:
    """Scorers computed for every candidate. Threshold-free ones rank the models;
    recall / precision / F1 (at the default 0.5 cut-off) are reported alongside."""
    return {
        "average_precision": "average_precision",  # PR-AUC
        "roc_auc": "roc_auc",
        "recall": make_scorer(recall_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }


# ----------------------------------------------------------------------------
# search
# ----------------------------------------------------------------------------
def _grid_size(space: Dict[str, list]) -> int:
    size = 1
    for values in space.values():
        size *= len(values)
    return size


def run_search(
    model: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    splits: List[Split],
    feature_spec: FeatureSpec,
    cfg: TrainConfig,
) -> SearchResult:
    """Cross-validated hyper-parameter search for one model.

    ``refit=False``: the best candidate is picked from the CV results by the
    primary metric; the caller refits it on the full training data afterwards.
    """
    scoring = make_scoring()
    if cfg.primary_scoring not in scoring:
        raise ValueError(f"primary_scoring must be one of {list(scoring)}, got '{cfg.primary_scoring}'")

    pipeline = build_pipeline(model.factory(cfg.random_state), feature_spec, cfg.use_deviation_features)

    grid_size = _grid_size(model.param_space)
    common = dict(
        estimator=pipeline,
        scoring=scoring,
        refit=False,
        cv=splits,
        n_jobs=cfg.n_jobs,
        error_score=np.nan,  # a failed fit becomes NaN instead of aborting the search
        verbose=0,
    )

    if model.search == "grid":
        searcher = GridSearchCV(param_grid=model.param_space, **common)
        n_candidates = grid_size
    else:
        n_candidates = min(cfg.n_iter, grid_size)
        searcher = RandomizedSearchCV(
            param_distributions=model.param_space,
            n_iter=n_candidates,
            random_state=cfg.random_state,
            **common,
        )

    log.info("[%s] %s search: %d candidates x %d folds on %d rows (n_jobs=%s)",
             model.key, model.search, n_candidates, len(splits), len(X), cfg.n_jobs)

    start = time.perf_counter()
    searcher.fit(X, y)
    seconds = time.perf_counter() - start

    results = searcher.cv_results_
    primary_mean = np.asarray(results[f"mean_test_{cfg.primary_scoring}"], dtype=float)

    if np.isnan(primary_mean).all():
        raise RuntimeError(f"[{model.key}] every hyper-parameter candidate failed during cross-validation.")

    n_failed = int(np.isnan(primary_mean).sum())
    if n_failed:
        log.warning("[%s] %d of %d candidates produced no valid score", model.key, n_failed, len(primary_mean))

    best = int(np.nanargmax(primary_mean))

    cv_metrics = {
        name: {
            "mean": float(results[f"mean_test_{name}"][best]),
            "std": float(results[f"std_test_{name}"][best]),
        }
        for name in scoring
    }

    order = np.argsort(-np.nan_to_num(primary_mean, nan=-np.inf))[:5]
    top = [
        {"params": _jsonable_params(results["params"][i]), f"mean_{cfg.primary_scoring}": float(primary_mean[i])}
        for i in order
    ]

    log.info("[%s] best CV %s = %.4f (+/- %.4f) in %.1fs | %s",
             model.key, cfg.primary_scoring, primary_mean[best],
             cv_metrics[cfg.primary_scoring]["std"], seconds, results["params"][best])

    return SearchResult(
        model_key=model.key,
        label=model.label,
        search_type=model.search,
        best_params=dict(results["params"][best]),
        best_cv_score=float(primary_mean[best]),
        primary_scoring=cfg.primary_scoring,
        cv_metrics=cv_metrics,
        n_candidates=int(n_candidates),
        cv_folds=len(splits),
        search_rows=int(len(X)),
        seconds=seconds,
        top_candidates=top,
    )


def out_of_fold_proba(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series,
    splits: List[Split], n_jobs: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Return labels and probabilities for forward-validation rows only.

    Unlike cross_val_predict, forward validation intentionally does not
    validate the initial training history. Therefore predictions are
    collected manually from each validation fold.
    """
    del n_jobs  # folds are processed sequentially to keep memory predictable

    probabilities = []
    labels = []

    for train_idx, valid_idx in splits:
        model = clone(pipeline)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])

        proba = model.predict_proba(X.iloc[valid_idx])[:, 1]

        probabilities.append(proba)
        labels.append(y.iloc[valid_idx].to_numpy())

    if not probabilities:
        raise DataValidationError("No out-of-fold predictions were generated.")

    return np.concatenate(labels), np.concatenate(probabilities)
