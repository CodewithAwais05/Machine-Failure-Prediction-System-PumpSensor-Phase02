"""Cross-validation strategy and hyper-parameter search.

Cross-validation
----------------
Minute-level rows are near-duplicates of their neighbours, so ordinary
(row-wise) folds would put almost the same reading in train and validation.
Folds are therefore built with ``StratifiedGroupKFold``: every failure episode
(see ``data.make_groups``) stays inside ONE fold, and folds are stratified so
each validation fold contains failures. The folds are computed ONCE and reused
for every model, so all models are compared on identical splits.

Only the training portion of the data ever reaches this module; the held-out
test set is not used for tuning or model selection.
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
    StratifiedGroupKFold,
    cross_val_predict,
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
    """Stratified, group-aware folds; reduces the fold count if the data cannot support it.

    Raises DataValidationError when no valid fold layout exists (every training
    and validation fold must contain both classes).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)

    positive_groups = len(np.unique(groups[y == 1]))
    if positive_groups < 2:
        raise DataValidationError(
            f"Cross-validation needs at least 2 failure episodes in the training data, found {positive_groups}."
        )

    placeholder = np.zeros(len(y))

    for k in range(min(requested_folds, positive_groups), 1, -1):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        try:
            splits = list(cv.split(placeholder, y, groups))
        except ValueError:
            continue

        if all(len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 for tr, va in splits):
            if k != requested_folds:
                log.warning("Using %d CV folds instead of %d (only %d failure episodes in train)",
                            k, requested_folds, positive_groups)
            return splits

    raise DataValidationError(
        "Could not build cross-validation folds in which every train and validation "
        "fold contains both classes."
    )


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
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, splits: List[Split], n_jobs: int = 1
) -> np.ndarray:
    """Failure probability of every training row, predicted by a model that never saw that row's fold."""
    proba = cross_val_predict(
        clone(pipeline), X, y, cv=splits, method="predict_proba", n_jobs=n_jobs
    )
    return proba[:, 1]
