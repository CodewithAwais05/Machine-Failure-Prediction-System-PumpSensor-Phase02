import dataclasses

import numpy as np
import pytest

from src.config import TARGET
from src.ml.data import build_feature_spec, make_groups, prepare_split, validate_frame
from src.ml.errors import DataValidationError
from src.ml.models import MODEL_REGISTRY, BalancedGradientBoostingClassifier, get_model_spec
from src.ml.search import build_cv_splits, make_scoring, run_search, stride_subsample
from src.ml.settings import TrainConfig
from sklearn.ensemble import GradientBoostingClassifier


@pytest.fixture(scope="module")
def split(pump_df):
    return prepare_split(validate_frame(pump_df), TrainConfig())


def test_cv_splits_are_chronological_and_group_disjoint(split):
    y, g = split.y_train.to_numpy(), split.groups_train
    splits = build_cv_splits(y, g, 3, seed=42)

    assert len(splits) == 3
    validation_groups = []

    for train_idx, valid_idx in splits:
        train_groups = np.unique(g[train_idx])
        valid_groups = np.unique(g[valid_idx])

        assert len(valid_groups) == 1
        assert train_groups.max() < valid_groups.min()
        assert set(train_groups).isdisjoint(set(valid_groups))
        assert set(y[train_idx]) == {0, 1}
        assert set(y[valid_idx]) == {0, 1}

        validation_groups.append(valid_groups[0])

    assert validation_groups == sorted(validation_groups)
    assert len(set(validation_groups)) == len(validation_groups)

    # Initial historical group is not part of validation.
    assert np.min(g) not in validation_groups



def test_cv_splits_are_reproducible(split):
    y, g = split.y_train.to_numpy(), split.groups_train
    a, b = build_cv_splits(y, g, 3, 7), build_cv_splits(y, g, 3, 7)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))


def test_cv_requires_at_least_two_validation_folds():
    # Two failure episodes produce only one forward-validation fold.
    y = np.array([0] * 40 + [1] * 10 + [0] * 40 + [1] * 10)
    g = make_groups(y)

    with pytest.raises(DataValidationError, match="only 1 valid chronological CV folds"):
        build_cv_splits(y, g, requested_folds=10, seed=0)



def test_cv_needs_two_failure_episodes():
    y = np.array([0] * 50 + [1] * 10)
    with pytest.raises(DataValidationError, match="at least 2 failure episodes"):
        build_cv_splits(y, make_groups(y), 3, 0)


def test_stride_subsample(split):
    X, y, g = stride_subsample(split.X_train, split.y_train, split.groups_train, 4)
    assert len(X) == len(y) == len(g) == len(range(0, len(split.X_train), 4))
    assert stride_subsample(split.X_train, split.y_train, split.groups_train, 1)[0] is split.X_train


def tiny(key, space, search=None):
    spec = get_model_spec(key)
    return dataclasses.replace(spec, param_space=space, search=search or spec.search)


def test_grid_search_returns_best_candidate_and_cv_metrics(split):
    X, y, g = stride_subsample(split.X_train, split.y_train, split.groups_train, 3)
    splits = build_cv_splits(y.to_numpy(), g, 3, 42)
    space = {"classifier__max_depth": [2, 4], "classifier__min_samples_leaf": [20, 100]}
    cfg = TrainConfig(n_jobs=1)

    res = run_search(tiny("decision_tree", space), X, y, splits, split.spec, cfg)

    assert res.n_candidates == 4 and res.search_type == "grid"
    assert res.best_params["classifier__max_depth"] in (2, 4)
    assert res.best_params["classifier__min_samples_leaf"] in (20, 100)
    assert set(res.cv_metrics) == set(make_scoring())
    assert res.best_cv_score == res.cv_metrics["average_precision"]["mean"]
    assert res.best_cv_score == max(c["mean_average_precision"] for c in res.top_candidates)
    assert 0.0 <= res.best_cv_score <= 1.0 and res.cv_folds == 3 and res.search_rows == len(X)
    assert res.to_dict()["best_params"]  # JSON-ready


def test_random_search_caps_candidates_at_grid_size_and_n_iter(split):
    X, y, g = stride_subsample(split.X_train, split.y_train, split.groups_train, 4)
    splits = build_cv_splits(y.to_numpy(), g, 3, 42)
    space = {"classifier__C": [0.1, 1.0]}

    r1 = run_search(tiny("logistic_regression", space, "random"), X, y, splits, split.spec, TrainConfig(n_iter=10, n_jobs=1))
    r2 = run_search(tiny("logistic_regression", {"classifier__C": [0.01, 0.1, 1, 10]}, "random"),
                    X, y, splits, split.spec, TrainConfig(n_iter=3, n_jobs=1))
    assert r1.n_candidates == 2 and r2.n_candidates == 3


def test_search_is_reproducible(split):
    X, y, g = stride_subsample(split.X_train, split.y_train, split.groups_train, 4)
    splits = build_cv_splits(y.to_numpy(), g, 3, 42)
    space = {"classifier__max_depth": [3, 5, 8], "classifier__min_samples_leaf": [20, 100]}
    spec = tiny("decision_tree", space, "random")
    cfg = TrainConfig(n_iter=3, n_jobs=1, random_state=5)
    a = run_search(spec, X, y, splits, split.spec, cfg)
    b = run_search(spec, X, y, splits, split.spec, cfg)
    assert a.best_params == b.best_params and a.best_cv_score == b.best_cv_score


def test_unknown_primary_scoring_rejected(split):
    X, y = split.X_train.iloc[::5], split.y_train.iloc[::5]
    splits = build_cv_splits(y.to_numpy(), split.groups_train[::5], 3, 1)
    with pytest.raises(ValueError, match="primary_scoring"):
        run_search(get_model_spec("decision_tree"), X, y, splits, split.spec, TrainConfig(primary_scoring="accuracy"))


def test_every_registered_model_has_a_valid_space_and_runs(split):
    """Each registry entry builds, fits and scores (1 random candidate, small data)."""
    X, y, g = stride_subsample(split.X_train, split.y_train, split.groups_train, 6)
    splits = build_cv_splits(y.to_numpy(), g, 2, 42)
    cfg = TrainConfig(n_iter=1, n_jobs=1, cv_folds=2)
    for key, spec in MODEL_REGISTRY.items():
        res = run_search(spec, X, y, splits, split.spec, cfg)
        assert np.isfinite(res.best_cv_score), key
        assert set(res.best_params) <= set(spec.param_space), key


def test_balanced_gradient_boosting_actually_reweights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 3))
    y = (X[:, 0] + rng.normal(scale=1.5, size=1500) > 2.2).astype(int)  # rare, noisy positives
    plain = GradientBoostingClassifier(n_estimators=40, random_state=0).fit(X, y)
    balanced = BalancedGradientBoostingClassifier(n_estimators=40, random_state=0).fit(X, y)
    assert balanced.predict(X).sum() > plain.predict(X).sum()  # balanced weighting flags more positives
