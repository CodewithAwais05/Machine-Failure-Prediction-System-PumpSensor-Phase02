import json

import numpy as np
import pytest

from src.config import STATUS_COL, TARGET
from src.ml import train as train_module
from src.ml.errors import DataValidationError
from src.ml.models import MODEL_REGISTRY
from src.ml.settings import TrainConfig
from src.ml.train import main, train_and_evaluate
from tests.conftest import small_config


def test_summary_structure(trained):
    md, mt = trained["metadata"], trained["metrics"]
    cfg = trained["cfg"]

    assert md["model_key"] in cfg.models
    assert set(mt["model_comparison_cv"]) == set(cfg.models) and mt["failed_models"] == {}
    assert 0.0 <= md["decision_threshold"] <= 1.0
    assert md["data"]["train_events"] + md["data"]["test_events"] == md["data"]["failure_events"] == 6
    assert md["data"]["train_end"] < md["data"]["test_start"]
    assert md["timings_s"]["total_s"] > 0 and md["library_versions"]["scikit-learn"]
    for r in mt["model_comparison_cv"].values():
        assert 0.0 <= r["best_cv_score"] <= 1.0 and r["cv_folds"] >= 2


def test_selected_model_has_best_cv_score(trained):
    cv = trained["metrics"]["model_comparison_cv"]
    best = max(cv, key=lambda k: cv[k]["best_cv_score"])
    assert trained["metadata"]["model_key"] == best


def test_test_metrics_computed_on_test_rows_only(trained):
    test = trained["metrics"]["test"]
    assert test["n_samples"] == trained["metadata"]["data"]["test_rows"]
    assert test["n_positive"] == trained["metadata"]["data"]["test_positive"]
    for op in test["operating_points"].values():
        cm = op["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == test["n_samples"]
        assert cm["fn"] + cm["tp"] == test["n_positive"]


def test_baseline_reference_is_chance_level(trained):
    base = trained["metrics"]["baseline_test_reference_only"]
    assert base["roc_auc"] == pytest.approx(0.5)
    assert base["pr_auc"] == pytest.approx(base["base_rate"], abs=1e-9)


def test_pipeline_learns_the_synthetic_signal(trained):
    """Plumbing sanity check on SYNTHETIC data with an injected drift: labels and features must be aligned."""
    test = trained["metrics"]["test"]
    assert test["roc_auc"] > 0.8
    assert test["pr_auc"] > 2 * test["base_rate"]


def test_no_leaky_feature_in_final_model(trained):
    names = trained["metadata"]["preprocessed_feature_names"]
    joined = " ".join(names)
    for banned in (TARGET, STATUS_COL, "machine", "timestamp", "roll"):
        assert banned not in joined
    assert not any(n.endswith("_z") for n in names)  # no Phase-01 z-score columns
    assert "dev__deviation_mean_abs" in names  # trained-in-pipeline replacement of the Phase-01 column
    assert all(n.startswith(("num__", "dev__", "cat__")) for n in names)


def test_threshold_chosen_without_test_set(trained):
    """The policy recall is measured on out-of-fold TRAIN predictions."""
    pol = trained["metadata"]["threshold_policy"]
    assert pol["oof_recall"] >= pol["recall_target"] - 1e-9


def test_only_selected_model_and_baseline_touch_the_test_set(tmp_path, processed_csv, monkeypatch):
    calls = []
    real = train_module.evaluate_pipeline

    def spy(pipeline, X, y, thresholds=None):
        calls.append((type(pipeline.named_steps["classifier"]).__name__, len(X)))
        return real(pipeline, X, y, thresholds)

    monkeypatch.setattr(train_module, "evaluate_pipeline", spy)
    summary = train_and_evaluate(small_config(tmp_path, processed_csv))

    assert len(calls) == 2  # selected model + dummy baseline; the other candidate never sees test rows
    assert {n for _, n in calls} == {summary["metadata"]["data"]["test_rows"]}
    assert "DummyClassifier" in [c for c, _ in calls]


def test_runs_are_reproducible(tmp_path, processed_csv):
    a = train_and_evaluate(small_config(tmp_path / "a", processed_csv, models=["decision_tree", "random_forest"], n_iter=2))
    b = train_and_evaluate(small_config(tmp_path / "b", processed_csv, models=["decision_tree", "random_forest"], n_iter=2))

    assert a["metadata"]["model_key"] == b["metadata"]["model_key"]
    assert a["metadata"]["best_params"] == b["metadata"]["best_params"]
    assert a["metadata"]["decision_threshold"] == b["metadata"]["decision_threshold"]
    assert a["metrics"]["test"]["pr_auc"] == b["metrics"]["test"]["pr_auc"]


def test_all_four_required_models_and_optional_extra_train(tmp_path, pump_df):
    keys = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "hist_gradient_boosting"]
    assert set(keys) == set(MODEL_REGISTRY)
    cfg = small_config(tmp_path, "unused.csv", models=keys, n_iter=1, search_stride=4, cv_folds=2)
    summary = train_and_evaluate(cfg, df=pump_df)
    assert set(summary["metrics"]["model_comparison_cv"]) == set(keys)


def test_failure_of_one_model_is_isolated(tmp_path, processed_csv, monkeypatch):
    real = train_module.run_search

    def flaky(model, *a, **k):
        if model.key == "decision_tree":
            raise RuntimeError("boom")
        return real(model, *a, **k)

    monkeypatch.setattr(train_module, "run_search", flaky)
    summary = train_and_evaluate(small_config(tmp_path, processed_csv))
    assert summary["metadata"]["model_key"] == "logistic_regression"
    assert "decision_tree" in summary["metrics"]["failed_models"]


def test_all_models_failing_raises(tmp_path, processed_csv, monkeypatch):
    monkeypatch.setattr(train_module, "run_search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError, match="Every model failed"):
        train_and_evaluate(small_config(tmp_path, processed_csv))


def test_bad_configuration_is_rejected(tmp_path, processed_csv):
    with pytest.raises(ValueError):
        TrainConfig(cv_folds=1)
    with pytest.raises(ValueError):
        TrainConfig(recall_target=0)
    with pytest.raises(ValueError):
        TrainConfig(search_stride=0)
    with pytest.raises(ValueError, match="Unknown model"):
        train_and_evaluate(small_config(tmp_path, processed_csv, models=["svm"]))
    with pytest.raises(ValueError, match="primary_scoring"):
        train_and_evaluate(small_config(tmp_path, processed_csv, primary_scoring="accuracy"))


def test_too_few_failures_gives_clear_error(tmp_path, pump_df):
    from tests.synthetic import make_pump_frame
    df = make_pump_frame(n_events=2, positions=[3000, 8000])
    with pytest.raises(DataValidationError):
        train_and_evaluate(small_config(tmp_path, "unused.csv"), df=df)


def test_raw_sensors_only_mode(tmp_path, processed_csv):
    s = train_and_evaluate(small_config(tmp_path, processed_csv, use_deviation_features=False))
    assert not any(n.startswith("dev__") for n in s["metadata"]["preprocessed_feature_names"])


def test_cli_success_and_failure(tmp_path, processed_csv, capsys):
    rc = main(["--data", str(processed_csv), "--model-dir", str(tmp_path), "--models", "logistic_regression",
               "decision_tree", "--n-iter", "2", "--stride", "2", "--n-jobs", "1",
               "--log-file", str(tmp_path / "log.txt")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Selected model" in out and "Held-out test set" in out
    assert (tmp_path / "pump_failure_pipeline.joblib").exists()
    assert "Selected model" in (tmp_path / "log.txt").read_text() or (tmp_path / "log.txt").stat().st_size > 0

    assert main(["--data", str(tmp_path / "missing.csv"), "--model-dir", str(tmp_path),
                 "--log-file", str(tmp_path / "log.txt")]) == 2
