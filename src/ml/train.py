"""End-to-end training: load -> split -> tune each model -> select -> threshold -> test -> save.

Run:  python -m src.ml.train            (defaults from src/config.py)
      python -m src.ml.train --help     (all adjustable options)

Order of operations (the held-out test set is touched exactly once, at step 6):
  1. load + validate the Phase-01 processed data
  2. chronological, event-based train / test split
  3. cross-validated hyper-parameter search per model (train data only)
  4. model selection by mean CV PR-AUC
  5. decision threshold from out-of-fold TRAIN predictions (recall target)
  6. refit the selected model on all train rows; evaluate once on the test set
  7. save the fitted Pipeline + metadata + metrics
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src import config
from src.ml.data import SplitData, load_processed, prepare_split, validate_frame
from src.ml.errors import DataValidationError
from src.ml.evaluate import DEFAULT_THRESHOLD, evaluate_pipeline, threshold_for_recall
from src.ml.logging_utils import configure_logging, get_logger
from src.ml.models import BASELINE_KEY, available_models, get_model_spec, make_baseline
from src.ml.persist import library_versions, save_artifact
from src.ml.pipelines import build_pipeline
from src.ml.search import (
    SearchResult,
    build_cv_splits,
    make_scoring,
    out_of_fold_proba,
    run_search,
    stride_subsample,
)
from src.ml.settings import TrainConfig

log = get_logger("train")


def _peak_memory_mb() -> Optional[float]:
    """Peak resident memory of THIS process (best effort; the `resource` module is Unix-only)."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / 1024 / (1024 if sys.platform == "darwin" else 1), 1)
    except Exception:
        return None


def train_and_evaluate(cfg: TrainConfig, df: Optional[pd.DataFrame] = None) -> dict:
    """Run the whole workflow and return a summary (also written to disk).

    Args:
        cfg: training configuration.
        df:  optional already-loaded processed frame (used by tests); by default
             the Phase-01 CSV at ``cfg.data_path`` is loaded.
    """
    started = time.perf_counter()
    timings: Dict[str, float] = {}
    unknown = [m for m in cfg.models if m not in available_models()]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Available: {available_models()}")
    if cfg.primary_scoring not in make_scoring():
        raise ValueError(f"Unknown primary_scoring '{cfg.primary_scoring}'. Available: {list(make_scoring())}")

    # 1-2. data ---------------------------------------------------------------
    t = time.perf_counter()
    if df is None:
        df = load_processed(cfg.data_path, build_if_missing=cfg.build_data_if_missing)
        source = str(cfg.data_path)
    else:
        df = validate_frame(df)
        source = "in-memory DataFrame"
    split: SplitData = prepare_split(df, cfg)
    del df  # the split holds the only copy that is needed
    timings["load_and_split_s"] = time.perf_counter() - t

    # search subset + folds (identical for every model) ----------------------------
    X_s, y_s, g_s = stride_subsample(split.X_train, split.y_train, split.groups_train, cfg.search_stride)
    splits = build_cv_splits(y_s, g_s, cfg.cv_folds, cfg.random_state)
    log.info("Search data: %d of %d train rows (stride %d), %d CV folds",
             len(X_s), len(split.X_train), cfg.search_stride, len(splits))

    # 3. hyper-parameter search per model --------------------------------------------
    results: Dict[str, SearchResult] = {}
    failures: Dict[str, str] = {}

    for key in cfg.models:
        try:
            results[key] = run_search(get_model_spec(key), X_s, y_s, splits, split.spec, cfg)
        except Exception as exc:  # one failing model must not discard the others
            log.exception("Model %s failed during search", key)
            failures[key] = f"{type(exc).__name__}: {exc}"

    timings["search_s"] = sum(r.seconds for r in results.values())

    if not results:
        raise RuntimeError(f"Every model failed during hyper-parameter search: {failures}")

    # 4. selection (CV only; test set not involved) ---------------------------------------
    best_key = max(
        results,
        key=lambda k: (results[k].best_cv_score, results[k].cv_metrics["recall"]["mean"]),
    )
    best = results[best_key]
    log.info("Selected model: %s (CV %s = %.4f)", best.label, cfg.primary_scoring, best.best_cv_score)

    model_spec = get_model_spec(best_key)
    pipeline = build_pipeline(model_spec.factory(cfg.random_state), split.spec, cfg.use_deviation_features)
    pipeline.set_params(**best.best_params)

    # 5. decision threshold from out-of-fold TRAIN predictions -------------------------------
    t = time.perf_counter()
    oof_y, oof = out_of_fold_proba(
        pipeline, X_s, y_s, splits, n_jobs=cfg.n_jobs
    )

    threshold, oof_point = threshold_for_recall(
        oof_y, oof, cfg.recall_target
    )
    timings["threshold_s"] = time.perf_counter() - t
    log.info("Threshold %.4f reaches OOF recall %.3f at precision %.3f (target recall %.2f)",
             threshold, oof_point["recall"], oof_point["precision"], cfg.recall_target)

    # 6. refit on ALL train rows, evaluate once on the held-out test set ------------------------
    t = time.perf_counter()
    pipeline.fit(split.X_train, split.y_train)
    timings["final_fit_s"] = time.perf_counter() - t
    log.info("Final fit on %d rows took %.1fs", len(split.X_train), timings["final_fit_s"])

    test_eval = evaluate_pipeline(
        pipeline,
        split.X_test,
        split.y_test,
        {"default_0.5": DEFAULT_THRESHOLD, "recall_target_threshold": threshold},
    )

    baseline = build_pipeline(make_baseline(cfg.random_state), split.spec, cfg.use_deviation_features)
    baseline.fit(split.X_train, split.y_train)
    baseline_eval = evaluate_pipeline(baseline, split.X_test, split.y_test, {"default_0.5": DEFAULT_THRESHOLD})

    op = test_eval["operating_points"]["recall_target_threshold"]
    if op["recall"] < cfg.recall_target:
        log.warning("Test recall %.3f is below the %.2f target chosen on training data "
                    "(only %d test failure events - expect high variance)",
                    op["recall"], cfg.recall_target, split.info["test_events"])

    # 7. persist -------------------------------------------------------------------------------
    timings["total_s"] = time.perf_counter() - started
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    try:
        feature_names_out = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    except Exception:
        feature_names_out = []

    metadata = {
        "model_key": best_key,
        "model_label": best.label,
        "model_version": cfg.model_version,
        "trained_at_utc": trained_at,
        "decision_threshold": threshold,
        "threshold_policy": {
            "method": "highest precision among out-of-fold training thresholds with recall >= target",
            "recall_target": cfg.recall_target,
            "oof_precision": oof_point["precision"],
            "oof_recall": oof_point["recall"],
            "default_threshold": DEFAULT_THRESHOLD,
        },
        "best_params": best.to_dict()["best_params"],
        "feature_schema": split.spec.to_dict(),
        "preprocessed_feature_names": feature_names_out,
        "target": config.TARGET,
        "target_mode": config.TARGET_MODE,
        "horizon_min": config.HORIZON_MIN,
        "random_state": cfg.random_state,
        "config": cfg.to_dict(),
        "library_versions": library_versions(),
        "data": {"source": source, **split.info},
        "cv": best.to_dict(),
        "timings_s": {k: round(v, 2) for k, v in timings.items()},
        "peak_memory_mb_main_process": _peak_memory_mb(),
    }

    metrics = {
        "model_key": best_key,
        "model_version": cfg.model_version,
        "trained_at_utc": trained_at,
        "primary_scoring": cfg.primary_scoring,
        "test": test_eval,
        "baseline_test_reference_only": {"model": BASELINE_KEY, **baseline_eval},
        "model_comparison_cv": {k: r.to_dict() for k, r in results.items()},
        "failed_models": failures,
        "split": split.info,
        "notes": [
            "Models were compared on cross-validation of the training period only; "
            "the test set was used once, for the selected model.",
            f"Test set contains {split.info['test_events']} failure event(s); metrics are high-variance.",
        ],
    }

    paths = save_artifact(pipeline, metadata, metrics, cfg.model_dir)

    return {"metadata": metadata, "metrics": metrics, "paths": paths, "results": results}


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------
def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _print_summary(summary: dict) -> None:
    md, mt = summary["metadata"], summary["metrics"]
    test = mt["test"]
    base = mt["baseline_test_reference_only"]
    print("\n" + "=" * 70)
    print(f"Selected model : {md['model_label']}   (best params: {md['best_params']})")
    print(f"Threshold      : {md['decision_threshold']:.4f} (recall target {md['threshold_policy']['recall_target']})")
    print(f"Train/Test rows: {md['data']['train_rows']} / {md['data']['test_rows']}  |  "
          f"test events: {md['data']['test_events']}  |  test base rate: {test['base_rate']:.4f}")
    print("\nCross-validation (train period):")
    for key, r in mt["model_comparison_cv"].items():
        print(f"  {r['label']:<24} {r['primary_scoring']}={r['best_cv_score']:.4f}  ({r['seconds']:.0f}s)")
    print("\nHeld-out test set:")
    print(f"  ROC-AUC {_fmt(test['roc_auc'])}   PR-AUC {_fmt(test['pr_auc'])}   "
          f"(baseline PR-AUC = base rate {_fmt(base['pr_auc'])})")
    for name, p in test["operating_points"].items():
        cm = p["confusion_matrix"]
        print(f"  [{name}] thr={p['threshold']:.3f} acc={p['accuracy']:.4f} prec={p['precision']:.4f} "
              f"rec={p['recall']:.4f} f1={p['f1']:.4f}  TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
    print(f"\nArtifact: {summary['paths']['artifact']}")
    print(f"Total time: {md['timings_s']['total_s']:.0f}s")
    print("=" * 70)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the pump failure scikit-learn pipeline.")
    p.add_argument("--data", type=Path, default=config.PROCESSED_CSV, help="Phase-01 processed CSV")
    p.add_argument("--model-dir", type=Path, default=config.ML_MODEL_DIR)
    p.add_argument("--models", nargs="+", default=list(config.ML_DEFAULT_MODELS), choices=available_models())
    p.add_argument("--cv-folds", type=int, default=config.ML_CV_FOLDS)
    p.add_argument("--n-iter", type=int, default=config.ML_SEARCH_N_ITER, help="random-search candidates")
    p.add_argument("--stride", type=int, default=config.ML_SEARCH_STRIDE,
                   help="use every N-th train row during the search (1 = all rows)")
    p.add_argument("--n-jobs", type=int, default=config.ML_SEARCH_N_JOBS)
    p.add_argument("--primary-scoring", default=config.ML_PRIMARY_SCORING, choices=list(make_scoring()))
    p.add_argument("--recall-target", type=float, default=config.ML_RECALL_TARGET)
    p.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    p.add_argument("--no-deviation-features", action="store_true",
                   help="train on the raw sensors only")
    p.add_argument("--build-data", action="store_true", help="run the Phase-01 ETL if the CSV is missing")
    p.add_argument("--log-file", type=Path, default=config.ML_LOG_DIR / "ml_training.log")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configure_logging(args.log_file)

    try:
        cfg = TrainConfig(
            data_path=args.data,
            model_dir=args.model_dir,
            models=args.models,
            cv_folds=args.cv_folds,
            n_iter=args.n_iter,
            search_stride=args.stride,
            n_jobs=args.n_jobs,
            primary_scoring=args.primary_scoring,
            recall_target=args.recall_target,
            random_state=args.seed,
            use_deviation_features=not args.no_deviation_features,
            build_data_if_missing=args.build_data,
        )
        summary = train_and_evaluate(cfg)
    except (FileNotFoundError, DataValidationError, ValueError) as exc:
        log.error("Training aborted: %s", exc)
        return 2
    except Exception:
        log.exception("Unexpected error during training")
        return 1

    _print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
