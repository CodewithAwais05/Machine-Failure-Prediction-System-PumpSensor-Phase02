# Phase 02 — Professor Viva & Rubric Guide

This guide follows the scikit-learn rubric. Always read the current run's metrics JSON or dashboard results for exact row counts, class balance, best parameters and scores; those values can change when the training data or configuration changes.

## 1. Problem and data split (1 mark)

- Target: `breakdown_flag`, a binary classification target (0 = no early-warning failure window, 1 = failure within the configured horizon).
- The task is imbalanced classification. State the train/test positive counts and base rates from the saved split/test metrics.
- This project intentionally uses a chronological, failure-event-aware split rather than `train_test_split(stratify=...)`. Minute-level sensor rows are strongly time-correlated and adjacent observations can be near-duplicates. Random shuffling could put future or near-identical observations into training while earlier observations are in testing, overstating generalization.
- The held-out test period is defined by the final failure events. The training period precedes it.
- The seed (`random_state`) makes stochastic estimators and randomized hyperparameter search reproducible. The chronological split and expanding-window folds are deterministic by design; the CV helper retains the seed argument for a consistent interface.
- Baseline: the configured `DummyClassifier` baseline. Compare its test PR-AUC with the selected model's test PR-AUC. For an imbalanced target, a random/no-skill PR-AUC is approximately the positive-class base rate.

Useful source files: `src/ml/data.py`, `src/ml/settings.py`, `src/ml/models.py`.

## 2. Preprocessing in the Pipeline (1 mark)

The feature specification separates numeric and categorical columns and explicitly excludes the timestamp, machine status, target and target-derived/leaky columns. A `ColumnTransformer` applies the appropriate transformations to each feature type, and it is placed inside the estimator's scikit-learn `Pipeline`.

The key leakage protection is that imputers, scalers and encoders are fitted only on each training fold inside cross-validation. The validation fold is transformed using the parameters learned from its corresponding training fold. The final selected Pipeline is then fitted on the complete training period, never on the held-out test period.

Useful source files: `src/ml/data.py`, `src/ml/pipelines.py`.

## 3. Cross-validated search (1 mark)

The search module uses `GridSearchCV` or `RandomizedSearchCV` with expanding-window chronological folds grouped by failure episodes. The primary metric is configured in `TrainConfig`; the default is average precision (PR-AUC), which is more informative than accuracy for rare failures.

Pipeline parameters are prefixed by their step name, for example `classifier__C`, because scikit-learn addresses nested estimator parameters as `<pipeline-step>__<parameter>`.

For the total number of candidate-fold fits, use the saved search metadata:

```python
total_search_fits = sum(
    item["n_candidates"] * item["cv_folds"]
    for item in metrics["model_comparison_cv"].values()
)
```

The exact search spaces are in `src/ml/models.py`; the candidate count, fold count, best parameters and CV score are saved for each model in `evaluation_metrics.json` under `model_comparison_cv`.

Useful source files: `src/ml/models.py`, `src/ml/search.py`, `src/ml/train.py`.

## 4. Held-out test evaluation (1 mark)

Model selection uses training-period cross-validation only. After selection, the best Pipeline is refitted on all training rows and evaluated on the chronologically later test period. The test data is not used to choose hyperparameters or the decision threshold.

Explain the selected model's ROC-AUC and PR-AUC, then interpret the confusion matrix at the chosen operating threshold:

- TP: failure-window rows correctly flagged.
- FP: healthy rows incorrectly flagged (false alarms).
- FN: failure-window rows missed.
- TN: healthy rows correctly left unflagged.

A CV/test gap can indicate temporal distribution shift, limited failure-event count, overfitting, or variance from the small number of independent breakdown events. This dataset has very few failure episodes, so test metrics are inherently uncertain.

Useful source files: `src/ml/evaluate.py`, `src/ml/train.py`.

## 5. Saved model (1 mark)

The saved artifact is a complete fitted scikit-learn Pipeline plus metadata. The dashboard loads it through the persistence layer and uses the same preprocessing steps for manual and CSV predictions.

Demonstrate a fresh load from the artifact path, then call `PumpFailurePredictor.predict_reading(...)` or `predict_dataframe(...)` on one valid new sensor row. Explain that the random seed controls reproducibility of stochastic training/search components and that `requirements.txt` records the package dependencies needed to load the serialized estimator.

Useful source files: `src/ml/persist.py`, `src/ml/predict.py`, `src/ml/train.py`.

## Important viva explanation: why not random stratification?

This is a time-series predictive-maintenance problem, not an independent-and-identically-distributed tabular sample. The project keeps the latest failure events for testing and uses forward-only event-aware CV. That is more representative of the real deployment question: train on the past, predict the future. Do not replace it with a random stratified split merely to match a generic example if doing so would invalidate the temporal evaluation.

## Live demonstration checklist

1. Show the target, class balance and baseline from the current training run.
2. Trace the `ColumnTransformer` and Pipeline; identify leakage exclusions.
3. Show one model's search space, `step__param` syntax, candidate count, folds and total fits.
4. Explain the held-out test metrics and confusion matrix, including false alarms and missed failures.
5. Reload the saved Joblib Pipeline and predict one new sensor row.
