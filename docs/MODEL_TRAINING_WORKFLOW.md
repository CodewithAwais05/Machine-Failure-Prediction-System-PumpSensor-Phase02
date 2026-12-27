# Model Training Workflow

## Overview
Phase 02 uses a Scikit-learn pipeline to train, tune, compare and evaluate machine-failure prediction models.

## Training Workflow

1. **Load Data** — Load and validate the processed sensor dataset.
2. **Prepare Features** — Exclude timestamp, target and leakage-prone columns.
3. **Split Data** — Create chronological, failure-event-based training and test partitions.
4. **Cross-Validation** — Use expanding-window chronological folds on training data.
5. **Hyperparameter Search** — Tune the configured classifiers using Grid Search or Randomized Search.
6. **Model Selection** — Select the best model using mean cross-validation PR-AUC.
7. **Threshold Selection** — Choose a decision threshold from out-of-fold training predictions to meet the configured recall target.
8. **Final Training** — Refit the selected pipeline on all training rows.
9. **Test Evaluation** — Evaluate the selected model once on the held-out test data.
10. **Save Artifacts** — Save the fitted pipeline, metadata and evaluation metrics.

## Default Configuration

- Models: Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
- Cross-validation folds: 3.
- Search iterations: 8 for randomized searches.
- Search stride: 5.
- Primary scoring: Average Precision (PR-AUC).
- Recall target: 0.90.
- Random state: 42.

## Preprocessing

The Scikit-learn pipeline handles:
- Median imputation and scaling for numeric features.
- Optional deviation-feature engineering for sensor inputs.
- Most-frequent imputation and one-hot encoding for categorical features.

Preprocessing is fitted inside each training fold to help prevent validation leakage.

## Run Training

```bash
python -m src.ml.train
```

View available command-line options:

```bash
python -m src.ml.train --help
```

## Saved Outputs

The default model output directory is `outputs/models/`:

- `pump_failure_pipeline.joblib` — fitted pipeline and metadata.
- `model_metadata.json` — model configuration and feature information.
- `evaluation_metrics.json` — evaluation results and model comparison details.

## Important Notes

- The held-out test set is not used for hyperparameter tuning or threshold selection.
- The baseline model is evaluated as a reference.
- Training can stop if the dataset does not contain enough failure events for the required split and cross-validation.
- Results may vary because failure events are rare.

## Source Files

Core implementation is maintained in `src/ml/`, particularly `train.py`, `data.py`, `search.py`, `models.py`, `pipelines.py`, `evaluate.py` and `persist.py`.
