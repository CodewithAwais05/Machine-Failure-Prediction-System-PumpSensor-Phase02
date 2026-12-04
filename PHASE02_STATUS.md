# PumpSensor — Phase 02 Development Status

## Current development stage
Scikit-learn ML backend implemented and successfully executed locally.

## Environment
- Windows 11
- Python 3.12 virtual environment
- Scikit-learn
- Pandas
- NumPy
- Joblib

## Successfully executed commands
```bash
python -m src.pipeline
python -m src.ml.train
```

## Existing outputs
- Processed dataset: `data/processed/clean_features.csv`
- Trained model: `outputs/models/pump_failure_pipeline.joblib`
- Expected evaluation artifact: `outputs/models/evaluation_metrics.json`

## Models evaluated
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

## Current selected model
Logistic Regression.

## Important evaluation results
- Cross-validation average precision: 0.0833
- Held-out ROC-AUC: 0.8177
- Held-out PR-AUC: 0.0978
- Baseline PR-AUC: 0.0358
- Selected threshold: approximately 0.000
- Test recall at selected threshold: 1.0
- Test precision at selected threshold: 0.0358

## Known issue
The selected threshold predicts practically all test records as failures. Threshold selection and event-level evaluation require investigation.

The dataset has only seven reported failure events:
- Five in training.
- Two in testing.

## Next development task
Investigate threshold selection, precision-recall trade-offs, temporal splitting, event-level evaluation, and feature leakage.

## Development restrictions
- No UI redesign until ML backend validation is complete.
- No PyTorch or MLflow yet.
- No GitHub push.
- Do not change the existing GitHub remote.
- Preserve Phase 01 functionality.

## Next planned stages
1. Fix and validate threshold selection.
2. Implement manual sensor predictions.
3. Implement CSV batch predictions.
4. Integrate ML into Streamlit.
5. Add monitoring and training history.
6. Complete testing and documentation.
7. Create a new GitHub repository for Phase 02.
