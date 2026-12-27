# Phase 02 — Prediction Input Guide

## 1. Overview

Phase 02 supports two prediction methods:

- **Manual Prediction:** Enter one sensor reading through the Streamlit dashboard.
- **CSV Prediction:** Upload a CSV file containing multiple sensor readings for batch prediction.

Both methods use the saved model pipeline. Prediction does not retrain the model or refit its preprocessing steps.

## 2. Required Input Features

The model requires the exact feature columns recorded in the saved model's metadata.

- Column names must match the saved feature schema.
- All required feature columns must be present.
- Feature order is aligned automatically by the prediction pipeline.
- Extra CSV columns are ignored by the model.
- `timestamp`, `machine_status` and `breakdown_flag` are not model input features.

The dashboard provides an **Expected model features** section showing the exact required names and their count.

## 3. Input Format

### Manual Prediction

1. Open the **Manual Prediction** page.
2. Review the expected model features.
3. Enter the sensor values in the input fields.
4. Optionally start with an example reading.
5. Set the alert threshold.
6. Select **Predict failure risk**.

### CSV Prediction

The CSV file must contain all required feature columns.

1. Open the **CSV Prediction** page.
2. Download the provided CSV template.
3. Add sensor readings using the required column names.
4. Upload the completed CSV.
5. Review missing or extra columns and input warnings.
6. Select **Run batch prediction**.

The dashboard also provides a downloadable CSV containing the predictions.

## 4. Input Validation and Missing Values

The prediction pipeline applies the following rules:

- Missing required columns produce a prediction input error.
- Non-numeric values in numeric feature columns are rejected.
- Empty values are treated as missing.
- The sentinel value `-999` is treated as missing.
- Infinite values are also treated as missing.
- Missing numeric values are imputed using medians learned during training.
- Extra columns are excluded from model input.

The fitted preprocessing is reused from the saved model. It is not learned again from prediction data.

**Important:** History-dependent cleaning operations, such as time interpolation and status-based outlier handling, are not applied to isolated prediction readings.

## 5. Prediction Output

The prediction system returns two main values:

| Output | Description |
|---|---|
| `failure_probability` | Estimated probability of a breakdown warning |
| `predicted_breakdown` | Binary prediction: `0` or `1` |

The binary result is determined by comparing the estimated probability with the selected decision threshold.

- `0` means the probability is below the threshold.
- `1` means the probability meets or exceeds the threshold.

## 6. Alert Threshold

The saved model includes a decision threshold selected during training.

Users can optionally override this threshold for prediction.

A lower threshold generally produces more alerts, while a higher threshold generally produces fewer alerts.

The threshold changes the binary prediction; it does not retrain the model or change the underlying probability estimate.

## 7. CSV Prediction Results

For batch prediction, the output contains:

- Original input columns
- `failure_probability`
- `predicted_breakdown`

The dashboard also displays the number of scored rows, flagged rows, highest probability, mean probability and selected threshold.

## 8. Important Limitations

- Predictions depend on the exact feature schema of the saved model.
- Missing values can be imputed, but invalid non-numeric values are rejected.
- A probability is a model estimate, not a guarantee of machine failure.
- The prediction horizon is based on the configured early-warning target.
- The system is an academic predictive-maintenance prototype, not a standalone safety-critical maintenance system.
