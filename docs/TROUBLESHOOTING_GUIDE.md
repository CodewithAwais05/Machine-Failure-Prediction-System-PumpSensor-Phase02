# Troubleshooting Guide

## 1. Dataset Errors
- **Processed CSV not found:** Run `python -m src.pipeline` first.
- **Missing required columns:** Check `timestamp`, `machine_status`, and `failure_within_24h`.
- **Invalid target or status:** Check target values (`0/1`) and valid status labels.
- **Only one target class:** Dataset must contain both healthy and failure examples.

## 2. Training Errors
- **Unknown model:** Use a model name supported by the training configuration.
- **Not enough failure events:** Check the chronological data and available failure events.
- **All model searches fail:** Review the training log for the underlying model error.

## 3. Prediction Errors
- **Model artifact not found:** Train a model first.
- **Missing feature columns:** Use the saved model's expected feature names.
- **Non-numeric values:** Correct invalid values in numeric sensor columns.
- **CSV not found:** Check the input file path.

## 4. API Errors
- **401:** Check the `X-API-Key` header.
- **503:** Configure `PUMPSENSOR_API_KEY`.
- **404:** Check the requested file or resource.
- **422:** Check the raw Parquet file for corruption.

## Useful Commands

```bash
python -m src.pipeline
python -m src.ml.train
python -m src.api
python -m src.ml.predict --csv readings.csv --out predictions.csv
```

**Note:** Review the error message and application logs before retrying. Do not delete or overwrite existing model or dataset files as a troubleshooting step.
