# Model Artifact Guide

## Overview

Phase 02 saves the trained scikit-learn pipeline and its supporting metadata and evaluation results in `outputs/models/`.

### 1. `pump_failure_pipeline.joblib`

The main model artifact contains:
- The fitted preprocessing and classification pipeline.
- Model artifact schema version.
- Training metadata.

The fitted preprocessing steps are reused during prediction; they are not fitted again.

### 2. `model_metadata.json`

A human-readable record of:
- Selected model and model version.
- Training timestamp.
- Required input feature schema.
- Saved decision threshold and threshold policy.
- Best hyperparameters.
- Target configuration and training data details.
- Library versions and training configuration.

### 3. `evaluation_metrics.json`

Stores evaluation and comparison information, including:
- Held-out test metrics and operating points.
- Baseline test reference.
- Cross-validation model comparison.
- Failed model searches.
- Data split information and evaluation notes.

The held-out test set is used once for the selected model's final evaluation, not for model selection.

## Loading the Model

The project loads the saved artifact through `PumpFailurePredictor.load()` or `load_artifact()`.

The loader validates the artifact structure, schema version, required metadata, fitted binary-classification pipeline, and feature schema.

A scikit-learn version mismatch is logged as a warning by default. Strict version checking can be enabled with `strict_versions=True`.

## Important Safety Note

Joblib artifacts use Python pickle serialization. Only load model files from trusted sources. Do not load unknown or untrusted `.joblib` files.

## Reproducibility

Keep the model artifact, metadata, metrics, training configuration, and recorded library versions together when archiving a training run. These files help identify the model and understand its evaluation results.
