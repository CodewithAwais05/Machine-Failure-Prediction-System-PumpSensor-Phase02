<div align="center">

# PumpSensor — Predictive Maintenance & Machine Failure Prediction

**Phase 02 · Scikit-learn Machine Learning · Model Selection · Failure-Risk Prediction**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/API-Flask-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

[**Open Phase-02 Live Dashboard**](https://machine-failure-prediction-system-pumpsensor-phase02.streamlit.app/) · [Phase-01 Repository](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor) · [Phase-03 Repository](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03)

</div>

## Table of contents

- [Overview](#overview)
- [Phase 02 objectives](#phase-02-objectives)
- [Dataset and prediction target](#dataset-and-prediction-target)
- [Machine-learning workflow](#machine-learning-workflow)
- [Models](#models)
- [Validation and evaluation](#validation-and-evaluation)
- [Application features](#application-features)
- [Application screenshots](#application-screenshots)
- [Technology stack](#technology-stack)
- [Automated quality checks](#automated-quality-checks)
- [Repository structure](#repository-structure)
- [Documentation](#documentation)
- [Getting started](#getting-started)
- [Training and prediction commands](#training-and-prediction-commands)
- [API configuration reference](#api-configuration-reference)
- [Model artifacts and reproducibility](#model-artifacts-and-reproducibility)
- [Project roadmap](#project-roadmap)
- [Limitations](#limitations)
- [Author and academic context](#author-and-academic-context)

## Overview

PumpSensor is an industrial predictive-maintenance project that uses pump sensor telemetry to estimate the risk of an upcoming machine breakdown. **This repository covers Phase 02: supervised machine learning with Scikit-learn**, building on the processed sensor data and data-engineering foundation established in Phase 01.

The application brings the data and model workflow together through a Streamlit dashboard, with a Flask API and Parquet-based data access. Its evaluation approach accounts for chronological sensor readings and the highly imbalanced breakdown target.

## Phase 02 objectives

- Prepare sensor data for supervised learning.
- Construct an early-warning target for an upcoming breakdown.
- Prevent target leakage by excluding post-event and target-derived information from model inputs.
- Split data chronologically and by failure events.
- Train, tune and compare multiple Scikit-learn classifiers.
- Select models using cross-validation rather than the held-out test set.
- Choose an operating threshold from out-of-fold training predictions.
- Evaluate the selected model on held-out future data.
- Persist the trained pipeline and its metadata for repeatable inference.
- Provide manual and CSV-based prediction workflows.

## Dataset and prediction target

The project uses the [Pump Sensor Data dataset](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) from Kaggle.

| Property | Description |
|---|---|
| Observations | Approximately 220,320 raw records |
| Sensor channels | `sensor_00` to `sensor_51` |
| Timestamp | Time-ordered sensor readings |
| Machine status | `NORMAL`, `RECOVERING`, `BROKEN` |
| Main challenge | Rare breakdown events and substantial class imbalance |

### Early-warning objective

The supervised target is `breakdown_flag`. Under the configured early-warning mode, a positive label indicates that a breakdown occurs within the configured future horizon (24 hours by default). The target is intended to support proactive maintenance rather than simply classify the current machine status.

The data preparation workflow excludes fields that would reveal the target or introduce future information into the model. The timestamp and machine-status fields are not treated as ordinary predictive sensor features.

## Machine-learning workflow

```text
Processed chronological sensor data
              |
              v
Target construction + feature validation
              |
              v
Leakage-aware feature selection
              |
              v
Chronological, event-based train / test split
              |
              v
Cross-validated hyperparameter search
              |
              v
Model selection using mean CV PR-AUC
              |
              v
Out-of-fold training probabilities
              |
              v
Decision-threshold selection
              |
              v
Refit on training data
              |
              v
One-time held-out chronological test evaluation
              |
              v
Save model pipeline + metadata + metrics
              |
              v
Streamlit prediction and reporting
```

## Models

The training workflow supports multiple classifiers, including:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

A baseline model is also evaluated for comparison. Model configurations are maintained in the source code and adjusted through the training configuration.

## Validation and evaluation

Random row-level splitting can produce misleading results for time-dependent machine data. This project therefore uses chronological, event-aware splitting so that future observations are kept out of the training period.

The training process follows these safeguards:

1. Prepare the training and held-out test partitions chronologically.
2. Perform hyperparameter search and cross-validation using training data only.
3. Select the model using mean cross-validation PR-AUC, with recall as a tie-break.
4. Estimate the decision threshold from out-of-fold training predictions.
5. Refit the selected pipeline on the training partition.
6. Evaluate against the held-out test partition once.

Metrics include:

| Metric | Why it matters |
|---|---|
| PR-AUC | Particularly informative for a rare positive class |
| ROC-AUC | Measures ranking discrimination |
| Precision | How many predicted warnings are positive |
| Recall | How many actual breakdown warnings are detected |
| F1-score | Harmonic balance of precision and recall |
| Confusion matrix | Shows false alarms and missed warnings |

A high-recall threshold may generate many alerts. Threshold selection is therefore an operational trade-off, not a guarantee that every alert represents an imminent failure.

## Application features

The Streamlit dashboard brings the data and modelling workflow together with pages for:

- **Run Pipeline** — retrieve and prepare sensor data.
- **Train / Compare Models** — configure training, compare classifiers and save the selected model.
- **Deep Learning / Phase-03** — access the separate Phase-03 workflow integrated into the application interface.
- **Run History** — inspect previous pipeline and training runs.
- **Manual Prediction** — enter sensor measurements using readable feature labels.
- **CSV Prediction** — score multiple records from an uploaded CSV.
- **Model Health / Reports** — inspect data-source health, saved-model information and evaluation reports.

The Flask API provides authenticated access to the Parquet data layer. The client supports API health checks, file listing and time-range data retrieval.

## Application screenshots

The following screenshots provide a visual reference for the Phase 02 application.

<details>
<summary>View application screenshots</summary>

![Application screenshot 1](docs/screenshots/1.png)
![Application screenshot 2](docs/screenshots/2.png)
![Application screenshot 3](docs/screenshots/3.png)
![Application screenshot 4](docs/screenshots/4.png)
![Application screenshot 5](docs/screenshots/5.png)
![Application screenshot 6](docs/screenshots/6.png)
![Application screenshot 7](docs/screenshots/7.png)
![Application screenshot 8](docs/screenshots/8.png)
![Application screenshot 9](docs/screenshots/9.png)
![Application screenshot 10](docs/screenshots/10.png)

</details>

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Data manipulation | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model persistence | Joblib |
| API | Flask |
| Data storage | Parquet, PyArrow |
| Configuration | python-dotenv |
| Visualization | Matplotlib, Altair |
| Dashboard | Streamlit |
| Testing | Pytest |

## Automated quality checks

GitHub Actions runs the Phase 02 quality workflow when changes are pushed to `main` or a pull request targets `main`.

The current workflow uses Python 3.12 and runs a compile check across the application, source modules and test files:

```bash
python -m compileall -q app.py src tests
```

A successful workflow confirms that these Python files compile without syntax errors. This check does not execute the test suite or validate runtime behavior.

You can review workflow runs in the repository's [Actions tab](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase02/actions).

## Repository structure

The main project files are organized as follows:

| Path | Purpose |
|---|---|
| `app.py` | Streamlit application entry point |
| `src/ml/` | Machine-learning data preparation, pipelines, training, evaluation and prediction modules |
| `src/api.py` | Flask API |
| `src/api_client.py` | Client for communicating with the API |
| `src/parquet_store.py` | Parquet data access utilities |
| `data/` | Raw and processed sensor data files |
| `docs/` | Project and integration documentation |
| `docs/screenshots/` | Application screenshots |
| `tests/` | Automated tests |
| `.github/workflows/` | GitHub Actions quality workflow |
| `Report/` | Academic project report |

## Documentation

Detailed project documentation is available in the [`docs/`](docs/) directory.

| Guide | Description |
|---|---|
| [Model Training Workflow](docs/MODEL_TRAINING_WORKFLOW.md) | Training and model selection process |
| [Model Artifact Guide](docs/MODEL_ARTIFACT_GUIDE.md) | Saved model artifacts and metadata |
| [Prediction Input Guide](docs/PREDICTION_INPUT_GUIDE.md) | Input requirements for predictions |
| [API Usage Examples](docs/API_USAGE_EXAMPLES.md) | API endpoints and request examples |
| [Neural UI Integration](docs/NEURAL_UI_INTEGRATION.md) | Neural network interface integration |
| [Professor Viva Guide](docs/PROFESSOR_VIVA_GUIDE.md) | Project viva preparation |
| [Troubleshooting Guide](docs/TROUBLESHOOTING_GUIDE.md) | Common issues and solutions |

## Getting started

### Requirements

- Python version supported by the repository's deployment runtime
- Git
- Access to the configured API and Parquet data source

### Installation

```bash
git clone https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase02.git
cd Machine-Failure-Prediction-System-PumpSensor-Phase02

python -m venv .venv
```

Activate the environment:

**Windows**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Configure secrets

Create a local `.env` file and configure the API connection:

```env
PUMPSENSOR_API_KEY=replace_with_your_own_secret
PUMPSENSOR_API_URL=http://127.0.0.1:5000
```

The application also reads supported configuration values from Streamlit Secrets when deployed. Never commit real API keys or credentials to the repository. Configure the deployed API URL and matching key in the Streamlit app's Secrets settings.

### Run the application

```bash
streamlit run app.py
```

The application can start its local Flask API when running in a supported local setup. For deployment, ensure the API endpoint is publicly reachable and configured correctly.

## Training and prediction commands

Run these commands manually from the repository root after installing the project dependencies.

### Train the model

```bash
python -m src.ml.train
```

To view available training options without starting training:

```bash
python -m src.ml.train --help
```

**Note:** Running the training command starts model training and may update saved model artifacts in `outputs/models/`. The `--help` command only displays command-line options.

### Generate predictions from a CSV

```bash
python -m src.ml.predict --csv readings.csv --out predictions.csv
```

Replace `readings.csv` with your input CSV path. It must contain all feature columns required by the saved model. This command loads the existing model; it does not retrain it. The output CSV includes the input columns plus `failure_probability` and `predicted_breakdown`.

To override the binary decision threshold:

```bash
python -m src.ml.predict --csv readings.csv --out predictions.csv --threshold 0.5
```

The threshold changes the binary prediction cutoff, not the model or its probability estimate. A lower threshold generally produces more alerts; a higher threshold generally produces fewer.

See the [Model Training Workflow](docs/MODEL_TRAINING_WORKFLOW.md) and [Prediction Input Guide](docs/PREDICTION_INPUT_GUIDE.md) for details.

## API configuration reference

The Phase 02 API client reads these settings from environment variables. For local development, place them in the project-root `.env` file; for a deployed Streamlit app, configure the corresponding values in Streamlit Secrets.

| Variable | Required | Default / purpose |
|---|---|---|
| `PUMPSENSOR_API_KEY` | Yes, for authenticated data endpoints | Shared secret sent in the `X-API-Key` request header |
| `PUMPSENSOR_API_URL` | No | API base URL; defaults to `http://127.0.0.1:5000` |

**Connection notes**

- The public health endpoint is `/api/health` and does not require an API key.
- Data and file endpoints require a valid `X-API-Key` header.
- When the configured URL points to localhost, the application can start its Flask API in the same process if it is not already running.
- A remote API must already be running and reachable; the Streamlit application checks it but does not start it.
- Keep the API key private. Do not commit real credentials or paste them into issue reports.

## Model artifacts and reproducibility

The training workflow saves the selected fitted pipeline together with metadata and evaluation metrics. Metadata records information such as the selected model, training configuration, feature schema, threshold policy, data split details and library versions. This supports consistent model loading and inference.

## Project roadmap

| Phase | Focus | Repository |
|---|---|---|
| **01** | API extraction, ETL, validation, preprocessing and EDA | [Phase 01](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor) |
| **02 — This repository** | Scikit-learn model training, evaluation and prediction | Current repository |
| **03** | Advanced ML, PyTorch neural networks and MLflow | [Phase 03](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03) |

## Limitations

- Breakdown examples are rare, so reported metrics can vary with the limited number of failure events.
- A probability score is a model estimate, not a certainty that a breakdown will occur.
- Precision, recall and alert volume depend on the chosen decision threshold.
- Reliable predictions require input data with the expected feature schema and a functioning data source.
- The system is an academic predictive-maintenance prototype and should not be used as the sole basis for safety-critical maintenance decisions.

## Author and academic context

Developed as part of an Artificial Intelligence academic project by **Team NEXORA**.

**Project:** PumpSensor — Predictive Maintenance and Machine Failure Prediction System.
