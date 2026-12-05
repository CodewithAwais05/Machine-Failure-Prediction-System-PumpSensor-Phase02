# 🏭 PumpSensor

### Predictive Maintenance & Machine Failure Prediction System

**Phase 02 · Data Engineering + Scikit-learn Machine Learning**

A leakage-safe pump failure prediction pipeline: ETL and EDA, time-based validation, model comparison, and a Streamlit inference app. This repository contains **Phase 01 and Phase 02**.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Phase](https://img.shields.io/badge/Phase-2%20of%203-6B1E33?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**[🚀 Open the live dashboard](https://machine-failure-prediction-system-pumpsensor-phase02.streamlit.app/)**

[![Dashboard](docs/screenshots/1.png)](docs/screenshots/1.png)

**Quick links:** [Overview](#-overview) · [Features](#-key-features) · [Dataset](#-dataset) · [Pipeline](#-how-the-pipeline-works) · [Machine Learning](#-machine-learning-phase-02) · [Getting Started](#-getting-started) · [Dashboard](#-dashboard-pages) · [Roadmap](#-roadmap) · [Author](#-author)

---

## 📌 Overview

**PumpSensor** turns raw industrial pump telemetry into validated, feature-engineered data, explores it with before/after analysis, and estimates the probability that the pump breaks within the next 24 hours.

The project is built in three progressive phases. **This repository covers Phase 01 and Phase 02.**

| Phase | Focus | Scope | Status |
| :---: | ----- | ----- | :----: |
| **01** | Data Engineering | ETL, validation, EDA, feature engineering, baseline model, dashboard | ✅ Included |
| **02** | Machine Learning | Scikit-learn model comparison, time-based validation, evaluation, persistence, inference | ✅ Included |
| **03** | Deep Learning | PyTorch (CNN, LSTM), KNN, model comparison | See the [Phase 03 repository](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03) |

---

## 🧭 Development Phases

### Phase 01 – ETL, EDA & Data Preprocessing

Builds the data engineering foundation: raw sensor telemetry becomes clean, validated, analysis-ready data.

- Automated ETL in one call (`run_pipeline`)
- Time-series-aware cleaning: dead sensors, sentinel codes, duplicate timestamps, status-aware outlier rules, gap imputation
- Strict row validation with a Pydantic v2 contract; failing rows are quarantined with the reason
- Healthy-baseline features: per-sensor z-scores, deviation scores, rolling statistics
- Before/after EDA and an interactive Streamlit dashboard

**Technologies:** Python, Pandas, NumPy, Matplotlib, Pydantic, Streamlit

### Phase 02 – Scikit-learn Machine Learning

Adds a proper modelling layer on top of the Phase 01 pipeline.

- Multiple classifiers trained and compared on the engineered features
- Time-based (leakage-safe) validation and cross-validated model selection
- Held-out evaluation with imbalance-aware metrics
- Decision threshold selection
- Model persistence with Joblib and reload for inference
- Failure-risk prediction inside the Streamlit app

**Technologies:** Python, Scikit-learn, Pandas, NumPy, Joblib, Streamlit

---

## ✨ Key Features

| Area | Highlights |
| ---- | ---------- |
| **Automated ETL** | Extract, clean, validate, engineer features, and load in one pipeline run |
| **Time-series-aware cleaning** | Dead-sensor removal, sentinel handling, duplicate timestamps, outlier fences computed on `NORMAL` rows only, gap imputation |
| **Strict validation** | Every row checked against a Pydantic v2 contract; failures are quarantined with the reason, never silently dropped |
| **Healthy-baseline features** | Z-scores, deviation scores, and rolling statistics that make 51 differently scaled sensors comparable |
| **Before/after EDA** | Missing values, distributions, boxplots, single-sensor and raw-versus-clean comparisons |
| **Model comparison** | Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting compared with cross-validation |
| **Leakage-safe evaluation** | Time-ordered splits with no shuffling; `machine_status` is never used as an input |
| **Model persistence** | Trained pipeline saved with Joblib and reloaded for inference |
| **Risk inference** | Edit sensor readings and get a colour-coded failure probability |
| **Persistence** | Processed CSV and SQLite database of the final dataset |

---

## 🛠️ Technology Stack

| Category | Technologies |
| -------- | ------------ |
| Language | Python 3.11+ |
| Data Processing | Pandas, NumPy |
| Validation | Pydantic v2 |
| Visualization | Matplotlib |
| Machine Learning | Scikit-learn (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting baseline) |
| Model Persistence | Joblib |
| Storage | CSV, SQLite |
| Dashboard | Streamlit |
| Testing | Pytest |
| Version Control | Git, GitHub (Git LFS for the large CSV) |

---

## 📊 Dataset

| Property | Details |
| -------- | ------- |
| **Source** | Kaggle: [Pump Sensor Data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) |
| **File** | `sensor.csv` (about 120 MB) |
| **Size** | 220,320 records, one reading per minute (April to August 2018), one industrial pump |
| **Columns** | `timestamp`, `sensor_00` … `sensor_51` (52 anonymous channels), `machine_status` |
| **Status values** | `NORMAL`, `RECOVERING`, `BROKEN` (only 7 `BROKEN` rows) |
| **Known issues** | `sensor_15` is completely empty; `sensor_50` is missing about a third of its values; scattered gaps elsewhere |

### Target variable

The file has no ready-made label, and 7 failures are far too few to train on directly. The pipeline creates `breakdown_flag`:

| Mode (`TARGET_MODE`) | Meaning |
| -------------------- | ------- |
| `early_warning` *(default)* | `1` if a `BROKEN` event occurs within the next `HORIZON_MIN` minutes (default 1440 = 24 h) |
| `abnormal_state` | `1` if the status is `BROKEN` or `RECOVERING` (easier: detects a state rather than predicting) |

With the default settings, **10,087 of 220,320 records (4.58 %)** fall inside a failure window. `machine_status` is **never** a model input because it defines the target.

---

## ⚙️ How the Pipeline Works

```text
sensor.csv ─► Extract ─► Clean ─► Validate (Pydantic) ─► Features ─► Load (CSV / SQLite)
                            │                │                │
                            ▼                ▼                ▼
                       cleaning report   quarantine table   EDA ─► ML training ─► Joblib model
```

1. **Extract** (`extract.py`): reads the CSV, drops the unnamed index column, checks that all 54 expected columns exist. Optionally injects demo noise into a *copy* of the data.
2. **Clean** (`clean.py`): drops dead sensors, exact duplicates, and duplicate timestamps; standardises `machine_status`; converts sentinel codes (`-999`) and infinities to missing; builds `breakdown_flag`; flags outliers with an IQR fence (Q3 + 8 × IQR) computed on `NORMAL` rows only; imputes gaps by interpolation (up to 30 min), then status median, then global median.
3. **Validate** (`schemas.py`): each row needs a valid timestamp, a known status, a 0/1 target, and 51 finite sensor values. Failures go to a quarantine table with the reason.
4. **Features** (`features.py`): per-sensor z-scores against `NORMAL` operation, mean and max absolute deviation, count of sensors beyond 3 SD, count of flat-lined sensors, and trailing 60-minute rolling statistics.
5. **Load** (`load.py`): writes `data/processed/clean_features.csv` and the SQLite table `pump_sensor_data`.
6. **Train** (`src/ml`): compares the candidate models and saves the selected pipeline with Joblib.

The final table has **220,320 rows × 111 columns**: timestamp, 51 sensors, status, target, 6 engineered features, and 51 z-scores.

---

## 🤖 Machine Learning (Phase 02)

### Models compared

| Model | Type | Role |
| ----- | ---- | ---- |
| **Logistic Regression** | Linear | Interpretable baseline |
| **Decision Tree** | Tree | Simple non-linear model |
| **Random Forest** | Ensemble (bagging) | Robust non-linear model |
| **Gradient Boosting** | Ensemble (boosting) | Strong tabular learner |

### Validation strategy

- **No shuffling:** splits respect time order to avoid leakage from future data.
- **Event-aware:** with only 7 failures, the test set is built from the last failure *events*, so it always contains failures.
- **Leakage guard:** `machine_status` is excluded; in early-warning mode, `RECOVERING` rows are left out of training and testing.
- **Cross-validation** is used for model selection, followed by a **held-out** evaluation.
- **Imbalance-aware metrics:** PR-AUC, recall, and precision matter more than accuracy here.

### Run training

```bash
python -m src.pipeline      # ETL + EDA, produces data/processed/clean_features.csv
python -m src.ml.train      # trains and compares models, saves the Joblib pipeline
```

Outputs: `outputs/models/pump_failure_pipeline.joblib` and `outputs/models/evaluation_metrics.json`.

> [!NOTE]
> The dataset has only seven failure events, so any held-out score rests on very few events. Treat the metrics as a rough indication, not a performance guarantee.

---

## 📁 Project Structure

```text
Machine-Failure-Prediction-System-PumpSensor-Phase02/
├── .streamlit/             # Streamlit configuration
├── Report/                 # Project report
├── docs/screenshots/       # Dashboard screenshots
├── data/
│   ├── raw/sensor.csv      # Kaggle pump dataset (tracked with Git LFS)
│   ├── processed/          # clean_features.csv (created on save)
│   └── maintenance.db      # SQLite database (created on save)
├── outputs/
│   ├── plots/              # EDA plots from `python -m src.pipeline`
│   └── models/             # Joblib model and evaluation metrics
├── src/
│   ├── config.py           # paths, columns, target mode, cleaning and feature settings
│   ├── extract.py          # CSV loading, optional kagglehub download, demo noise
│   ├── clean.py            # time-series cleaning and target construction
│   ├── schemas.py          # Pydantic v2 row contract and quarantine
│   ├── features.py         # z-scores, deviation and rolling features
│   ├── eda.py              # Matplotlib plots (light / dark themes)
│   ├── model.py            # HistGradientBoosting baseline and risk inference
│   ├── load.py             # CSV / SQLite persistence
│   ├── pipeline.py         # orchestrates the full ETL + EDA run
│   ├── theme.py            # CSS for the Streamlit dashboard
│   └── ml/                 # Phase 02 training and evaluation
├── tests/                  # Test suite
├── app.py                  # Streamlit dashboard entry point
├── pytest.ini              # Pytest configuration
├── requirements.txt        # Core dependencies
├── requirements-ml.txt     # Machine learning dependencies
├── PHASE02_STATUS.md       # Development status notes
├── PROJECT_PROGRESS.md     # Project progress log
├── LICENSE                 # MIT License
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11 or newer
- Git (and Git LFS if you clone the large dataset)

### 1. Clone the repository

```bash
git clone https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase02.git
cd Machine-Failure-Prediction-System-PumpSensor-Phase02
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

| Shell | Activation command |
| ----- | ------------------ |
| Windows (CMD / PowerShell) | `venv\Scripts\activate` |
| Git Bash | `source venv/Scripts/activate` |
| macOS / Linux | `source venv/bin/activate` |

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-ml.txt
```

### 4. Add the dataset

Download `sensor.csv` from [Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) and place it at:

```text
data/raw/sensor.csv
```

If the file is missing and `kagglehub` is installed, the app tries to download it once. This may need Kaggle credentials, so a manual download is the most reliable option.

> [!IMPORTANT]
> Keep any credentials (for example a Kaggle token) in a `.env` file and make sure `.env` is listed in `.gitignore`.

### 5. Launch the application

```bash
streamlit run app.py
```

The pipeline runs when the app starts. The first run takes about a minute for 220k rows; later interactions use the cached result. Use **Re-run pipeline** in the sidebar to force a fresh run.

### 6. Run the tests (optional)

```bash
pytest
```

---

## 🖥️ Dashboard Pages

| Page | What it shows |
| ---- | ------------- |
| **Dashboard** | KPI cards; sensor telemetry with rolling mean (latest samples, or ± N hours around any breakdown); failure-window records by status, month, week, weekday, hour; raw-vs-validated stream; sensors most correlated with failure |
| **Before vs After** | Missing values, distributions, boxplots, single-sensor comparison, summary table, counts of removed rows, duplicates, outliers, and imputed values |
| **Risk Inference** | Pick a historical reading (healthy baseline or 2 h before a failure), adjust the most relevant sensors, and get a colour-coded failure probability |
| **Data & Report** | Cleaning report (table, JSON, download), engineered-data preview, CSV sample download, save to CSV / SQLite, quarantined rows |

### Screenshots

**Dashboard**: KPI cards, telemetry with rolling mean, and failure-window breakdown.

[![Dashboard](docs/screenshots/1.png)](docs/screenshots/1.png)

**Signal conditioning and correlation**: raw versus validated stream and the sensors most linked to failure.

[![Signal conditioning](docs/screenshots/2.png)](docs/screenshots/2.png)

**Before vs After**: missing values and distributions.

| Missing values | Distributions |
| -------------- | ------------- |
| [![Missing values](docs/screenshots/3.png)](docs/screenshots/3.png) | [![Distributions](docs/screenshots/4.png)](docs/screenshots/4.png) |

**Risk Inference**: editable sensor readings and a colour-coded result.

[![Risk inference](docs/screenshots/9.png)](docs/screenshots/9.png)

**Data & Report**: cleaning report and engineered data preview.

[![Data and report](docs/screenshots/10.png)](docs/screenshots/10.png)

---

## 🔧 Configuration

All settings live in `src/config.py`.

| Setting | Default | Purpose |
| ------- | ------- | ------- |
| `RAW_CSV` | `data/raw/sensor.csv` | Location of the dataset |
| `TARGET_MODE` | `"early_warning"` | `"early_warning"` or `"abnormal_state"` |
| `HORIZON_MIN` | `1440` | Warning horizon in minutes (early-warning mode) |
| `DEAD_SENSORS` | `["sensor_15"]` | Sensors dropped during cleaning |
| `SENTINEL_VALUES` | `[-999.0]` | Codes treated as missing readings |
| `IQR_MULTIPLIER` | `8.0` | Width of the outlier fence |
| `INTERP_LIMIT_MIN` | `30` | Longest gap (minutes) that is interpolated |
| `ROLL_WINDOW` | `60` | Window for rolling features |
| `TEST_EVENT_FRACTION` | `0.3` | Share of failure events held out for testing |

> If you change `HORIZON_MIN` or `TARGET_MODE`, click **Re-run pipeline** in the sidebar.

---

## 🧩 Troubleshooting

| Problem | Fix |
| ------- | --- |
| `Dataset not found at ...` | Put `sensor.csv` in `data/raw/`, or install `kagglehub`. The message shows the exact expected path. |
| `ImportError: cannot import name ...` from `src.*` | An old file is still in `src/`. Replace all files in `src/`, delete `src/__pycache__`, and restart Streamlit. |
| `Sensors [...] contain no valid values` | A sensor is completely empty in your copy of the data. Add it to `DEAD_SENSORS` in `config.py`. |
| Very high outlier count | Check `outliers_replaced` on the Data & Report page and raise `IQR_MULTIPLIER`. |
| Slow first start | Expected: validation and feature engineering over 220k rows take about a minute. The result is cached afterwards. |

---

## 🗺️ Roadmap

- [x] **Phase 01:** ETL, validation, EDA, Streamlit dashboard, baseline risk model
- [x] **Phase 02:** Scikit-learn model comparison, time-based validation, evaluation, persistence, inference
- [ ] **Phase 03:** PyTorch deep learning (CNN, LSTM) and KNN, with model comparison → [Phase 03 repository](https://github.com/CodewithAwais05/Machine-Failure-Prediction-System-PumpSensor-Phase03)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Muhammad Awais Raza**
AI Engineering Student · Machine Learning & Deep Learning Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-CodewithAwais05-181717?style=flat-square&logo=github)](https://github.com/CodewithAwais05)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-codewithawais05-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/codewithawais05/)

---

## 🙏 Acknowledgements

- [Pump Sensor Data – Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pydantic Documentation](https://docs.pydantic.dev/)

---

*From Raw Industrial Data to Intelligent Predictive Maintenance* · © 2026 Muhammad Awais Raza
