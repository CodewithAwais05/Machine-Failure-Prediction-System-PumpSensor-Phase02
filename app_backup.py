"""PumpSensor | Phase 01 + Phase 02 Streamlit application.

Run from the project root:
    python -m streamlit run app.py

Phase 01: ETL, cleaning, EDA and reporting.
Phase 02: scikit-learn training, single-reading prediction, CSV batch prediction,
          evaluation and local model-artifact monitoring.

The app deliberately does not claim that external sensor APIs or FastAPI are
connected. Those integrations should be added only when their real endpoints
and credentials are configured.
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Must be the first Streamlit command.
st.set_page_config(
    page_title="PumpSensor | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()
for _key in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        if not os.environ.get(_key) and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
    except Exception:
        pass

from src import eda, theme  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_PLOT_SENSORS,
    HORIZON_MIN,
    ML_ARTIFACT_NAME,
    ML_LOG_DIR,
    ML_METADATA_NAME,
    ML_METRICS_NAME,
    ML_MODEL_DIR,
    PROCESSED_CSV,
    SENSOR_COLS,
    SENSOR_LABELS,
    STATUS_COL,
    TARGET,
    TIME_COL,
)
from src.extract import ensure_dataset  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.ml.errors import ModelArtifactError, PredictionInputError  # noqa: E402
from src.ml.models import available_models  # noqa: E402
from src.ml.persist import load_artifact  # noqa: E402
from src.ml.predict import (  # noqa: E402
    PREDICTION_COL,
    PROBABILITY_COL,
    PumpFailurePredictor,
)
from src.ml.settings import TrainConfig  # noqa: E402
from src.ml.train import train_and_evaluate  # noqa: E402


APP_TITLE = "PumpSensor Predictive Maintenance"
HORIZON_H = HORIZON_MIN // 60
LOG = logging.getLogger("pumpsensor.streamlit")


# -----------------------------------------------------------------------------
# Shared helpers and cached resources
# -----------------------------------------------------------------------------
def sensor_label(column: str) -> str:
    return SENSOR_LABELS.get(column, column)


def show_chart(fig, name: str) -> None:
    """Render a Matplotlib figure and release it after use."""
    if fig is None:
        st.info("No chart is available for this selection.")
        return
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    payload = buffer.getvalue()
    st.image(payload, use_container_width=True)
    st.download_button(
        "Download chart (PNG)", payload, f"{name}.png", "image/png",
        key=f"download_chart_{name}",
    )


@st.cache_resource(show_spinner=False, max_entries=1)
def get_phase01_result(inject_noise: bool, noise_level: float) -> dict:
    """Run Phase 01 and persist clean ETL output for Phase 02 training.

    Dirty-data injection is a demonstration only; it must never overwrite the
    clean training dataset used by the machine-learning workflow.
    """
    source_path = ensure_dataset()
    result = run_pipeline(
        source=str(source_path),
        save=False,
        inject_noise=inject_noise,
        noise_level=noise_level,
        make_figs=False,
    )

    final = result.get("final")
    if not inject_noise and isinstance(final, pd.DataFrame) and not final.empty:
        PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(PROCESSED_CSV, index=False)

    return result


@st.cache_resource(show_spinner=False)
def get_predictor(artifact_path: str, artifact_mtime: float) -> PumpFailurePredictor:
    # mtime is part of the cache key so a newly trained model is reloaded.
    return PumpFailurePredictor.load(Path(artifact_path))


def model_paths() -> dict[str, Path]:
    return {
        "artifact": ML_MODEL_DIR / ML_ARTIFACT_NAME,
        "metadata": ML_MODEL_DIR / ML_METADATA_NAME,
        "metrics": ML_MODEL_DIR / ML_METRICS_NAME,
    }


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return {}


def get_model_bundle() -> tuple[PumpFailurePredictor, dict, dict]:
    paths = model_paths()
    artifact = paths["artifact"]
    if not artifact.exists():
        raise ModelArtifactError(
            f"No Phase 02 model artifact was found at `{artifact}`. Open Train Model and train a model first."
        )
    predictor = get_predictor(str(artifact), artifact.stat().st_mtime)
    metadata = read_json(paths["metadata"])
    metrics = read_json(paths["metrics"])
    # The artifact is authoritative if its neighbouring JSON metadata is absent.
    if not metadata:
        metadata = load_artifact(artifact).metadata
    return predictor, metadata, metrics


def safe_float(value: Any, fallback: float = 0.0) -> float:
    try:
        value = float(value)
        return value if np.isfinite(value) else fallback
    except (TypeError, ValueError):
        return fallback


def load_manual_defaults(columns: list[str]) -> dict[str, float]:
    """Use one existing processed row as a sensible starting point, if present."""
    if PROCESSED_CSV.exists():
        try:
            sample = pd.read_csv(PROCESSED_CSV, usecols=lambda c: c in columns, nrows=1)
            if not sample.empty:
                return {c: safe_float(sample.iloc[0].get(c), 0.0) for c in columns}
        except Exception:
            pass
    return {c: 0.0 for c in columns}


def render_kpis(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        col.metric(label, value, help_text)


def render_threshold_note(saved_threshold: float) -> None:
    if saved_threshold < 1e-6:
        st.warning(
            "The saved recall-target threshold is extremely close to zero. On the held-out test set, "
            "that operating point flagged every row as a breakdown. Do not treat it as a useful "
            "production threshold. You can choose a different threshold below, but validate that "
            "choice on new labelled data before operational use."
        )


# -----------------------------------------------------------------------------
# Theme and simple two-workflow navigation
# -----------------------------------------------------------------------------
current_theme = theme.resolve(st.session_state.get("theme_name", theme.DEFAULT_THEME))
eda.set_theme(current_theme)
theme.inject(current_theme)

if "workflow" not in st.session_state:
    st.session_state["workflow"] = "home"

with st.sidebar:
    theme.sidebar_brand(APP_TITLE, status="Phase 01 + Phase 02")
    st.markdown("### Navigation")
    if st.button("⌂  Home", use_container_width=True, key="go_home"):
        st.session_state["workflow"] = "home"
        st.rerun()
    st.divider()
    st.markdown("### Appearance")
    st.selectbox(
        "Theme",
        theme.THEME_ORDER,
        index=theme.THEME_ORDER.index(current_theme),
        format_func=theme.LABELS.get,
        key="theme_name",
        label_visibility="collapsed",
    )
    theme.swatches(current_theme)
    st.divider()
    st.markdown("### Project status")
    st.caption("Phase 01 · ETL + EDA")
    st.caption("Phase 02 · Model training + prediction")
    st.caption("External APIs / FastAPI · Not configured")


# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
def page_overview() -> None:
    paths = model_paths()
    artifact_exists = paths["artifact"].exists()
    processed_exists = PROCESSED_CSV.exists()
    metadata = read_json(paths["metadata"]) if artifact_exists else {}
    metrics = read_json(paths["metrics"]) if artifact_exists else {}
    test = metrics.get("test", {})

    theme.banner(
        APP_TITLE,
        "PHASE 01 + PHASE 02",
        subtitle="Industrial sensor data preparation, failure-risk modelling and batch inference",
    )
    render_kpis([
        ("Processed dataset", "Available" if processed_exists else "Not found", str(PROCESSED_CSV.name)),
        ("Phase 02 model", "Ready" if artifact_exists else "Not trained", ML_ARTIFACT_NAME),
        ("Model version", str(metadata.get("model_version", "—")), "Saved artifact metadata"),
        ("Test PR-AUC", f"{safe_float(test.get('pr_auc'), float('nan')):.4f}" if test.get("pr_auc") is not None else "—", "Held-out test period"),
    ])

    st.subheader("System workflow")
    st.markdown(
        "**Historical sensor CSV** → **Phase 01 ETL / validation / features** → "
        "**Phase 02 leakage-safe training** → **saved scikit-learn Pipeline** → "
        "**manual or CSV predictions**"
    )
    st.info(
        "The current Phase 02 model is a supervised binary classifier. It estimates the probability "
        f"of a breakdown in the next {HORIZON_H} hours using the sensor features in the training schema."
    )

    if artifact_exists:
        threshold = safe_float(metadata.get("decision_threshold"), 0.5)
        st.write(f"**Selected model:** {metadata.get('model_label', metadata.get('model_key', 'Unknown'))}")
        st.write(f"**Trained at (UTC):** {metadata.get('trained_at_utc', 'Unknown')}")
        st.write(f"**Saved decision threshold:** `{threshold:.6g}`")
        render_threshold_note(threshold)
    else:
        st.warning("No Phase 02 model has been trained yet. Open **Phase 02 · Train Model**.")

    st.subheader("Important project boundary")
    st.markdown(
        "The current code includes the local CSV-based ETL and ML pipeline. This app does not "
        "pretend that ThingSpeak, other external sensor providers, or a custom FastAPI server are "
        "connected. Those integrations need real endpoint configuration and health checks before "
        "they can be reported as healthy or used as prediction sources."
    )


# -----------------------------------------------------------------------------
# Phase 01 pages (existing ETL/EDA functions are reused)
# -----------------------------------------------------------------------------
def get_phase01_data() -> dict | None:
    inject = st.session_state.get("inject_dirty", False)
    level = st.session_state.get("noise_level", 1.0)
    try:
        with st.spinner("Running Phase 01 extract → clean → validate → feature engineering…"):
            return get_phase01_result(bool(inject), float(level))
    except Exception as exc:
        st.error(f"Phase 01 pipeline failed: {exc}")
        st.exception(exc)
        return None


def page_phase01_eda() -> None:
    st.title("Phase 01 · ETL & Exploratory Data Analysis")
    with st.expander("Cleaning demonstration settings", expanded=False):
        st.toggle(
            "Simulate dirty data", value=False, key="inject_dirty",
            help="Demo only: injects controlled corruption into a copy of the raw data.",
        )
        st.slider("Noise intensity", 0.5, 3.0, 1.0, 0.1, key="noise_level")
        if st.button("Clear cached Phase 01 result"):
            get_phase01_result.clear()
            st.rerun()

    res = get_phase01_data()
    if res is None:
        return
    final, clean, raw, report = res["final"], res["clean"], res["raw"], res["report"]
    events = list(final.loc[final[STATUS_COL] == "BROKEN", TIME_COL])

    theme.kpi_row([
        ("Records loaded", f"{len(final):,}", f"{len(raw):,} raw rows"),
        ("Quarantined", f"{int(report.get('pydantic_rejected_rows', 0)):,}", "schema validation"),
        ("Failure-window rate", f"{final[TARGET].mean() * 100:.2f}%", f"{int(final[TARGET].sum()):,} flagged"),
        ("Breakdown events", f"{len(events)}", "BROKEN status rows"),
        ("Active sensors", f"{len(SENSOR_COLS)}", "sensor columns"),
    ])

    left, right = st.columns(2)
    with left:
        theme.title("Sensor telemetry trend")
        sensor = st.selectbox("Sensor", SENSOR_COLS, index=SENSOR_COLS.index("sensor_22") if "sensor_22" in SENSOR_COLS else 0, format_func=sensor_label, key="p1_tel_sensor")
        window = st.slider("Rolling window (minutes)", 1, 240, 30, key="p1_window")
        n = st.slider("Samples", 100, 20000, 3000, 100, key="p1_samples")
        show_chart(eda.plot_telemetry(final, sensor, window=window, n=n), "phase01_telemetry")
    with right:
        theme.title("Breakdown analysis")
        by = st.selectbox("Group by", [STATUS_COL, "month", "week", "weekday", "hour"], key="p1_breakdown_by")
        show_chart(eda.plot_failure_breakdown(final, by), "phase01_breakdown")

    left, right = st.columns(2)
    with left:
        theme.title("Raw vs validated sensor stream")
        n2 = st.slider("Stream samples", 50, 5000, 1000, 50, key="p1_stream_samples")
        start_max = max(len(clean) - n2, 0)
        start = st.slider("Window start row", 0, start_max, 0, max(1, start_max // 200), key="p1_stream_start")
        show_chart(eda.plot_stream_before_after(raw, clean, sensor, start=start, n=n2), "phase01_stream")
    with right:
        theme.title("Correlation of selected features")
        cols = list(res.get("top_sensors", [])) + ["deviation_mean_abs", TARGET]
        cols = [c for c in cols if c in final.columns]
        if len(cols) >= 2:
            show_chart(eda.plot_correlation(final, "Sensor / failure correlation", cols), "phase01_correlation")


def page_phase01_before_after() -> None:
    st.title("Phase 01 · Before vs After Cleaning")
    res = get_phase01_data()
    if res is None:
        return
    raw, clean, report = res["raw"], res["clean"], res["report"]
    impossible = int(report.get("total_impossible_values", 0))
    outliers = int(report.get("total_outliers_replaced", 0))
    duplicates = int(report.get("duplicates_removed", 0)) + int(report.get("duplicate_timestamps_removed", 0))
    theme.kpi_row([
        ("Rows in", f"{int(report.get('rows_in', len(raw))):,}", "raw"),
        ("Rows out", f"{int(report.get('rows_out', len(clean))):,}", "cleaned"),
        ("Duplicates", f"{duplicates:,}", "removed"),
        ("Invalid / outliers", f"{impossible + outliers:,}", "sentinels + spikes"),
        ("Missing imputed", f"{int(report.get('missing_before_imputation', 0)):,}", "before cleaning"),
    ])
    tab = st.radio(
        "Analysis", ["Missing values", "Distributions", "Boxplots", "Single sensor", "Sensor stream", "Summary table"],
        horizontal=True, key="p1_ba_tab",
    )
    if tab == "Missing values":
        show_chart(eda.plot_missing_before_after(raw, clean), "phase01_missing_before_after")
    elif tab == "Distributions":
        cols = st.multiselect("Sensors", SENSOR_COLS, default=[c for c in DEFAULT_PLOT_SENSORS if c in SENSOR_COLS], format_func=sensor_label, key="p1_dist_cols")
        if cols:
            show_chart(eda.plot_distributions_before_after(raw, clean, cols, log=True), "phase01_distributions")
        else:
            st.info("Select at least one sensor.")
    elif tab == "Boxplots":
        cols = st.multiselect("Sensors", SENSOR_COLS, default=[c for c in DEFAULT_PLOT_SENSORS if c in SENSOR_COLS], format_func=sensor_label, key="p1_box_cols")
        if cols:
            show_chart(eda.plot_boxplots_before_after(raw, clean, cols, zoom=True), "phase01_boxplots")
        else:
            st.info("Select at least one sensor.")
    elif tab == "Single sensor":
        sensor = st.selectbox("Sensor", SENSOR_COLS, format_func=sensor_label, key="p1_single_sensor")
        show_chart(eda.plot_before_after(raw, clean, sensor), "phase01_single_sensor")
    elif tab == "Sensor stream":
        sensor = st.selectbox("Sensor", SENSOR_COLS, format_func=sensor_label, key="p1_ba_stream_sensor")
        n = st.slider("Samples", 50, 5000, 1000, 50, key="p1_ba_stream_n")
        max_start = max(len(clean) - n, 0)
        start = st.slider("Window start", 0, max_start, min(max_start, 87500), max(1, max_start // 200), key="p1_ba_stream_start")
        show_chart(eda.plot_stream_before_after(raw, clean, sensor, start=start, n=n), "phase01_ba_stream")
    else:
        rows = []
        for column in SENSOR_COLS:
            before = pd.to_numeric(raw[column], errors="coerce")
            after = pd.to_numeric(clean[column], errors="coerce")
            rows.append({
                "sensor": column,
                "missing_before": int(before.isna().sum()),
                "missing_after": int(after.isna().sum()),
                "min_before": before.min(), "min_after": after.min(),
                "max_before": before.max(), "max_after": after.max(),
                "mean_before": before.mean(), "mean_after": after.mean(),
            })
        st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True, hide_index=True)


def page_phase01_report() -> None:
    st.title("Phase 01 · Data & Cleaning Report")
    res = get_phase01_data()
    if res is None:
        return
    final, rejected, report = res["final"], res["rejected"], res["report"]
    st.subheader("Cleaning report")
    summary = pd.DataFrame([
        {"metric": key, "value": str(value)}
        for key, value in report.items()
        if not isinstance(value, (dict, list))
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True, height=360)
    report_json = json.dumps(report, indent=2, default=str)
    st.download_button("Download cleaning report (JSON)", report_json, "cleaning_report.json", "application/json")
    st.subheader("Cleaned and engineered data")
    st.caption(f"{final.shape[0]:,} rows × {final.shape[1]} columns · first 500 rows shown")
    head = final.head(500).copy()
    if TIME_COL in head:
        head[TIME_COL] = head[TIME_COL].astype(str)
    st.dataframe(head, use_container_width=True, hide_index=True, height=420)
    st.download_button("Download first 1,000 rows", final.head(1000).to_csv(index=False), "clean_features_sample.csv", "text/csv")
    rejected_total = int(rejected.attrs.get("total_rejected", len(rejected)))
    if rejected_total:
        st.subheader("Quarantined rows")
        st.caption(f"{rejected_total:,} rejected rows · showing {len(rejected):,}")
        st.dataframe(rejected, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Phase 02 · Model training
# -----------------------------------------------------------------------------
def page_train_model() -> None:
    st.title("Phase 02 · Train and Compare Models")
    st.write("Train the leakage-aware scikit-learn pipeline using the Phase 01 processed dataset.")
    st.code(str(PROCESSED_CSV), language="text")
    if not PROCESSED_CSV.exists():
        st.error("The processed Phase 01 dataset was not found. Run the Phase 01 ETL first, then return here.")
        return

    defaults = TrainConfig()
    with st.form("phase02_training_form"):
        selected_models = st.multiselect(
            "Models to compare", available_models(),
            default=[m for m in defaults.models if m in available_models()],
            help="All selected models are compared using cross-validation on the training period only.",
        )
        col1, col2, col3 = st.columns(3)
        cv_folds = col1.number_input("CV folds", min_value=2, max_value=5, value=int(defaults.cv_folds))
        n_iter = col2.number_input("Search candidates", min_value=1, max_value=20, value=int(defaults.n_iter))
        stride = col3.number_input("Training search stride", min_value=1, max_value=20, value=int(defaults.search_stride))
        recall_target = st.slider("Training OOF recall target", 0.50, 1.00, float(defaults.recall_target), 0.05)
        submitted = st.form_submit_button("Start Phase 02 Training", type="primary", use_container_width=True)

    if submitted:
        if not selected_models:
            st.error("Select at least one model.")
        else:
            cfg = TrainConfig(
                data_path=PROCESSED_CSV,
                model_dir=ML_MODEL_DIR,
                models=list(selected_models),
                cv_folds=int(cv_folds),
                n_iter=int(n_iter),
                search_stride=int(stride),
                recall_target=float(recall_target),
            )
            try:
                with st.spinner("Training models, performing grouped cross-validation and evaluating the held-out period…"):
                    summary = train_and_evaluate(cfg)
                st.session_state["phase02_last_training"] = {
                    "trained_at": summary["metadata"].get("trained_at_utc"),
                    "model": summary["metadata"].get("model_label"),
                }
                get_predictor.clear()
                st.success("Training completed. The fitted pipeline and evaluation files were saved.")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                st.exception(exc)

    paths = model_paths()
    if paths["artifact"].exists():
        metadata = read_json(paths["metadata"])
        metrics = read_json(paths["metrics"])
        test = metrics.get("test", {})
        st.divider()
        st.subheader("Current saved model")
        render_kpis([
            ("Model", str(metadata.get("model_label", metadata.get("model_key", "—"))), "Selected by training CV"),
            ("Version", str(metadata.get("model_version", "—")), "Artifact version"),
            ("PR-AUC", f"{safe_float(test.get('pr_auc')):.4f}" if test else "—", "Held-out test period"),
            ("ROC-AUC", f"{safe_float(test.get('roc_auc')):.4f}" if test else "—", "Held-out test period"),
        ])
        st.caption(f"Trained at: {metadata.get('trained_at_utc', 'unknown')} · Artifact: {paths['artifact']}")
        render_threshold_note(safe_float(metadata.get("decision_threshold"), 0.5))
    else:
        st.info("No saved Phase 02 model exists yet.")


# -----------------------------------------------------------------------------
# Phase 02 · Manual prediction
# -----------------------------------------------------------------------------
def page_manual_prediction() -> None:
    st.title("Phase 02 · Manual Sensor Prediction")
    st.write("Enter one complete sensor reading. The same fitted preprocessing used during training is applied automatically.")
    try:
        predictor, metadata, _ = get_model_bundle()
    except (ModelArtifactError, Exception) as exc:
        st.warning(str(exc))
        st.info("Train a Phase 02 model first, or place a valid saved model artifact in the configured model directory.")
        return

    feature_columns = predictor.input_columns
    defaults = load_manual_defaults(feature_columns)
    st.caption(f"Required sensor inputs: {len(feature_columns)} · model: {metadata.get('model_label', metadata.get('model_key', 'unknown'))}")
    with st.form("manual_sensor_prediction"):
        readings: dict[str, float] = {}
        for start in range(0, len(feature_columns), 3):
            cols = st.columns(3)
            for offset, column in enumerate(feature_columns[start:start + 3]):
                value = defaults.get(column, 0.0)
                readings[column] = cols[offset].number_input(
                    sensor_label(column), value=float(value), format="%.6f", key=f"manual_{column}"
                )
        submitted = st.form_submit_button("Predict Failure Risk", type="primary", use_container_width=True)

    if submitted:
        try:
            result = predictor.predict_reading(readings, threshold=0.5)
            probability = float(result[PROBABILITY_COL])
            decision = int(result[PREDICTION_COL])
            left, right = st.columns(2)
            left.metric("Estimated failure probability", f"{probability:.2%}")
            right.metric("Decision at 0.50 threshold", "BREAKDOWN FLAG" if decision else "NO FLAG")
            st.progress(min(max(probability, 0.0), 1.0))
            if decision:
                st.error("The model flagged this reading for elevated breakdown risk at the selected threshold.")
            else:
                st.success("The model did not flag this reading at the selected threshold.")
            st.caption(f"Prediction horizon: next {HORIZON_H} hours. This is a model estimate, not a safety guarantee.")
            for warning in result.get("warnings", []):
                st.warning(warning)
            st.download_button(
                "Download prediction (JSON)",
                json.dumps({**result, "prediction_horizon_hours": HORIZON_H}, indent=2),
                "manual_prediction.json", "application/json",
            )
        except (PredictionInputError, ValueError) as exc:
            st.error(f"Prediction input error: {exc}")


# -----------------------------------------------------------------------------
# Phase 02 · CSV batch prediction
# -----------------------------------------------------------------------------
def page_csv_prediction() -> None:
    st.title("Phase 02 · CSV Batch Prediction")
    st.write("Upload a CSV containing every feature column required by the saved model.")
    try:
        predictor, metadata, _ = get_model_bundle()
    except Exception as exc:
        st.warning(str(exc))
        st.info("Train a Phase 02 model first.")
        return

    st.caption(f"Model: {metadata.get('model_label', metadata.get('model_key', 'unknown'))} · Required feature columns: {len(predictor.input_columns)}")
    uploaded = st.file_uploader("Upload sensor readings CSV", type=["csv"], key="phase02_batch_file")
    threshold = st.number_input("Decision threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01, format="%.2f")
    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
            st.write(f"Uploaded data: **{len(input_df):,} rows × {len(input_df.columns)} columns**")
            st.dataframe(input_df.head(10), use_container_width=True)
            missing = [column for column in predictor.input_columns if column not in input_df.columns]
            if missing:
                st.error(f"Missing {len(missing)} required model columns: {', '.join(missing[:20])}")
                st.info("Upload a raw sensor-reading CSV with all model input columns. Target/status columns are not required.")
            elif st.button("Run Batch Predictions", type="primary", use_container_width=True):
                with st.spinner(f"Scoring {len(input_df):,} rows…"):
                    output = predictor.predict_csv(input_df, threshold=float(threshold))
                flagged = int(output[PREDICTION_COL].sum())
                render_kpis([
                    ("Rows scored", f"{len(output):,}", "batch size"),
                    ("Flagged", f"{flagged:,}", "predicted breakdown"),
                    ("Not flagged", f"{len(output) - flagged:,}", "below threshold"),
                    ("Threshold", f"{threshold:.2f}", "decision cutoff"),
                ])
                st.dataframe(output.head(100), use_container_width=True)
                st.download_button(
                    "Download predictions CSV", output.to_csv(index=False),
                    "pumpsensor_predictions.csv", "text/csv", type="primary",
                )
        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")


# -----------------------------------------------------------------------------
# Phase 02 · Evaluation
# -----------------------------------------------------------------------------
def page_evaluation() -> None:
    st.title("Phase 02 · Model Evaluation")
    paths = model_paths()
    if not paths["metrics"].exists():
        st.info("Evaluation metrics are not available yet. Train a Phase 02 model first.")
        return
    metrics = read_json(paths["metrics"])
    metadata = read_json(paths["metadata"])
    test = metrics.get("test", {})
    if not test:
        st.warning("The saved evaluation file does not contain held-out test metrics.")
        st.json(metrics)
        return

    render_kpis([
        ("ROC-AUC", f"{safe_float(test.get('roc_auc')):.4f}", "ranking discrimination"),
        ("PR-AUC", f"{safe_float(test.get('pr_auc')):.4f}", f"baseline {safe_float(test.get('base_rate')):.4f}"),
        ("Test rows", f"{int(test.get('n_samples', 0)):,}", "held-out period"),
        ("Positive rows", f"{int(test.get('n_positive', 0)):,}", "failure-window labels"),
    ])
    st.caption(f"Selected model: {metadata.get('model_label', metadata.get('model_key', 'unknown'))} · Trained: {metadata.get('trained_at_utc', 'unknown')}")

    operating = test.get("operating_points", {})
    if operating:
        st.subheader("Operating point comparison")
        rows = []
        for key, point in operating.items():
            rows.append({
                "operating_point": key,
                "threshold": point.get("threshold"),
                "accuracy": point.get("accuracy"),
                "precision": point.get("precision"),
                "recall": point.get("recall"),
                "F1": point.get("f1"),
                "false_negative_rate": point.get("false_negative_rate"),
            })
        st.dataframe(pd.DataFrame(rows).round(6), use_container_width=True, hide_index=True)
        selected = operating.get("recall_target_threshold", {})
        if selected:
            render_threshold_note(safe_float(selected.get("threshold"), 0.5))
        with st.expander("Confusion matrices"):
            for name, point in operating.items():
                st.markdown(f"**{name}**")
                cm = point.get("confusion_matrix", {})
                matrix = cm.get("matrix")
                if matrix:
                    st.dataframe(pd.DataFrame(matrix, index=["Actual: no breakdown", "Actual: breakdown"], columns=["Predicted: no breakdown", "Predicted: breakdown"]), use_container_width=True)

    comparisons = metrics.get("model_comparison_cv", {})
    if comparisons:
        st.subheader("Cross-validation model comparison")
        comparison_rows = []
        for key, item in comparisons.items():
            ap = item.get("cv_metrics", {}).get("average_precision", {})
            comparison_rows.append({
                "model": item.get("label", key),
                "CV average precision": ap.get("mean"),
                "CV standard deviation": ap.get("std"),
                "search seconds": item.get("seconds"),
            })
        comparison_df = pd.DataFrame(comparison_rows).sort_values("CV average precision", ascending=False)
        st.dataframe(comparison_df.round(5), use_container_width=True, hide_index=True)
        st.bar_chart(comparison_df.set_index("model")["CV average precision"])
    if metrics.get("notes"):
        st.subheader("Evaluation notes")
        for note in metrics["notes"]:
            st.warning(note)


# -----------------------------------------------------------------------------
# Phase 02 · Monitoring
# -----------------------------------------------------------------------------
def page_monitoring() -> None:
    st.title("Phase 02 · Local Model & Data Monitoring")
    paths = model_paths()
    processed_exists = PROCESSED_CSV.exists()
    artifact_exists = paths["artifact"].exists()
    metadata = read_json(paths["metadata"]) if artifact_exists else {}
    metrics = read_json(paths["metrics"]) if artifact_exists else {}

    render_kpis([
        ("Processed data", "AVAILABLE" if processed_exists else "MISSING", str(PROCESSED_CSV.name)),
        ("Model artifact", "AVAILABLE" if artifact_exists else "MISSING", str(paths["artifact"].name)),
        ("Metadata", "AVAILABLE" if paths["metadata"].exists() else "MISSING", str(paths["metadata"].name)),
        ("Evaluation", "AVAILABLE" if paths["metrics"].exists() else "MISSING", str(paths["metrics"].name)),
    ])
    st.subheader("Configured local components")
    rows = []
    for label, path in [("Processed dataset", PROCESSED_CSV), ("Model artifact", paths["artifact"]), ("Model metadata", paths["metadata"]), ("Evaluation metrics", paths["metrics"])]:
        rows.append({
            "component": label,
            "status": "AVAILABLE" if path.exists() else "MISSING",
            "path": str(path),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 3) if path.exists() else None,
            "modified": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(timespec="seconds") if path.exists() else None,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if artifact_exists:
        try:
            loaded = load_artifact(paths["artifact"])
            st.success(f"Saved model artifact loaded successfully · {loaded.metadata.get('model_label', loaded.metadata.get('model_key'))}")
        except Exception as exc:
            st.error(f"Model artifact health check failed: {exc}")

    st.subheader("Training log")
    log_path = ML_LOG_DIR / "ml_training.log"
    if log_path.exists():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            st.code("\n".join(lines[-100:]) or "Log file is empty", language="text")
            st.download_button("Download training log", log_path.read_bytes(), log_path.name, "text/plain")
        except OSError as exc:
            st.warning(f"Could not read training log: {exc}")
    else:
        st.info("No training log file found yet.")

    st.subheader("External source status")
    st.info(
        "No external sensor API or FastAPI endpoint is configured in the inspected Phase 02 backend. "
        "Therefore this dashboard reports those integrations as NOT_CONFIGURED rather than inventing health, latency, or uptime values."
    )
    st.dataframe(pd.DataFrame([
        {"source": "Historical processed CSV", "status": "AVAILABLE" if processed_exists else "MISSING"},
        {"source": "Custom FastAPI service", "status": "NOT_CONFIGURED"},
        {"source": "External sensor API", "status": "NOT_CONFIGURED"},
    ]), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Main home page: exactly two primary workflows
# -----------------------------------------------------------------------------
def page_home() -> None:
    paths = model_paths()
    processed_exists = PROCESSED_CSV.exists()
    model_exists = paths["artifact"].exists()

    theme.banner(
        APP_TITLE,
        "INDUSTRIAL PREDICTIVE MAINTENANCE",
        subtitle="Prepare industrial sensor data, train machine-learning models, and predict potential machine failures.",
    )
    st.markdown("## Welcome to PumpSensor")
    st.write("Choose one of the two workflows to get started.")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### 01  ·  ETL & EDA")
            st.write(
                "Extract sensor data, clean and validate records, prepare the processed "
                "dataset, and explore it through statistical analysis and visualizations."
            )
            st.markdown(
                "- Data extraction and validation\n"
                "- Cleaning and transformation\n"
                "- Exploratory data analysis\n"
                "- Before/after comparison and report"
            )
            st.caption(
                "Processed dataset: " + ("Available" if processed_exists else "Not generated yet")
            )
            if st.button(
                "Open ETL & EDA  →",
                key="open_etl_workflow",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["workflow"] = "etl"
                st.rerun()

    with right:
        with st.container(border=True):
            st.markdown("### 02  ·  Model Training & Prediction")
            st.write(
                "Train and evaluate machine-learning models using the processed ETL "
                "dataset, then predict failure risk from new sensor readings."
            )
            st.markdown(
                "- Train and compare ML models\n"
                "- Evaluate model performance\n"
                "- Manual sensor-input prediction\n"
                "- CSV batch prediction"
            )
            st.caption("Saved model: " + ("Available" if model_exists else "Not trained yet"))
            if st.button(
                "Open Model Training & Prediction  →",
                key="open_model_workflow",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["workflow"] = "model"
                st.rerun()

    st.divider()
    st.caption(
        "Workflow: Sensor data → ETL & EDA → Processed dataset → Model training → User prediction"
    )


# -----------------------------------------------------------------------------
# Workflow 01: ETL and EDA
# -----------------------------------------------------------------------------
def page_etl_workflow() -> None:
    st.title("ETL & Exploratory Data Analysis")
    st.caption("Extract  →  Clean  →  Validate  →  Transform  →  Explore")

    section = st.radio(
        "ETL & EDA sections",
        ["ETL & EDA", "Before vs After", "Data & Report"],
        horizontal=True,
        label_visibility="collapsed",
        key="etl_workflow_section",
    )
    st.divider()

    if section == "ETL & EDA":
        page_phase01_eda()
    elif section == "Before vs After":
        page_phase01_before_after()
    else:
        page_phase01_report()


# -----------------------------------------------------------------------------
# Workflow 02: train first, then make predictions
# -----------------------------------------------------------------------------
def page_model_workflow() -> None:
    st.title("Model Training & Prediction")
    st.caption("Processed ETL dataset  →  Model training  →  Evaluation  →  Prediction")

    section = st.radio(
        "Model workflow sections",
        ["1 · Train Model", "2 · Manual Prediction", "3 · CSV Batch Prediction", "4 · Model Evaluation"],
        horizontal=True,
        label_visibility="collapsed",
        key="model_workflow_section",
    )
    st.divider()

    if section == "1 · Train Model":
        page_train_model()
    elif section == "2 · Manual Prediction":
        page_manual_prediction()
    elif section == "3 · CSV Batch Prediction":
        page_csv_prediction()
    else:
        page_evaluation()


# -----------------------------------------------------------------------------
# Main application router
# -----------------------------------------------------------------------------
try:
    workflow = st.session_state.get("workflow", "home")
    if workflow == "home":
        page_home()
    elif workflow == "etl":
        page_etl_workflow()
    elif workflow == "model":
        page_model_workflow()
    else:
        st.session_state["workflow"] = "home"
        st.rerun()
except Exception as exc:
    st.error("The selected workflow encountered an unexpected error.")
    st.exception(exc)

st.divider()
st.caption("PumpSensor · Industrial Machine Failure Prediction System · Local development build")
