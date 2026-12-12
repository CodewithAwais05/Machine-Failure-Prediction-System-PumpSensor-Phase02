"""PumpSensor | Phase 02 Streamlit application.

Run from the project root:
    python -m streamlit run app.py

Pages (sidebar)
  Run Pipeline            the next raw Parquet file is extracted through the authenticated
                          Flask API, then validated, cleaned, engineered and explored
                          (ETL + EDA). The user never picks a month or a file.
  Run History             every pipeline / training run (success or failure); history can
                          be deleted without touching data or models.
  Train / Compare Models  independent of Run Pipeline: collects enough chronological raw
                          files through the API, builds the 24 h early-warning target,
                          trains and compares models and saves the best one.
  Manual Prediction       form built from the saved model's real feature names.
  CSV Prediction          batch scoring of an uploaded CSV with the saved model.
  Model Health / Reports  raw data source health, chosen model, test performance.

Nothing here is simulated: health values come from real API responses and the
saved model files.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import altair as alt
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
for _key in ("PUMPSENSOR_API_KEY", "PUMPSENSOR_API_URL", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        if not os.environ.get(_key) and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
    except Exception:
        pass

from src import api_client as ac  # noqa: E402
from src import eda, theme, neural_ui, sensor_labels  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_PLOT_SENSORS,
    HORIZON_MIN,
    MIN_TRAIN_EVENTS,
    ML_ARTIFACT_NAME,
    ML_LOG_DIR,
    ML_METADATA_NAME,
    ML_METRICS_NAME,
    ML_MODEL_DIR,
    PIPELINE_FILES_PER_RUN,
    PROCESSED_CSV,
    SENSOR_COLS,
    SENSOR_LABELS,
    STATUS_COL,
    TARGET,
    TIME_COL,
    TRAIN_CSV,
)
from src import run_history, ui_fix  # noqa: E402
from src.ml.errors import ModelArtifactError, PredictionInputError  # noqa: E402
from src.ml.logging_utils import LOGGER_ROOT, configure_logging  # noqa: E402
from src.ml.models import available_models  # noqa: E402
from src.ml.persist import load_artifact  # noqa: E402
from src.ml.predict import PREDICTION_COL, PROBABILITY_COL, PumpFailurePredictor  # noqa: E402
from src.ml.settings import TrainConfig  # noqa: E402
from src.ml.train import train_and_evaluate  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.phase03_ui import render_phase03_view  # noqa: E402

APP_TITLE = "PumpSensor Predictive Maintenance"
HORIZON_H = HORIZON_MIN // 60
LAST_TRAINING_FILE = ac.STATE_DIR / "last_training.json"

STATUS_ICON = {
    "OK": "🟢", "HEALTHY": "🟢", "SUCCESS": "🟢", "WARN": "🟡", "DEGRADED": "🟡", "FAIL": "🔴", "FAILED": "🔴", "NONE": "⚪",
}
STATUS_COLOR = {"OK": "#2e9e6b", "WARN": "#e0a030", "FAIL": "#d9534f"}
SEVERITY = {"OK": 0, "HEALTHY": 0, "WARN": 1, "DEGRADED": 1, "FAIL": 2, "FAILED": 2}


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def badge(status: str) -> str:
    return f"{STATUS_ICON.get(status, '⚪')} {status}"


def worst(statuses: list[str]) -> str:
    if not statuses:
        return "NONE"
    top = max(statuses, key=lambda s: SEVERITY.get(s, 0))
    return {"OK": "HEALTHY", "WARN": "DEGRADED", "FAIL": "FAILED"}.get(top, top)


def sensor_label(column: str) -> str:
    return sensor_labels.sensor_label(column)


def safe_float(value: Any, fallback: float = 0.0) -> float:
    try:
        value = float(value)
        return value if np.isfinite(value) else fallback
    except (TypeError, ValueError):
        return fallback


def fmt(value: Any, digits: int = 3) -> str:
    return "—" if value is None else f"{safe_float(value, float('nan')):.{digits}f}"


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def show_chart(fig, name: str) -> None:
    """Render a Matplotlib figure and release it after use."""
    if fig is None:
        st.info("No chart is available for this selection.")
        return
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    payload = buffer.getvalue()
    st.image(payload, width="stretch")
    st.download_button("Download chart (PNG)", payload, f"{name}.png", "image/png", key=f"download_chart_{name}")


def status_table(df: pd.DataFrame, status_col: str = "status", **kwargs) -> None:
    """Show a DataFrame with the status column rendered as a coloured badge."""
    shown = df.copy()
    shown[status_col] = shown[status_col].map(badge)
    st.dataframe(shown, width="stretch", hide_index=True, **kwargs)


# -----------------------------------------------------------------------------
# Cached resources
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def boot_api() -> dict:
    """Start the Flask API inside this process if it is local and not yet running."""
    return ac.ensure_api_running()


@st.cache_data(ttl=8, show_spinner=False)
def api_status() -> dict:
    boot_api()
    return ac.api_health()


@st.cache_data(ttl=20, show_spinner=False)
def raw_file_list() -> dict:
    """Raw Parquet files as reported by the authenticated API. Returns the listing or {"error": ...}."""
    try:
        boot_api()
        return ac.list_raw_files()
    except ac.ApiError as exc:
        return {"error": str(exc)}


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


def get_model_bundle() -> tuple[PumpFailurePredictor, dict, dict]:
    paths = model_paths()
    if not paths["artifact"].exists():
        raise ModelArtifactError("No trained model found. Open 'Train / Compare Models' and train a model first.")
    predictor = get_predictor(str(paths["artifact"]), paths["artifact"].stat().st_mtime)
    metadata = read_json(paths["metadata"]) or load_artifact(paths["artifact"]).metadata
    return predictor, metadata, read_json(paths["metrics"])


def training_data_path() -> Path | None:
    """Dataset used for example readings: the Train page's own file, else the last pipeline output."""
    for path in (TRAIN_CSV, PROCESSED_CSV):
        if path.exists():
            return path
    return None


def files_summary(names: list[str]) -> str:
    """Short text for a list of raw file names, e.g. 'sensor_part_01 … sensor_part_25 (25 files)'."""
    names = [str(n).replace(".parquet", "") for n in (names or [])]
    if len(names) <= 3:
        return ", ".join(names)
    return f"{names[0]} … {names[-1]} ({len(names)} files)"


@st.cache_data(show_spinner=False)
def processed_summary(path: str, mtime: float) -> dict:
    """Rows / failure events of the processed dataset the models will train on."""
    try:
        frame = pd.read_csv(path, usecols=[STATUS_COL, TARGET])
    except Exception as exc:
        return {"error": str(exc)}
    broken = frame[STATUS_COL].astype(str).str.upper().eq("BROKEN")
    return {
        "rows": int(len(frame)),
        "events": int((broken & ~broken.shift(fill_value=False)).sum()),
        "positive_rate": float(frame[TARGET].mean()),
    }


@st.cache_data(show_spinner=False)
def sample_rows(path: str, mtime: float, columns: tuple[str, ...]) -> dict:
    """Healthy / pre-failure example readings taken from the processed data."""
    try:
        frame = pd.read_csv(path, usecols=lambda c: c in set(columns) | {TARGET, STATUS_COL})
    except Exception:
        return {}
    samples: dict[str, dict] = {}
    healthy = frame[(frame[TARGET] == 0) & (frame[STATUS_COL] == "NORMAL")]
    if not healthy.empty:
        samples["Typical healthy reading"] = healthy[list(columns)].median().to_dict()
    broken_idx = frame.index[frame[STATUS_COL] == "BROKEN"]
    if len(broken_idx):
        pos = max(int(broken_idx[0]) - 120, 0)
        samples["Reading 2 h before a breakdown"] = frame.iloc[pos][list(columns)].to_dict()
    if not frame.empty:
        samples["Random reading from the data"] = frame.sample(1)[list(columns)].iloc[0].to_dict()
    return samples


# -----------------------------------------------------------------------------
# Theme + sidebar
# -----------------------------------------------------------------------------
current_theme = theme.resolve(st.session_state.get("theme_name", theme.DEFAULT_THEME))
eda.set_theme(current_theme)
theme.inject(current_theme)
neural_ui.inject()
ui_fix.inject()  # removes click-blocking animations (must come after the theme)

PAGES = [
    "Run Pipeline",
    "Train / Compare Models",
    "Deep Learning / Phase-03",
    "Run History",
    "Manual Prediction",
    "CSV Prediction",
    "Model Health / Reports",
]

# Initialize page before using it in the sidebar branding.
page = st.session_state.get("nav_page", PAGES[0])

with st.sidebar:
    theme.sidebar_brand(
        APP_TITLE,
        status="Phase 03" if page == "Deep Learning / Phase-03" else "Phase 02"
    )

    st.markdown("### Navigation")
    page = st.radio(
        "Page",
        PAGES,
        key="nav_page",
        label_visibility="collapsed"
    )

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
    st.markdown("### Live status")

    _health = api_status()
    st.caption(
        f"{'🟢' if _health['online'] else '🔴'} Flask API · "
        f"{'online' if _health['online'] else 'offline'}"
    )

    _listing = raw_file_list()
    if "error" in _listing:
        st.caption("🔴 Raw data · unavailable")
    else:
        st.caption(
            f"{STATUS_ICON.get(_listing['source_health'], '⚪')} Raw data · "
            f"{_listing['usable_files']}/{_listing['file_count']} files readable"
        )

    st.caption(f"{'🟢' if PROCESSED_CSV.exists() else '⚪'} Processed data (pipeline)")
    st.caption(f"{'🟢' if TRAIN_CSV.exists() else '⚪'} Training data")
    st.caption(f"{'🟢' if model_paths()['artifact'].exists() else '⚪'} Trained model")

# -----------------------------------------------------------------------------
# Model health + comparison renderers
# -----------------------------------------------------------------------------
def model_health(metadata: dict, metrics: dict) -> list[dict]:
    """Health checks computed from the saved model files (no invented values)."""
    checks: list[dict] = []
    test = metrics.get("test", {})
    point = test.get("operating_points", {}).get("recall_target_threshold", {})
    best_key = metadata.get("model_key")
    cv = metrics.get("model_comparison_cv", {}).get(best_key, {})
    n = max(int(test.get("n_samples", 0)), 1)

    try:
        load_artifact(model_paths()["artifact"])
        checks.append({"check": "Model file loads", "status": "OK", "detail": ML_ARTIFACT_NAME})
    except Exception as exc:
        checks.append({"check": "Model file loads", "status": "FAIL", "detail": str(exc)[:160]})

    if point:
        cm = point.get("confusion_matrix", {})
        alert_rate = (cm.get("tp", 0) + cm.get("fp", 0)) / n
        thr = safe_float(point.get("threshold"))
        bad = thr < 0.01 or alert_rate > 0.5
        checks.append({
            "check": "Decision threshold is usable", "status": "FAIL" if bad else "OK",
            "detail": f"threshold {thr:.3f}; flags {alert_rate:.1%} of test rows"
                      + (" (almost everything is flagged: lower the recall target)" if bad else ""),
        })
        target = safe_float(metadata.get("threshold_policy", {}).get("recall_target"), 0.0)
        recall = safe_float(point.get("recall"))
        checks.append({
            "check": "Test recall near its target", "status": "OK" if recall >= target - 0.10 else "WARN",
            "detail": f"test recall {recall:.2f} vs training target {target:.2f}",
        })

    pr, base = test.get("pr_auc"), test.get("base_rate")
    if pr is not None and base:
        lift = pr / base
        checks.append({
            "check": "Beats the random baseline", "status": "OK" if lift >= 3 else ("WARN" if lift >= 1.5 else "FAIL"),
            "detail": f"test PR-AUC {pr:.3f} = {lift:.1f}x the base rate {base:.3f}",
        })

    events = int(metrics.get("split", {}).get("test_events", 0))
    checks.append({
        "check": "Enough test failure events", "status": "OK" if events >= 2 else "WARN",
        "detail": f"{events} failure event(s) in the test period (few events = high variance)",
    })

    if cv:
        ap = cv.get("cv_metrics", {}).get("average_precision", {})
        mean, std = safe_float(ap.get("mean")), safe_float(ap.get("std"))
        stable = mean > 0 and std / mean <= 0.25
        checks.append({
            "check": "Cross-validation is stable", "status": "OK" if stable else "WARN",
            "detail": f"CV PR-AUC {mean:.3f} ± {std:.3f} over {cv.get('cv_folds', '?')} chronological folds",
        })

    failed = metrics.get("failed_models", {})
    checks.append({
        "check": "All candidate models trained", "status": "OK" if not failed else "WARN",
        "detail": "no failures" if not failed else f"failed: {', '.join(failed)}",
    })

    last_train = read_json(LAST_TRAINING_FILE)
    if last_train:
        events = int(last_train.get("breakdown_events", 0))
        checks.append({
            "check": "Training data holds enough failures",
            "status": "OK" if events >= MIN_TRAIN_EVENTS else "WARN",
            "detail": f"{events} failure event(s) in {files_summary(last_train.get('window', [])) or 'the training data'}"
                      f" · {int(last_train.get('rows', 0)):,} rows",
        })
    return checks


def render_model_results(metadata: dict, metrics: dict) -> None:
    """Best model, model comparison table + chart, test performance and health checks."""
    test = metrics.get("test", {})
    comparison = metrics.get("model_comparison_cv", {})
    best_key = metadata.get("model_key")
    point = test.get("operating_points", {}).get("recall_target_threshold", {})
    base = test.get("base_rate")
    lift = (test["pr_auc"] / base) if test.get("pr_auc") is not None and base else None

    theme.title("Best model chosen for prediction")
    theme.kpi_row([
        ("Chosen model", str(metadata.get("model_label", "—")), f"version {metadata.get('model_version', '—')}"),
        ("CV PR-AUC", fmt(comparison.get(best_key, {}).get("best_cv_score")), "training period, chronological CV"),
        ("Test PR-AUC", fmt(test.get("pr_auc")), f"{lift:.1f}x random baseline" if lift else "held-out period"),
        ("Test ROC-AUC", fmt(test.get("roc_auc")), "held-out period"),
        ("Alert threshold", fmt(metadata.get("decision_threshold"), 3), "from out-of-fold training data"),
    ])
    st.caption(
        "Selection rule: the model with the highest mean cross-validated PR-AUC on the training period wins "
        "(ties broken by CV recall). The held-out test period is used once, only to report performance."
    )

    if comparison:
        theme.title("Model comparison")
        rows = []
        for key, item in comparison.items():
            cvm = item.get("cv_metrics", {})
            rows.append({
                "model": item.get("label", key),
                "chosen": "⭐ BEST" if key == best_key else "",
                "CV PR-AUC": item.get("best_cv_score"),
                "± std": cvm.get("average_precision", {}).get("std"),
                "CV ROC-AUC": cvm.get("roc_auc", {}).get("mean"),
                "CV recall": cvm.get("recall", {}).get("mean"),
                "CV precision": cvm.get("precision", {}).get("mean"),
                "CV F1": cvm.get("f1", {}).get("mean"),
                "candidates": item.get("n_candidates"),
                "search s": item.get("seconds"),
            })
        table = pd.DataFrame(rows).sort_values("CV PR-AUC", ascending=False)
        st.dataframe(table.round(4), width="stretch", hide_index=True)

        chart_df = table.assign(best=table["chosen"].ne("")).rename(columns={"CV PR-AUC": "score"})
        bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("model:N", sort="-x", title=None),
            x=alt.X("score:Q", title="Cross-validated PR-AUC (higher is better)"),
            color=alt.condition(alt.datum.best, alt.value("#e0a030"), alt.value("#6b7a90")),
            tooltip=["model", alt.Tooltip("score:Q", format=".4f"), "± std", "CV recall", "CV precision"],
        ).properties(height=40 * max(len(chart_df), 2) + 30)
        st.altair_chart(bars, width="stretch")

        with st.expander("Best hyper-parameters found per model"):
            for key, item in comparison.items():
                st.markdown(f"**{item.get('label', key)}** · {item.get('search_type', '')} search")
                st.json(item.get("best_params", {}), expanded=False)

    if point:
        theme.title("Held-out test performance")
        cm = point.get("confusion_matrix", {})
        n = max(int(test.get("n_samples", 1)), 1)
        theme.kpi_row([
            ("Precision", fmt(point.get("precision")), "flagged rows that were real"),
            ("Recall", fmt(point.get("recall")), "real warnings that were caught"),
            ("F1", fmt(point.get("f1")), "balance of the two"),
            ("Alert rate", f"{(cm.get('tp', 0) + cm.get('fp', 0)) / n:.1%}", "share of rows flagged"),
            ("Test events", str(metrics.get("split", {}).get("test_events", "—")), "failures in the test period"),
        ])
        matrix = cm.get("matrix")
        if matrix:
            st.dataframe(
                pd.DataFrame(matrix, index=["Actual: no breakdown", "Actual: breakdown"],
                             columns=["Predicted: no breakdown", "Predicted: breakdown"]),
                width="stretch",
            )

    theme.title("Model health")
    checks = pd.DataFrame(model_health(metadata, metrics))
    overall = worst(checks["status"].tolist())
    st.markdown(f"**Overall: {badge(overall)}**")
    status_table(checks)
    for note in metrics.get("notes", []):
        st.caption(f"• {note}")


# -----------------------------------------------------------------------------
# Workflow 01 · Run pipeline (API -> Parquet -> ETL -> EDA)
# -----------------------------------------------------------------------------
def get_phase01_data() -> dict | None:
    etl = st.session_state.get("etl")
    if not etl:
        st.info("Run the pipeline first (button above). Every run extracts a different raw Parquet file.")
        return None
    return etl["result"]


def run_pipeline_from_api(files_per_run: int, inject: bool, level: float) -> None:
    """Run Pipeline: API -> next raw file -> validate -> clean -> features. Always writes a history record."""
    run_id = run_history.new_run_id()
    t0 = time.perf_counter()
    record = {
        "run_id": run_id, "kind": "pipeline", "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "FAILED", "source_files": [], "rows_extracted": 0, "rows_processed": 0, "rows_rejected": 0,
        "breakdown_events": 0, "extraction_health": "—", "api_latency_ms": None, "duration_s": None,
        "note": "dirty-data demo (processed file not overwritten)" if inject else "", "error": "",
    }
    report = None
    status = st.status("Running pipeline …", expanded=True)
    bar = status.progress(0.0, text="Starting …")
    finished = False
    try:
        def on_progress(frac: float, text: str) -> None:
            bar.progress(min(max(frac, 0.0), 1.0) * 0.7, text=text)

        raw, report = ac.extract_pipeline_batch(files_per_run=files_per_run, run_id=run_id, progress=on_progress)
        record.update(source_files=report["window"], rows_extracted=report["rows"], breakdown_events=report["breakdown_events"],
                      extraction_health=report["overall_health"], api_latency_ms=report["avg_latency_ms"])
        status.write(
            f"✅ Extracted **{report['rows']:,}** rows from **{', '.join(report['window'])}** "
            f"· health **{report['overall_health']}** · avg latency {report['avg_latency_ms']:.0f} ms"
        )
        bar.progress(0.75, text="Cleaning, Pydantic validation and feature engineering …")
        result = run_pipeline(save=False, inject_noise=inject, noise_level=level, make_figs=False,
                              raw_df=raw, trim_after=report["trim_after"])
        final = result["final"]
        if not inject:  # dirty-data demo must never overwrite the processed data
            PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
            final.to_csv(PROCESSED_CSV, index=False)
            processed_summary.clear()
            sample_rows.clear()
        record.update(status="SUCCESS", rows_processed=int(len(final)),
                      rows_rejected=int(result["report"].get("pydantic_rejected_rows", 0)))
        bar.progress(1.0, text="Done")
        status.write(f"✅ ETL finished · {len(final):,} rows × {final.shape[1]} columns"
                     + ("" if not inject else " (dirty-data demo: processed file NOT overwritten)"))
        status.update(label="Pipeline finished", state="complete", expanded=False)
        st.session_state["etl"] = {"result": result, "extract": report, "inject": inject}
        st.session_state["etl_goto"] = "Extraction Health"
        finished = True
    except ac.ApiError as exc:
        record["error"] = f"API problem: {exc}"
        record["source_files"] = exc.partial.get("window", record["source_files"])
        report = report or exc.partial or None
        status.update(label="Extraction failed", state="error")
        st.error(f"API problem: {exc}")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        status.update(label="Pipeline failed", state="error")
        st.error(f"Pipeline failed: {exc}")
        st.exception(exc)
    finally:
        record["duration_s"] = round(time.perf_counter() - t0, 1)
        try:
            run_history.add_record(record, report)
        except Exception as exc:  # history must never break the run itself
            st.warning(f"The run could not be written to Run History: {exc}")
    if finished:
        st.rerun()  # jump to the Extraction Health section


def run_controls() -> None:
    """The Run Pipeline button: the user never picks a month or a file."""
    listing = raw_file_list()
    if "error" in listing:
        st.error(listing["error"])
        st.info(
            "Set `PUMPSENSOR_API_KEY` in the `.env` file (local) or in the app secrets (cloud) and make sure the raw "
            "files `data/raw/sensor_part_01.parquet … sensor_part_25.parquet` exist. The Flask API is started "
            "automatically when `PUMPSENSOR_API_URL` is local; otherwise start it with `python -m src.api`."
        )
        return
    files = listing["files"]

    with st.container(border=True):
        st.markdown("#### Next extraction")
        with st.expander("Advanced options (optional)"):
            per_run = st.number_input(
                "Raw files per run", 1, min(5, len(files)), PIPELINE_FILES_PER_RUN, 1, key="etl_files_per_run",
                help="Consecutive raw files extracted by one run. The default of 1 is enough for ETL and EDA.")
            inject = st.toggle("Simulate dirty data", value=False, key="inject_dirty",
                               help="Demo only: injects corruption into the extracted data. The processed file is not overwritten.")
            level = st.slider("Noise intensity", 0.5, 3.0, 1.0, 0.1, key="noise_level")
        can_run = True
        try:
            nxt = ac.preview_next_batch(files, int(per_run))
            rows = sum(int(f.get("rows") or 0) for f in nxt)
            st.caption(f"The next run automatically uses **{', '.join(f['file'] for f in nxt)}** · {rows:,} rows · "
                       f"{nxt[0].get('ts_min', '?')} → {nxt[-1].get('ts_max', '?')}")
        except ac.ApiError as exc:
            can_run = False
            st.warning(str(exc))
        st.caption(f"Data source: {badge(listing['source_health'])} · {listing['usable_files']}/{listing['file_count']} raw files readable · "
                   f"{listing['total_rows']:,} rows · {listing['total_events']} breakdown event(s) in the whole dataset")
        if listing["corrupt_files"]:
            st.warning(f"Corrupted raw file(s) are skipped automatically: {', '.join(listing['corrupt_files'])}")
        if st.button("▶  Run Pipeline", type="primary", width="stretch", key="run_etl", disabled=not can_run):
            run_pipeline_from_api(int(per_run), bool(inject), float(level))


def pipeline_summary(etl: dict) -> None:
    """KPI overview of the latest run in this session."""
    report, result = etl["extract"], etl["result"]
    theme.kpi_row([
        ("Source file(s)", f"{len(report['window'])} file(s)", files_summary(report["window"])),
        ("Extracted rows", f"{report['rows']:,}", f"{report['completeness']:.1%} of expected"),
        ("Cleaned rows", f"{len(result['final']):,}", f"{int(result['report'].get('rows_removed_total', 0)):,} removed in cleaning"),
        ("Rejected rows", f"{int(result['report'].get('pydantic_rejected_rows', 0)):,}", "schema validation"),
        ("Breakdown events", str(report["breakdown_events"]), "in this extract"),
    ])
    theme.kpi_row([
        ("Extraction health", report["overall_health"], f"data source {report['source_health']}"),
        ("API latency", f"{report['avg_latency_ms']:.0f} ms", f"server time {report['avg_server_ms']:.0f} ms"),
        ("Processing status", "SUCCESS", f"extraction {report['duration_s']:.1f} s"),
        ("Run ID", report["run_id"], "recorded in Run History"),
    ])


def tab_extraction_health() -> None:
    etl = st.session_state.get("etl")
    report = etl["extract"] if etl else ac.load_last_report()
    if not report:
        st.info("No extraction has run yet.")
        return
    comp = report["completeness"]
    theme.kpi_row([
        ("Extract health", report["overall_health"], f"run {report['run_id']}"),
        ("Parquet files used", str(len(report["window"])), files_summary(report["window"])),
        ("Rows received", f"{report['rows']:,}", f"{comp:.1%} of {report['rows_expected']:,} expected"),
        ("Requests", f"{report['requests_total'] - report['requests_failed'] - report['requests_warn']}/{report['requests_total']} OK",
         f"{report['requests_warn']} warn · {report['requests_failed']} failed"),
        ("Avg latency", f"{report['avg_latency_ms']:.0f} ms", f"{report['payload_mb']:.1f} MB in {report['duration_s']:.1f} s"),
    ])
    if report.get("auto_extended_with"):
        st.warning(
            f"The window was extended with {', '.join(report['auto_extended_with'])} because the window held "
            f"fewer than the required breakdown events. Final window: {', '.join(report['window'])}."
        )
    st.caption(f"Mode: {report['mode_label']} · API: {report['api_url']}"
               + (" (started by the app)" if report.get("api_started_by_app") else ""))

    theme.title("Quality checks")
    status_table(pd.DataFrame(report["checks"]))

    theme.title("Parquet files used in this run")
    status_table(pd.DataFrame(report["files"]).rename(columns={"completeness_pct": "complete %"}))

    theme.title("Health of every extract request")
    req = pd.DataFrame(report["requests"])
    shown = req[["request", "status", "http_status", "rows", "latency_ms", "payload_kb", "null_pct", "attempts", "ts_min", "ts_max", "note"]]
    status_table(shown, height=min(60 + 35 * len(shown), 520))
    chart = alt.Chart(req).mark_bar().encode(
        x=alt.X("request:N", sort=None, title=None, axis=alt.Axis(labelAngle=-60)),
        y=alt.Y("latency_ms:Q", title="Latency (ms)"),
        color=alt.Color("status:N", scale=alt.Scale(domain=list(STATUS_COLOR), range=list(STATUS_COLOR.values())), legend=alt.Legend(title="Health")),
        tooltip=["request", "status", "rows", "latency_ms", "payload_kb", "null_pct", "note"],
    ).properties(height=240)
    st.altair_chart(chart, width="stretch")
    st.download_button("Download extraction report (JSON)", json.dumps(report, indent=2, default=str),
                       f"extract_{report['run_id']}.json", "application/json")


def tab_eda() -> None:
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
        sensor = st.selectbox("Sensor", SENSOR_COLS, index=SENSOR_COLS.index("sensor_22") if "sensor_22" in SENSOR_COLS else 0,
                              format_func=sensor_label, key="p1_tel_sensor")
        window = st.slider("Rolling window (minutes)", 1, 240, 30, key="p1_window")
        n = st.slider("Samples", 100, 20000, 3000, 100, key="p1_samples")
        show_chart(eda.plot_telemetry(final, sensor, window=window, n=n), "telemetry")
    with right:
        theme.title("Breakdown analysis")
        by = st.selectbox("Group by", [STATUS_COL, "month", "week", "weekday", "hour"], key="p1_breakdown_by")
        show_chart(eda.plot_failure_breakdown(final, by), "breakdown")

    left, right = st.columns(2)
    with left:
        theme.title("Raw vs validated sensor stream")
        n2 = st.slider("Stream samples", 50, 5000, 1000, 50, key="p1_stream_samples")
        start_max = max(len(clean) - n2, 0)
        start = st.slider("Window start row", 0, start_max, 0, max(1, start_max // 200), key="p1_stream_start")
        show_chart(eda.plot_stream_before_after(raw, clean, sensor, start=start, n=n2), "stream")
    with right:
        theme.title("Correlation of selected features")
        cols = [c for c in list(res.get("top_sensors", [])) + ["deviation_mean_abs", TARGET] if c in final.columns]
        if len(cols) >= 2:
            show_chart(eda.plot_correlation(final, "Sensor / failure correlation", cols), "correlation")


def tab_before_after() -> None:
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
    tab = st.radio("Analysis", ["Missing values", "Distributions", "Boxplots", "Single sensor", "Sensor stream", "Summary table"],
                   horizontal=True, key="p1_ba_tab")
    defaults = [c for c in DEFAULT_PLOT_SENSORS if c in SENSOR_COLS]
    if tab == "Missing values":
        show_chart(eda.plot_missing_before_after(raw, clean), "missing_before_after")
    elif tab == "Distributions":
        cols = st.multiselect("Sensors", SENSOR_COLS, default=defaults, format_func=sensor_label, key="p1_dist_cols")
        show_chart(eda.plot_distributions_before_after(raw, clean, cols, log=True), "distributions") if cols else st.info("Select at least one sensor.")
    elif tab == "Boxplots":
        cols = st.multiselect("Sensors", SENSOR_COLS, default=defaults, format_func=sensor_label, key="p1_box_cols")
        show_chart(eda.plot_boxplots_before_after(raw, clean, cols, zoom=True), "boxplots") if cols else st.info("Select at least one sensor.")
    elif tab == "Single sensor":
        sensor = st.selectbox("Sensor", SENSOR_COLS, format_func=sensor_label, key="p1_single_sensor")
        show_chart(eda.plot_before_after(raw, clean, sensor), "single_sensor")
    elif tab == "Sensor stream":
        sensor = st.selectbox("Sensor", SENSOR_COLS, format_func=sensor_label, key="p1_ba_stream_sensor")
        n = st.slider("Samples", 50, 5000, 1000, 50, key="p1_ba_stream_n")
        max_start = max(len(clean) - n, 0)
        start = st.slider("Window start", 0, max_start, min(max_start, 87500), max(1, max_start // 200), key="p1_ba_stream_start")
        show_chart(eda.plot_stream_before_after(raw, clean, sensor, start=start, n=n), "ba_stream")
    else:
        rows = []
        for column in SENSOR_COLS:
            before = pd.to_numeric(raw[column], errors="coerce")
            after = pd.to_numeric(clean[column], errors="coerce")
            rows.append({"sensor": column, "missing_before": int(before.isna().sum()), "missing_after": int(after.isna().sum()),
                         "min_before": before.min(), "min_after": after.min(), "max_before": before.max(), "max_after": after.max(),
                         "mean_before": before.mean(), "mean_after": after.mean()})
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)


def tab_report() -> None:
    res = get_phase01_data()
    if res is None:
        return
    final, rejected, report = res["final"], res["rejected"], res["report"]
    theme.title("Cleaning report")
    summary = pd.DataFrame([{"metric": k, "value": str(v)} for k, v in report.items() if not isinstance(v, (dict, list))])
    st.dataframe(summary, width="stretch", hide_index=True, height=340)
    st.download_button("Download cleaning report (JSON)", json.dumps(report, indent=2, default=str), "cleaning_report.json", "application/json")
    theme.title("Cleaned and engineered data")
    st.caption(f"{final.shape[0]:,} rows × {final.shape[1]} columns · first 500 rows shown")
    head = final.head(500).copy()
    if TIME_COL in head:
        head[TIME_COL] = head[TIME_COL].astype(str)
    st.dataframe(head, width="stretch", hide_index=True, height=380)
    st.download_button("Download first 1,000 rows", final.head(1000).to_csv(index=False), "clean_features_sample.csv", "text/csv")
    total = int(rejected.attrs.get("total_rejected", len(rejected)))
    if total:
        theme.title("Quarantined rows")
        st.caption(f"{total:,} rejected rows · showing {len(rejected):,}")
        st.dataframe(rejected, width="stretch", hide_index=True)


def _delete_selected_history() -> None:
    removed = run_history.delete_records(st.session_state.get("hist_delete_ids", []))
    st.session_state["hist_delete_ids"] = []
    st.session_state["hist_message"] = f"Deleted {removed} history record(s). Data and models were not touched."


def _clear_all_history() -> None:
    removed = run_history.clear_history()
    st.session_state["hist_delete_ids"] = []
    st.session_state["hist_confirm_clear"] = False
    st.session_state["hist_message"] = f"History cleared ({removed} record(s)). Data and models were not touched."


def page_run_history() -> None:
    st.title("Run History")
    st.caption("Every pipeline and training run is recorded here, successful or failed. Deleting history removes only "
               "these records: raw files, Parquet files, processed data and trained models are never touched.")
    if st.session_state.get("hist_message"):
        st.success(st.session_state.pop("hist_message"))
    records = run_history.load_history()
    if not records:
        st.info("No runs recorded yet. Run the pipeline or train a model first.")
        return

    frame = pd.DataFrame(records[::-1])
    frame["source_files"] = frame["source_files"].map(lambda v: files_summary(v) if isinstance(v, list) else str(v or ""))
    columns = [c for c in ["run_id", "kind", "started_utc", "status", "source_files", "rows_extracted", "rows_processed",
                           "rows_rejected", "breakdown_events", "extraction_health", "api_latency_ms", "duration_s", "note", "error"]
               if c in frame.columns]
    failed = int((frame["status"] == "FAILED").sum())
    theme.kpi_row([
        ("Runs recorded", f"{len(frame)}", "pipeline + training"),
        ("Successful", f"{len(frame) - failed}", "finished without error"),
        ("Failed", f"{failed}", "see the error column"),
    ])
    status_table(frame[columns], height=min(80 + 36 * len(frame), 520))

    theme.title("Inspect a run")
    run_id = st.selectbox("Run", [r["run_id"] for r in records[::-1]], key="hist_inspect")
    chosen = next(r for r in records if r["run_id"] == run_id)
    if chosen.get("error"):
        st.error(chosen["error"])
    stored = run_history.load_report(run_id)
    if stored:
        with st.expander("Stored extraction report"):
            st.json(stored, expanded=False)
        st.download_button("Download extraction report (JSON)", json.dumps(stored, indent=2, default=str),
                           f"extract_{run_id}.json", "application/json", key="hist_dl")
    else:
        st.caption("No extraction report was stored for this run.")

    theme.title("Delete history")
    st.multiselect("Select runs to delete", [r["run_id"] for r in records[::-1]], key="hist_delete_ids")
    c1, c2 = st.columns(2)
    c1.button("Delete selected runs", on_click=_delete_selected_history, width="stretch", key="hist_del_btn",
              disabled=not st.session_state.get("hist_delete_ids"))
    with c2:
        st.checkbox("I want to delete the whole history", key="hist_confirm_clear")
        st.button("Clear all history", on_click=_clear_all_history, width="stretch", key="hist_clear_btn",
                  disabled=not st.session_state.get("hist_confirm_clear"))


def page_run_pipeline() -> None:
    st.title("Run Pipeline")
    st.caption("Raw Parquet file  →  authenticated Flask API  →  Validate  →  Clean  →  Features  →  EDA  →  Processed data")
    run_controls()
    etl = st.session_state.get("etl")
    if not etl:
        last = ac.load_last_report()
        if last:
            st.info(f"Last extraction on disk: run {last['run_id']} · {files_summary(last['window'])} · "
                    f"{badge(last['overall_health'])}. Run the pipeline to explore a new one in this session.")
        return
    pipeline_summary(etl)
    sections = ["Extraction Health", "ETL & EDA", "Before vs After", "Data & Report"]
    if st.session_state.get("etl_goto"):
        st.session_state["etl_section"] = st.session_state.pop("etl_goto")
    if st.session_state.get("etl_section") not in sections:
        st.session_state["etl_section"] = sections[0]
    section = st.radio("Sections", sections, horizontal=True, label_visibility="collapsed", key="etl_section")
    st.divider()
    {"Extraction Health": tab_extraction_health, "ETL & EDA": tab_eda,
     "Before vs After": tab_before_after, "Data & Report": tab_report}[section]()


# -----------------------------------------------------------------------------
# Train, compare, predict
# -----------------------------------------------------------------------------
class _UiLogHandler(logging.Handler):
    """Mirror training log lines into a Streamlit placeholder (same script thread)."""

    def __init__(self, holder) -> None:
        super().__init__(level=logging.INFO)
        self.holder, self.lines = holder, []
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
            self.holder.code("\n".join(self.lines[-14:]), language="text")
        except Exception:
            pass


def run_training(scope: str, selected: list[str], cv_folds: int, n_iter: int, stride: int, recall_target: float) -> None:
    """Train / Compare: API -> enough chronological raw files -> ETL -> train, compare, persist."""
    run_id = run_history.new_run_id()
    t0 = time.perf_counter()
    record = {
        "run_id": run_id, "kind": "training", "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "FAILED", "source_files": [], "rows_extracted": 0, "rows_processed": 0, "rows_rejected": 0,
        "breakdown_events": 0, "extraction_health": "—", "api_latency_ms": None, "duration_s": None, "note": "", "error": "",
    }
    report = None
    status = st.status("Collecting training data through the API …", expanded=True)
    bar = status.progress(0.0, text="Starting …")
    holder = status.empty()
    handler = None
    try:
        def on_progress(frac: float, text: str) -> None:
            bar.progress(min(max(frac, 0.0), 1.0) * 0.5, text=text)

        raw, report = ac.extract_training_data(scope=scope, min_events=MIN_TRAIN_EVENTS, run_id=run_id, progress=on_progress)
        record.update(source_files=report["window"], rows_extracted=report["rows"], breakdown_events=report["breakdown_events"],
                      extraction_health=report["overall_health"], api_latency_ms=report["avg_latency_ms"])
        status.write(f"✅ {report['rows']:,} rows from {files_summary(report['window'])} · "
                     f"{report['breakdown_events']} breakdown event(s) · health {report['overall_health']}")
        bar.progress(0.55, text="Cleaning, validating and engineering features (24 h early-warning target) …")
        etl = run_pipeline(save=False, make_figs=False, raw_df=raw, trim_after=report["trim_after"])
        final = etl["final"]
        events = ac.count_events(final[STATUS_COL])
        record.update(rows_processed=int(len(final)), rows_rejected=int(etl["report"].get("pydantic_rejected_rows", 0)),
                      breakdown_events=events)
        if events < MIN_TRAIN_EVENTS:
            raise ac.InsufficientEventsError(
                f"Only {events} breakdown event(s) remain after cleaning and validation; at least {MIN_TRAIN_EVENTS} are "
                "needed to train and cross-validate. No model was trained.")
        TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
        temp_csv = TRAIN_CSV.with_name(TRAIN_CSV.name + ".tmp")
        final.to_csv(temp_csv, index=False)
        temp_csv.replace(TRAIN_CSV)
        processed_summary.clear()
        sample_rows.clear()
        status.write(f"✅ Training dataset ready · {len(final):,} rows · {events} event(s) · target = breakdown within {HORIZON_H} h")

        bar.progress(0.65, text="Training and comparing models …")
        cfg = TrainConfig(data_path=TRAIN_CSV, model_dir=ML_MODEL_DIR, models=list(selected), cv_folds=int(cv_folds),
                          n_iter=int(n_iter), search_stride=int(stride), recall_target=float(recall_target))
        configure_logging(ML_LOG_DIR / "ml_training.log")
        handler = _UiLogHandler(holder)
        logging.getLogger(LOGGER_ROOT).addHandler(handler)
        result = train_and_evaluate(cfg)
        label = result["metadata"].get("model_label")
        LAST_TRAINING_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_TRAINING_FILE.write_text(json.dumps({
            "trained_at_utc": result["metadata"].get("trained_at_utc"), "extract_run_id": run_id,
            "window": report["window"], "scope": scope, "rows": int(len(final)), "breakdown_events": events,
            "recall_target": float(recall_target), "seconds": round(time.perf_counter() - t0, 1),
        }, indent=2), encoding="utf-8")
        get_predictor.clear()
        record.update(status="SUCCESS", note=f"best model: {label}")
        bar.progress(1.0, text="Done")
        status.update(label=f"Training finished in {time.perf_counter() - t0:.0f} s · best: {label}", state="complete", expanded=False)
    except ac.InsufficientEventsError as exc:
        record["error"] = str(exc)
        record["source_files"] = exc.partial.get("window", record["source_files"])
        report = report or exc.partial or None
        status.update(label="Not enough breakdown events", state="error")
        st.error(str(exc))
    except ac.ApiError as exc:
        record["error"] = f"API problem: {exc}"
        record["source_files"] = exc.partial.get("window", record["source_files"])
        report = report or exc.partial or None
        status.update(label="Extraction failed", state="error")
        st.error(f"API problem: {exc}")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        status.update(label="Training failed", state="error")
        st.error(f"Training failed: {exc}")
        st.exception(exc)
    finally:
        if handler is not None:
            logging.getLogger(LOGGER_ROOT).removeHandler(handler)
        record["duration_s"] = round(time.perf_counter() - t0, 1)
        try:
            run_history.add_record(record, report)
        except Exception as exc:
            st.warning(f"The run could not be written to Run History: {exc}")


def tab_train() -> None:
    last = read_json(LAST_TRAINING_FILE)
    summary = processed_summary(str(TRAIN_CSV), TRAIN_CSV.stat().st_mtime) if TRAIN_CSV.exists() else {}

    theme.title("Training data")
    st.caption("Training collects its own data through the authenticated API and does not depend on Run Pipeline. "
               f"It combines consecutive raw files in chronological order and needs at least {MIN_TRAIN_EVENTS} breakdown events "
               "(3 to train, 1 to test); otherwise it stops with an error instead of training an unreliable model.")
    if summary and "error" not in summary:
        theme.kpi_row([
            ("Raw files used", str(len(last.get("window", []))) or "—", files_summary(last.get("window", [])) or "—"),
            ("Rows", f"{summary['rows']:,}", "training dataset"),
            ("Breakdown events", str(summary["events"]), f"needs at least {MIN_TRAIN_EVENTS}"),
            ("Failure-window rate", f"{summary['positive_rate']:.2%}", f"breakdown within {HORIZON_H} h"),
            ("Collected", str(last.get("trained_at_utc", "—"))[:16].replace("T", " "), "last training run"),
        ])
    else:
        st.info("No training dataset yet. Press the button below: the data is collected automatically.")

    defaults = TrainConfig()
    with st.form("train_form"):
        scope = st.radio("Raw files used for training", list(ac.TRAIN_SCOPES), format_func=ac.TRAIN_SCOPES.get, key="train_scope")
        selected = st.multiselect("Models to compare", available_models(),
                                  default=[m for m in defaults.models if m in available_models()])
        c1, c2, c3, c4 = st.columns(4)
        cv_folds = c1.number_input("CV folds", 2, 5, int(defaults.cv_folds))
        n_iter = c2.number_input("Search candidates", 1, 20, int(defaults.n_iter))
        stride = c3.number_input("Search stride", 1, 20, int(defaults.search_stride), help="Use every N-th training row during the search (speed).")
        recall_target = c4.slider("Recall target", 0.30, 0.95, 0.60, 0.05,
                                  help="The alert threshold is the most precise one that still reaches this recall on out-of-fold "
                                       "training predictions. 0.90 usually forces a threshold near 0 (everything flagged).")
        go = st.form_submit_button("🚀  Train / Compare Models", type="primary", width="stretch")

    if go:
        if not selected:
            st.error("Select at least one model.")
        else:
            run_training(scope, list(selected), int(cv_folds), int(n_iter), int(stride), float(recall_target))

    paths = model_paths()
    if paths["artifact"].exists() and paths["metadata"].exists():
        st.divider()
        render_model_results(read_json(paths["metadata"]), read_json(paths["metrics"]))
    else:
        st.info("No trained model yet.")


def _model_banner(metadata: dict) -> None:
    last = read_json(LAST_TRAINING_FILE)
    st.caption(
        f"Predicting with **{metadata.get('model_label', 'model')}** (best of the comparison) · "
        f"trained on {files_summary(last.get('window', [])) or 'saved data'} · "
        f"horizon: next {HORIZON_H} h · model estimate, not a safety guarantee"
    )


def _default_threshold(metadata: dict) -> float:
    saved = safe_float(metadata.get("decision_threshold"), 0.5)
    return saved if saved >= 0.01 else 0.5


def show_expected_features(columns: list[str]) -> None:
    """List the exact feature names (and order) the saved model expects."""
    with st.expander(f"Expected model features ({len(columns)})"):
        st.code(", ".join(columns), language="text")
        st.caption("Names and order come from the saved model, not from this page.")


def tab_manual() -> None:
    try:
        predictor, metadata, _ = get_model_bundle()
    except Exception as exc:
        st.warning(str(exc))
        return
    _model_banner(metadata)
    columns = predictor.input_columns
    show_expected_features(columns)
    data_path = training_data_path()
    samples = sample_rows(str(data_path), data_path.stat().st_mtime, tuple(columns)) if data_path else {}

    for column in columns:
        st.session_state.setdefault(f"manual_{column}", float(samples.get("Typical healthy reading", {}).get(column, 0.0) or 0.0))

    def load_sample(name: str) -> None:
        for column in columns:
            st.session_state[f"manual_{column}"] = safe_float(samples[name].get(column), 0.0)

    if samples:
        st.markdown("**Start from an example reading**")
        cols = st.columns(len(samples))
        for col, name in zip(cols, samples):
            col.button(name, on_click=load_sample, args=(name,), width="stretch", key=f"sample_{name}")

    with st.form("manual_form"):
        with st.expander(f"Sensor values ({len(columns)} inputs) - edit any of them", expanded=True):
            for start in range(0, len(columns), 4):
                row = st.columns(4)
                for offset, column in enumerate(columns[start:start + 4]):
                    row[offset].number_input(sensor_label(column), format="%.4f", key=f"manual_{column}")
        threshold = st.slider("Alert threshold", 0.01, 0.99, float(_default_threshold(metadata)), 0.01,
                              help="Probabilities at or above this value are flagged as a likely breakdown.")
        submitted = st.form_submit_button("Predict failure risk", type="primary", width="stretch")

    if submitted:
        readings = {c: float(st.session_state[f"manual_{c}"]) for c in columns}
        try:
            result = predictor.predict_reading(readings, threshold=float(threshold))
            prob, flag = float(result[PROBABILITY_COL]), int(result[PREDICTION_COL])
            level = "bad" if flag else ("warn" if prob >= 0.6 * threshold else "ok")
            heading = "Breakdown likely" if flag else ("Elevated risk" if level == "warn" else "No breakdown expected")
            theme.result_box(level, heading,
                             f"Estimated failure probability {prob:.1%} vs alert threshold {threshold:.0%} · next {HORIZON_H} h · "
                             f"model: {metadata.get('model_label', 'model')}", probability=prob)
            for warning in result.get("warnings", []):
                st.warning(warning)
            st.download_button("Download prediction (JSON)", json.dumps({**result, "model": metadata.get("model_label"),
                               "prediction_horizon_hours": HORIZON_H}, indent=2), "prediction.json", "application/json")
        except (PredictionInputError, ValueError) as exc:
            st.error(f"Prediction input error: {exc}")


def tab_csv() -> None:
    try:
        predictor, metadata, _ = get_model_bundle()
    except Exception as exc:
        st.warning(str(exc))
        return
    _model_banner(metadata)
    columns = predictor.input_columns
    show_expected_features(columns)

    template = pd.DataFrame(columns=columns)
    data_path = training_data_path()
    if data_path:
        samples = sample_rows(str(data_path), data_path.stat().st_mtime, tuple(columns))
        template = pd.DataFrame(list(samples.values()), columns=columns)
    st.download_button("Download CSV template (required columns + example rows)", template.to_csv(index=False),
                       "pumpsensor_template.csv", "text/csv")

    uploaded = st.file_uploader("Upload sensor readings (CSV)", type=["csv"], key="batch_file")
    threshold = st.slider("Alert threshold", 0.01, 0.99, float(_default_threshold(metadata)), 0.01, key="batch_threshold")
    if uploaded is None:
        return
    try:
        frame = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        return
    st.write(f"Uploaded **{len(frame):,} rows × {len(frame.columns)} columns**")
    st.dataframe(frame.head(8), width="stretch")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        st.error(f"Missing {len(missing)} required column(s): {', '.join(missing[:15])}{' …' if len(missing) > 15 else ''}")
        return
    extra = [c for c in frame.columns if c not in columns]
    if extra:
        st.info(f"{len(extra)} extra column(s) are not model features: {', '.join(extra[:8])}{' …' if len(extra) > 8 else ''}")
    values = frame[columns]
    numeric = values.apply(pd.to_numeric, errors="coerce")
    invalid_cells = int((numeric.isna() & values.notna()).sum().sum())
    empty_cells = int(values.isna().sum().sum())
    if invalid_cells:
        st.warning(f"{invalid_cells:,} cell(s) in the feature columns are not numeric. They are treated as invalid by the model pipeline.")
    if empty_cells:
        st.warning(f"{empty_cells:,} feature value(s) are empty. The saved preprocessing decides how missing values are handled.")
    if st.button("Run batch prediction", type="primary", width="stretch", key="run_batch"):
        try:
            with st.spinner(f"Scoring {len(frame):,} rows …"):
                out = predictor.predict_csv(frame, threshold=float(threshold))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return
        flagged = int(out[PREDICTION_COL].sum())
        theme.kpi_row([
            ("Rows scored", f"{len(out):,}", "batch size"),
            ("Flagged", f"{flagged:,}", f"{flagged / max(len(out), 1):.1%} of rows"),
            ("Highest probability", f"{out[PROBABILITY_COL].max():.1%}", "riskiest row"),
            ("Mean probability", f"{out[PROBABILITY_COL].mean():.1%}", "whole file"),
            ("Threshold", f"{threshold:.2f}", "alert cut-off"),
        ])
        hist = alt.Chart(out[[PROBABILITY_COL]]).mark_bar().encode(
            x=alt.X(f"{PROBABILITY_COL}:Q", bin=alt.Bin(maxbins=30), title="Failure probability"),
            y=alt.Y("count():Q", title="Rows"),
        ).properties(height=220)
        st.altair_chart(hist, width="stretch")
        st.dataframe(out.sort_values(PROBABILITY_COL, ascending=False).head(100), width="stretch")
        st.download_button("Download predictions (CSV)", out.to_csv(index=False), "pumpsensor_predictions.csv", "text/csv", type="primary")


def render_source_health() -> None:
    """Health of the raw Parquet data source, as reported by the authenticated API."""
    theme.title("Raw data source (Flask API)")
    listing = raw_file_list()
    if "error" in listing:
        st.error(listing["error"])
        return
    theme.kpi_row([
        ("Source health", listing["source_health"], f"{listing['usable_files']}/{listing['file_count']} files readable"),
        ("Rows", f"{listing['total_rows']:,}", "all raw files"),
        ("Breakdown events", str(listing["total_events"]), "whole dataset"),
        ("Discovery time", f"{listing['response_ms']:.0f} ms", f"round trip {listing['latency_ms']:.0f} ms"),
    ])
    table = pd.DataFrame(listing["files"])
    wanted = ["file", "rows", "ts_min", "ts_max", "events", "gap_from_previous_min", "status", "error"]
    status_table(table[[c for c in wanted if c in table.columns]], height=min(80 + 36 * len(table), 560))


def tab_health() -> None:
    render_source_health()
    paths = model_paths()
    if not paths["artifact"].exists():
        st.info("No trained model yet. Open **Train / Compare Models**.")
    else:
        render_model_results(read_json(paths["metadata"]), read_json(paths["metrics"]))

    theme.title("Files and services")
    api = api_status()
    rows = [{"component": "Flask API", "status": "OK" if api["online"] else "FAIL",
             "detail": f"{ac.api_url()} · {api['latency_ms']} ms" if api["online"] else (api.get("error") or "offline")}]
    for label, path in [("Processed data (Run Pipeline)", PROCESSED_CSV), ("Training data", TRAIN_CSV),
                        ("Model artifact", paths["artifact"]), ("Model metadata", paths["metadata"]),
                        ("Evaluation metrics", paths["metrics"])]:
        rows.append({"component": label, "status": "OK" if path.exists() else "WARN",
                     "detail": f"{path.name} · {path.stat().st_size / 1_048_576:.2f} MB" if path.exists() else f"{path.name} not created yet"})
    status_table(pd.DataFrame(rows))

    log_path = ML_LOG_DIR / "ml_training.log"
    if log_path.exists():
        with st.expander("Training log (last 100 lines)"):
            st.code("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]), language="text")


def page_train() -> None:
    st.title("Train / Compare Models")
    st.caption("Authenticated Flask API  →  enough chronological raw files  →  ETL + 24 h target  →  train & compare  →  best model saved")
    tab_train()


def page_phase03() -> None:
    render_phase03_view()


def page_manual() -> None:
    st.title("Manual Prediction")
    st.caption("Uses the saved model and its saved preprocessing. Nothing is retrained here.")
    tab_manual()


def page_csv() -> None:
    st.title("CSV Prediction")
    st.caption("Upload sensor readings and score them with the saved model. Nothing is retrained here.")
    tab_csv()


def page_health() -> None:
    st.title("Model Health / Reports")
    st.caption("Raw data source, chosen model, held-out performance and file status.")
    tab_health()


PAGE_FUNCTIONS = {
    "Run Pipeline": page_run_pipeline,
    "Run History": page_run_history,
    "Train / Compare Models": page_train,
    "Deep Learning / Phase-03": page_phase03,
    "Manual Prediction": page_manual,
    "CSV Prediction": page_csv,
    "Model Health / Reports": page_health,
}

try:
    PAGE_FUNCTIONS[page]()
except Exception as exc:
    st.error("The selected page hit an unexpected error.")
    st.exception(exc)

st.divider()
st.caption("PumpSensor · Industrial Machine Failure Prediction System")
