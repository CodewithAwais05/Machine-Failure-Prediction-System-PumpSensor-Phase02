"""PumpSensor | Phase 02 Streamlit application.

Run from the project root:
    python -m streamlit run app.py

Main menu (home page)
  01 · Run Pipeline        every run extracts a different window of Parquet
                           partitions through the Flask API, then cleans,
                           validates and explores it (ETL + EDA). The health of
                           every extract request is shown.
  02 · Train & Predict     trains and compares several scikit-learn models on the
                           data of the latest run, shows the comparison and the
                           chosen best model, then predicts failure risk from a
                           manual sensor input or an uploaded CSV file.

Nothing here is simulated: health values come from real API responses and the
saved model files.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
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
from src.ml.errors import ModelArtifactError, PredictionInputError  # noqa: E402
from src.ml.logging_utils import LOGGER_ROOT, configure_logging  # noqa: E402
from src.ml.models import available_models  # noqa: E402
from src.ml.persist import load_artifact  # noqa: E402
from src.ml.predict import PREDICTION_COL, PROBABILITY_COL, PumpFailurePredictor  # noqa: E402
from src.ml.settings import TrainConfig  # noqa: E402
from src.ml.train import train_and_evaluate  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402

APP_TITLE = "PumpSensor Predictive Maintenance"
HORIZON_H = HORIZON_MIN // 60
LAST_TRAINING_FILE = ac.STATE_DIR / "last_training.json"
MIN_EVENTS = 4  # failure events needed to train AND cross-validate (3 train + 1 test)

STATUS_ICON = {
    "OK": "🟢", "HEALTHY": "🟢", "WARN": "🟡", "DEGRADED": "🟡", "FAIL": "🔴", "FAILED": "🔴", "NONE": "⚪",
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
    return SENSOR_LABELS.get(column, column)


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


@st.cache_data(ttl=30, show_spinner=False)
def partition_list() -> dict:
    """Partitions served by the API (needs the key). Returns {partitions|error}."""
    try:
        boot_api()
        return {"partitions": ac.check_auth()["partitions"]}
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
        raise ModelArtifactError("No trained model found. Open 'Train & Compare' and train a model first.")
    predictor = get_predictor(str(paths["artifact"]), paths["artifact"].stat().st_mtime)
    metadata = read_json(paths["metadata"]) or load_artifact(paths["artifact"]).metadata
    return predictor, metadata, read_json(paths["metrics"])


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

st.session_state.setdefault("workflow", "home")

with st.sidebar:
    theme.sidebar_brand(APP_TITLE, status="Phase 02")
    st.markdown("### Navigation")
    if st.button("⌂  Main menu", width="stretch", key="go_home"):
        st.session_state["workflow"] = "home"
        st.rerun()
    st.divider()
    st.markdown("### Appearance")
    st.selectbox(
        "Theme", theme.THEME_ORDER, index=theme.THEME_ORDER.index(current_theme),
        format_func=theme.LABELS.get, key="theme_name", label_visibility="collapsed",
    )
    theme.swatches(current_theme)
    st.divider()
    st.markdown("### Live status")
    _health = api_status()
    st.caption(f"{'🟢' if _health['online'] else '🔴'} Flask API · {'online' if _health['online'] else 'offline'}")
    st.caption(f"{'🟢' if PROCESSED_CSV.exists() else '⚪'} Processed data")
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
    last_extract = ac.load_last_report()
    if last_train and last_extract:
        fresh = last_train.get("extract_run_id") == last_extract.get("run_id")
        checks.append({
            "check": "Model uses the latest extract", "status": "OK" if fresh else "WARN",
            "detail": ("trained on the latest extract" if fresh else
                       f"trained on {', '.join(last_train.get('window', []))}; the latest pipeline run used "
                       f"{', '.join(last_extract.get('window', []))} - retrain to use it"),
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
        st.info("Run the pipeline first (tab **Run**). Every run extracts a different set of Parquet files.")
        return None
    return etl["result"]


def run_pipeline_from_api(months: int, mode: str, custom: list[str], min_events: int, inject: bool, level: float) -> None:
    status = st.status("Running pipeline …", expanded=True)
    bar = status.progress(0.0, text="Starting …")
    finished = False
    try:
        def on_progress(frac: float, text: str) -> None:
            bar.progress(min(max(frac, 0.0), 1.0) * 0.7, text=text)

        raw, report = ac.extract_via_api(months=months, mode=mode, custom=custom, min_events=min_events, progress=on_progress)
        status.write(
            f"✅ Extracted **{report['rows']:,}** rows from Parquet files "
            f"**{', '.join(report['window'])}** · health **{report['overall_health']}**"
        )
        bar.progress(0.75, text="Cleaning, Pydantic validation and feature engineering …")
        result = run_pipeline(save=False, inject_noise=inject, noise_level=level, make_figs=False, raw_df=raw)
        final = result["final"]
        if not inject:  # dirty-data demo must never overwrite the clean training data
            PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
            final.to_csv(PROCESSED_CSV, index=False)
            processed_summary.clear()
            sample_rows.clear()
        bar.progress(1.0, text="Done")
        status.write(f"✅ ETL finished · {len(final):,} rows × {final.shape[1]} columns"
                     + ("" if not inject else " (dirty-data demo: processed file NOT overwritten)"))
        status.update(label="Pipeline finished", state="complete", expanded=False)
        st.session_state["etl"] = {"result": result, "extract": report, "inject": inject}
        st.session_state["etl_goto"] = "Extraction Health"
        finished = True
    except ac.ApiError as exc:
        status.update(label="Extraction failed", state="error")
        st.error(f"API problem: {exc}")
    except Exception as exc:
        status.update(label="Pipeline failed", state="error")
        st.error(f"Pipeline failed: {exc}")
        st.exception(exc)
    if finished:
        st.rerun()  # jump to the Extraction Health tab (see page_etl_workflow)


def tab_run() -> None:
    parts = partition_list()
    if "error" in parts:
        st.error(parts["error"])
        st.info(
            "Set `PUMPSENSOR_API_KEY` in the `.env` file (local) or in the app secrets (cloud). "
            "The Flask API is started automatically when `PUMPSENSOR_API_URL` is local; otherwise start it with "
            "`python -m src.api`."
        )
        return
    partitions = parts["partitions"]
    labels = [f"{p['year']}-{int(p['month']):02d}" for p in partitions]

    with st.container(border=True):
        st.markdown("#### Extraction plan")
        c1, c2, c3 = st.columns(3)
        mode = c1.selectbox("Window selection", list(ac.MODES), format_func=ac.MODES.get, key="etl_mode")
        months = c2.number_input(
            "Months per run", 1, len(partitions), min(3, len(partitions)), 1, key="etl_months",
            disabled=mode in ("all", "custom"),
        )
        min_events = c3.number_input(
            "Min. breakdown events", 0, 7, MIN_EVENTS, 1, key="etl_min_events", disabled=mode == "custom",
            help="The window grows with neighbouring months until it holds this many failures. "
                 "Training and cross-validation need at least 4.",
        )
        custom = st.multiselect("Months", labels, default=labels[:2], key="etl_custom") if mode == "custom" else []
        with st.expander("Cleaning demonstration (optional)"):
            inject = st.toggle("Simulate dirty data", value=False, key="inject_dirty",
                               help="Demo only: injects corruption into the extracted data. The clean training file is not overwritten.")
            level = st.slider("Noise intensity", 0.5, 3.0, 1.0, 0.1, key="noise_level")

        try:
            nxt = ac.preview_window(partitions, int(months), mode, custom)
            files = [p.get("file", "") for p in nxt]
            nxt_labels = [f"{p['year']}-{int(p['month']):02d}" for p in nxt]
            st.caption(f"Next run uses **{', '.join(nxt_labels)}** "
                       f"({sum(int(p.get('rows', 0)) for p in nxt):,} rows) · files: " + " · ".join(f"`{f}`" for f in files)
                       + ("" if mode != "random" else "  (random: the actual window is drawn when you press run)"))
        except ac.ApiError as exc:
            st.warning(str(exc))

        if st.button("▶  Run pipeline with new Parquet files", type="primary", width="stretch", key="run_etl"):
            run_pipeline_from_api(int(months), mode, custom, int(min_events), bool(inject), float(level))

    if not st.session_state.get("etl"):
        last = ac.load_last_report()
        if last:
            st.info(f"Last extraction on disk: run {last['run_id']} · {', '.join(last['window'])} · "
                    f"{badge(last['overall_health'])}. Run the pipeline to explore it in this session.")


def tab_extraction_health() -> None:
    etl = st.session_state.get("etl")
    report = etl["extract"] if etl else ac.load_last_report()
    if not report:
        st.info("No extraction has run yet.")
        return
    comp = report["completeness"]
    theme.kpi_row([
        ("Extract health", report["overall_health"], f"run {report['run_id']}"),
        ("Parquet files used", str(len(report["window"])), " · ".join(report["window"])),
        ("Rows received", f"{report['rows']:,}", f"{comp:.1%} of {report['rows_expected']:,} expected"),
        ("Requests", f"{report['requests_total'] - report['requests_failed'] - report['requests_warn']}/{report['requests_total']} OK",
         f"{report['requests_warn']} warn · {report['requests_failed']} failed"),
        ("Avg latency", f"{report['avg_latency_ms']:.0f} ms", f"{report['payload_mb']:.1f} MB in {report['duration_s']:.1f} s"),
    ])
    if report.get("auto_extended_with"):
        st.warning(
            f"The window was extended with {', '.join(report['auto_extended_with'])} because the chosen months held "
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


def tab_history() -> None:
    history = ac.load_state().get("history", [])
    if not history:
        st.info("No runs recorded yet.")
        return
    frame = pd.DataFrame(history[::-1])
    frame["window"] = frame["window"].map(lambda w: ", ".join(w))
    frame = frame.rename(columns={"overall_health": "status"})
    st.caption("Every run is recorded, so you can see that each one used different Parquet files.")
    status_table(frame)


def page_etl_workflow() -> None:
    st.title("Run Pipeline")
    st.caption("Flask API  →  Parquet partitions  →  Extract  →  Clean  →  Validate  →  Transform  →  Explore")
    sections = ["Run", "Extraction Health", "ETL & EDA", "Before vs After", "Data & Report", "Run History"]
    if st.session_state.get("etl_goto"):
        st.session_state["etl_section"] = st.session_state.pop("etl_goto")
    st.session_state.setdefault("etl_section", "Run")
    section = st.radio("Sections", sections, horizontal=True, label_visibility="collapsed", key="etl_section")
    st.divider()
    {"Run": tab_run, "Extraction Health": tab_extraction_health, "ETL & EDA": tab_eda,
     "Before vs After": tab_before_after, "Data & Report": tab_report, "Run History": tab_history}[section]()


# -----------------------------------------------------------------------------
# Workflow 02 · Train, compare, predict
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


def tab_train() -> None:
    summary = processed_summary(str(PROCESSED_CSV), PROCESSED_CSV.stat().st_mtime) if PROCESSED_CSV.exists() else {}
    last_extract = ac.load_last_report()

    theme.title("Training data")
    if not summary or "error" in summary:
        st.error("No processed dataset yet. Open **Run Pipeline** from the main menu and run it first - "
                 "the models train on the data of the latest run.")
        return
    ok_events = summary["events"] >= MIN_EVENTS
    theme.kpi_row([
        ("Source", "Flask API → Parquet", f"run {last_extract.get('run_id', '—')}"),
        ("Parquet files", ", ".join(last_extract.get("window", [])) or "—", f"extract {last_extract.get('overall_health', '—')}"),
        ("Rows", f"{summary['rows']:,}", "processed dataset"),
        ("Breakdown events", str(summary["events"]), "needs at least 4 for CV"),
        ("Failure-window rate", f"{summary['positive_rate']:.2%}", "share of positive rows"),
    ])
    if not ok_events:
        st.warning(f"Only {summary['events']} breakdown event(s) in this data: training cannot cross-validate. "
                   "Run the pipeline again with more months or a higher minimum number of events.")

    defaults = TrainConfig()
    with st.form("train_form"):
        selected = st.multiselect("Models to compare", available_models(),
                                  default=[m for m in defaults.models if m in available_models()])
        c1, c2, c3, c4 = st.columns(4)
        cv_folds = c1.number_input("CV folds", 2, 5, int(defaults.cv_folds))
        n_iter = c2.number_input("Search candidates", 1, 20, int(defaults.n_iter))
        stride = c3.number_input("Search stride", 1, 20, int(defaults.search_stride), help="Use every N-th training row during the search (speed).")
        recall_target = c4.slider("Recall target", 0.30, 0.95, 0.60, 0.05,
                                  help="The alert threshold is the most precise one that still reaches this recall on out-of-fold "
                                       "training predictions. 0.90 usually forces a threshold near 0 (everything flagged).")
        go = st.form_submit_button("🚀  Train, compare and choose the best model", type="primary", width="stretch")

    if go:
        if not selected:
            st.error("Select at least one model.")
        elif not ok_events:
            st.error("Not enough breakdown events to train. See the warning above.")
        else:
            cfg = TrainConfig(data_path=PROCESSED_CSV, model_dir=ML_MODEL_DIR, models=list(selected), cv_folds=int(cv_folds),
                              n_iter=int(n_iter), search_stride=int(stride), recall_target=float(recall_target))
            status = st.status("Training models …", expanded=True)
            holder = status.empty()
            configure_logging(ML_LOG_DIR / "ml_training.log")
            handler = _UiLogHandler(holder)
            logging.getLogger(LOGGER_ROOT).addHandler(handler)
            started = time.perf_counter()
            try:
                result = train_and_evaluate(cfg)
                LAST_TRAINING_FILE.parent.mkdir(parents=True, exist_ok=True)
                LAST_TRAINING_FILE.write_text(json.dumps({
                    "trained_at_utc": result["metadata"].get("trained_at_utc"),
                    "extract_run_id": last_extract.get("run_id"), "window": last_extract.get("window", []),
                    "recall_target": float(recall_target), "seconds": round(time.perf_counter() - started, 1),
                }, indent=2), encoding="utf-8")
                get_predictor.clear()
                status.update(label=f"Training finished in {time.perf_counter() - started:.0f} s · best: "
                                    f"{result['metadata'].get('model_label')}", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Training failed", state="error")
                st.error(f"Training failed: {exc}")
                st.exception(exc)
            finally:
                logging.getLogger(LOGGER_ROOT).removeHandler(handler)

    paths = model_paths()
    if paths["artifact"].exists() and paths["metadata"].exists():
        st.divider()
        render_model_results(read_json(paths["metadata"]), read_json(paths["metrics"]))
    else:
        st.info("No trained model yet. Press the button above.")


def _model_banner(metadata: dict) -> None:
    last = read_json(LAST_TRAINING_FILE)
    st.caption(
        f"Predicting with **{metadata.get('model_label', 'model')}** (best of the comparison) · "
        f"trained on {', '.join(last.get('window', [])) or 'saved data'} · "
        f"horizon: next {HORIZON_H} h · model estimate, not a safety guarantee"
    )


def _default_threshold(metadata: dict) -> float:
    saved = safe_float(metadata.get("decision_threshold"), 0.5)
    return saved if saved >= 0.01 else 0.5


def tab_manual() -> None:
    try:
        predictor, metadata, _ = get_model_bundle()
    except Exception as exc:
        st.warning(str(exc))
        return
    _model_banner(metadata)
    columns = predictor.input_columns
    samples = sample_rows(str(PROCESSED_CSV), PROCESSED_CSV.stat().st_mtime, tuple(columns)) if PROCESSED_CSV.exists() else {}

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

    template = pd.DataFrame(columns=columns)
    if PROCESSED_CSV.exists():
        samples = sample_rows(str(PROCESSED_CSV), PROCESSED_CSV.stat().st_mtime, tuple(columns))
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


def tab_health() -> None:
    paths = model_paths()
    if not paths["artifact"].exists():
        st.info("No trained model yet.")
        return
    metadata, metrics = read_json(paths["metadata"]), read_json(paths["metrics"])
    render_model_results(metadata, metrics)

    theme.title("Files and services")
    api = api_status()
    rows = [{"component": "Flask API", "status": "OK" if api["online"] else "FAIL",
             "detail": f"{ac.api_url()} · {api['latency_ms']} ms" if api["online"] else (api.get("error") or "offline")}]
    for label, path in [("Processed dataset", PROCESSED_CSV), ("Model artifact", paths["artifact"]),
                        ("Model metadata", paths["metadata"]), ("Evaluation metrics", paths["metrics"])]:
        rows.append({"component": label, "status": "OK" if path.exists() else "FAIL",
                     "detail": f"{path.name} · {path.stat().st_size / 1_048_576:.2f} MB" if path.exists() else f"{path.name} missing"})
    status_table(pd.DataFrame(rows))

    log_path = ML_LOG_DIR / "ml_training.log"
    if log_path.exists():
        with st.expander("Training log (last 100 lines)"):
            st.code("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]), language="text")


def page_model_workflow() -> None:
    st.title("Train Model & Predict")
    st.caption("Latest pipeline data  →  Train & compare models  →  Best model  →  Predict")
    sections = ["1 · Train & Compare", "2 · Manual Prediction", "3 · CSV Prediction", "4 · Model Health"]
    section = st.radio("Sections", sections, horizontal=True, label_visibility="collapsed", key="model_section")
    st.divider()
    {sections[0]: tab_train, sections[1]: tab_manual, sections[2]: tab_csv, sections[3]: tab_health}[section]()


# -----------------------------------------------------------------------------
# Main menu
# -----------------------------------------------------------------------------
def page_home() -> None:
    theme.banner(APP_TITLE, "PHASE 02",
                 subtitle="Extract sensor data through the Flask API, run ETL and EDA, then train, compare and use failure-risk models.")
    api = api_status()
    last = ac.load_last_report()
    paths = model_paths()
    metadata = read_json(paths["metadata"]) if paths["artifact"].exists() else {}
    metrics = read_json(paths["metrics"]) if metadata else {}
    health = worst([c["status"] for c in model_health(metadata, metrics)]) if metadata else "NONE"

    theme.kpi_row([
        ("Flask API", "ONLINE" if api["online"] else "OFFLINE", f"{api['latency_ms']} ms" if api["online"] else "start with python -m src.api"),
        ("Latest extract", last.get("overall_health", "NONE"), (", ".join(last.get("window", [])) or "no run yet")),
        ("Best model", metadata.get("model_label", "not trained"), f"version {metadata.get('model_version', '—')}" if metadata else "train in option 02"),
        ("Model health", health, "from saved evaluation" if metadata else "—"),
    ])
    st.markdown("## Choose what to do")
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("### 01  ·  Run Pipeline")
        st.write("Every run extracts a **different window of Parquet files** through your Flask API, then cleans, validates and "
                 "explores it, so ETL and EDA change from run to run.")
        st.markdown("- Rotating / random / custom Parquet windows\n- Health of every extract request\n"
                    "- Cleaning, Pydantic validation, features\n- EDA and before / after comparison")
        if st.button("Open Run Pipeline  →", key="open_etl", type="primary", width="stretch"):
            st.session_state["workflow"] = "etl"
            st.rerun()
    with right, st.container(border=True):
        st.markdown("### 02  ·  Train Model & Predict")
        st.write("Train several models on the latest run's data, compare them, let the app pick the best one, then predict "
                 "from manual sensor input or an uploaded CSV file.")
        st.markdown("- Model comparison and chosen best model\n- Model health checks\n"
                    "- Manual sensor-input prediction\n- CSV batch prediction")
        if st.button("Open Train & Predict  →", key="open_model", type="primary", width="stretch"):
            st.session_state["workflow"] = "model"
            st.rerun()
    st.divider()
    st.caption("Flask API → Parquet files → ETL & EDA → processed data → model comparison → best model → predictions")


try:
    workflow = st.session_state.get("workflow", "home")
    {"home": page_home, "etl": page_etl_workflow, "model": page_model_workflow}.get(workflow, page_home)()
except Exception as exc:
    st.error("The selected page hit an unexpected error.")
    st.exception(exc)

st.divider()
st.caption("PumpSensor · Industrial Machine Failure Prediction System")
