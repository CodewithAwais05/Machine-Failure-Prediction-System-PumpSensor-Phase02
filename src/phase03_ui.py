
"""Streamlit view for Phase-03 PyTorch model training and inference."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import config, neural_ui, sensor_labels, hero3d
from src.phase03_ml import (
    ARCHITECTURES,
    PHASE03_DIR,
    TrainingConfig,
    list_models,
    load_model,
    predict_rows,
    prepare_data,
    train_model,
)


@st.cache_data(show_spinner=False)
def _dataset_info(path: str, mtime: float) -> dict:
    del path, mtime
    data = prepare_data()

    return {
        "rows": len(data["frame"]),
        "features": data["features"],
        "details": data["details"],
        "medians": (
            data["frame"][data["features"]]
            .median(numeric_only=True)
            .fillna(0)
            .to_dict()
        ),
    }


def _plot_curve(
    points: dict,
    x_key: str,
    y_key: str,
    title: str,
    label: str,
) -> None:
    """Safely plot ROC or precision-recall curves."""

    x = points.get(x_key, [])
    y = points.get(y_key, [])

    if x is None or y is None:
        st.info(f"{title} is unavailable for this model.")
        return

    # Convert values to arrays for reliable length checking.
    try:
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        st.warning(f"{title} contains invalid curve data.")
        return

    if len(x) == 0 or len(y) == 0:
        st.info(
            f"{title} is undefined because the held-out partition "
            "does not contain sufficient class information."
        )
        return

    # sklearn's precision_recall_curve can return one extra
    # precision value compared with recall.
    # Align both arrays without changing the stored metrics.
    common_length = min(len(x), len(y))
    x = x[:common_length]
    y = y[:common_length]

    if common_length == 0:
        st.info(f"{title} cannot be plotted.")
        return

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(x, y, label=label)

    if title == "ROC curve":
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Chance",
        )

    ax.set(
        xlabel=x_key.upper(),
        ylabel=y_key.upper(),
        title=title,
    )

    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()

    st.pyplot(
        fig,
        alt=f"{title} for the selected model on the chronological test set",
    )

    plt.close(fig)


def _render_metrics(metadata: dict) -> None:
    models = metadata.get("metrics", {})

    if not models:
        return

    table_rows = []

    for name, metrics in models.items():
        table_rows.append({
            "Model": name,
            "PR-AUC": metrics.get("pr_auc"),
            "Recall": metrics.get("recall"),
            "Precision": metrics.get("precision"),
            "F1": metrics.get("f1"),
            "Accuracy": metrics.get("accuracy"),
            "ROC-AUC": metrics.get("roc_auc"),
            "Test rows": metrics.get("test_rows"),
            "Training seconds": metrics.get("training_seconds"),
            "Inference seconds": metrics.get("inference_seconds"),
        })

    st.markdown("#### Held-out test comparison")

    st.caption(
        "All rows use the same chronological split and the same test "
        "timestamps for this run. PR-AUC and recall are the primary "
        "measures for this imbalanced target."
    )

    st.dataframe(
        pd.DataFrame(table_rows).sort_values(
            ["PR-AUC", "Recall"],
            ascending=False,
            na_position="last",
        ),
        hide_index=True,
        width="stretch",
        alt=(
            "Held-out precision, recall, PR-AUC, accuracy "
            "and timing by model"
        ),
    )

    names = list(models)

    selected = st.selectbox(
        "Model evaluation",
        names,
        key="p03_evaluation_model",
    )

    metric = models[selected]

    cols = st.columns(6)

    for col, key, label in zip(
        cols,
        ("precision", "recall", "f1", "accuracy", "roc_auc", "pr_auc"),
        ("Precision", "Recall", "F1", "Accuracy", "ROC-AUC", "PR-AUC"),
    ):
        value = metric.get(key)

        col.metric(
            label,
            "—" if value is None else f"{value:.3f}",
        )

    c1, c2 = st.columns(2)

    with c1:
        _plot_curve(
            metric.get("roc_curve", {}),
            "fpr",
            "tpr",
            "ROC curve",
            selected,
        )

    with c2:
        _plot_curve(
            metric.get("pr_curve", {}),
            "recall",
            "precision",
            "Precision-recall curve",
            selected,
        )

    cm = np.asarray(
        metric.get("confusion_matrix", [[0, 0], [0, 0]])
    )

    st.markdown(
        "##### Confusion matrix · rows are actual, columns are predicted"
    )

    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual healthy", "Actual warning"],
            columns=["Predicted healthy", "Predicted warning"],
        ),
        alt="Confusion matrix for the selected model",
        width="content",
    )


def render_phase03_view() -> None:
    st.title("Deep learning / Phase-03", anchor=False)
    from src.theme import PALETTES, DEFAULT_THEME, resolve
    active_theme = resolve(st.session_state.get("theme_name", DEFAULT_THEME))
    hero3d.render(palette=PALETTES[active_theme], page="phase03", height=390)
    neural_ui.architecture_diagram()

    st.caption(
        "CPU-first ANN, DNN, and LSTM training using the Phase-02 "
        "24-hour early-warning label and chronological partitions."
    )

    try:
        data_mtime = (
            config.TRAIN_CSV.stat().st_mtime
            if config.TRAIN_CSV.exists()
            else 0.0
        )

        info = _dataset_info(str(config.TRAIN_CSV), data_mtime)

    except Exception as exc:
        st.error(
            f"Phase-03 needs valid Phase-02 processed training data: {exc}",
            title="Dataset unavailable",
        )
        return

    device = "CPU"

    with st.container(horizontal=True):
        st.metric(
            "PyTorch",
            __import__("torch").__version__,
            border=True,
        )

        st.metric("Training device", device, border=True)

        st.metric(
            "Training rows",
            f"{info['rows']:,}",
            border=True,
        )

        st.metric(
            "Sensor features",
            str(len(info["features"])),
            border=True,
        )

    detail = info["details"]

    st.caption(
        f"Target: `{detail['target']}` · "
        f"{detail['horizon_minutes'] // 60} h horizon · "
        f"chronological validation and event-based test · "
        f"test begins {detail['test_start']}"
    )

    st.markdown("### Train and compare")

    with st.form("phase03_train_form", border=True):

        c1, c2, c3 = st.columns(3)

        with c1:
            architecture = st.selectbox(
                "Neural architecture",
                ARCHITECTURES,
                help=(
                    "ANN uses one dense hidden layer; DNN uses the "
                    "configured dense depth; LSTM consumes trailing "
                    "sensor windows."
                ),
            )

            hidden_units = st.selectbox(
                "Hidden units",
                [16, 32, 64, 128],
                index=2,
            )

            hidden_layers = st.slider(
                "DNN / LSTM layers",
                1,
                3,
                2,
            )

        with c2:
            epochs = st.slider(
                "Maximum epochs",
                3,
                60,
                20,
            )

            batch_size = st.selectbox(
                "Batch size",
                [64, 128, 256, 512],
                index=2,
            )

            learning_rate = st.select_slider(
                "Learning rate",
                [0.0001, 0.0003, 0.001, 0.003],
                value=0.001,
            )

        with c3:
            dropout = st.slider(
                "Dropout",
                0.0,
                0.5,
                0.2,
                0.05,
            )

            patience = st.slider(
                "Early stopping patience",
                2,
                12,
                5,
            )

            sequence_length = st.selectbox(
                "LSTM sequence length",
                [6, 12, 24, 48],
                index=1,
                help=(
                    "Number of trailing, same-partition sensor "
                    "rows per LSTM example."
                ),
            )

        submitted = st.form_submit_button(
            "Train selected model + compare baselines",
            type="primary",
            width="stretch",
        )

    if submitted:

        cfg = TrainingConfig(
            architecture=architecture,
            hidden_units=hidden_units,
            hidden_layers=hidden_layers,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            sequence_length=sequence_length,
        )

        progress = st.progress(
            0,
            text="Preparing chronological data and train-only preprocessing…",
        )

        status = st.empty()

        try:
            status.info(
                "Training neural model with validation-based early stopping. "
                "Classical baselines will use the same partitions."
            )

            def update_progress(
                epoch: int,
                maximum: int,
                train_loss: float,
                val_loss: float,
            ) -> None:

                progress.progress(
                    min(epoch / maximum, 0.98),
                    text=(
                        f"Epoch {epoch}/{maximum} · "
                        f"train loss {train_loss:.4f} · "
                        f"validation loss {val_loss:.4f}"
                    ),
                )

            result = train_model(
                cfg,
                progress_callback=update_progress,
            )

            st.session_state["phase03_result"] = result

            progress.progress(
                100,
                text=f"Training complete · {result['version']}",
            )

            status.success(
                f"Saved version `{result['version']}` · "
                f"best epoch {result['history'][-1]['epoch']} · CPU"
            )

        except Exception as exc:
            progress.empty()

            st.error(
                f"Training could not complete: {exc}",
                title="Training failed",
            )

    models = list_models()

    if models:

        st.markdown("### Model versions")

        chosen = st.selectbox(
            "Saved Phase-03 model",
            models,
            format_func=lambda item: (
                f"{item['version']} · {item['architecture']}"
            ),
            key="phase03_model_version",
        )

        st.caption(
            f"Artifact directory: `{chosen['path']}` · "
            f"created {chosen['created_at']}"
        )

        metadata_path = (
            PHASE03_DIR / chosen["version"] / "metadata.json"
        )

        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

        except (OSError, ValueError):
            metadata = {}

        if metadata:

            comparable = dict(metadata.get("metrics", {}))

            signature = (
                metadata.get("dataset", {}).get("data_fingerprint"),
                metadata.get("dataset", {}).get("target_mode"),
                metadata.get("dataset", {}).get("horizon_minutes"),
                metadata.get("dataset", {}).get("test_evaluation_start"),
                metadata.get("config", {}).get("sequence_length"),
                tuple(metadata.get("features", [])),
            )

            for candidate in models:

                candidate_signature = (
                    candidate.get("dataset", {}).get("data_fingerprint"),
                    candidate.get("dataset", {}).get("target_mode"),
                    candidate.get("dataset", {}).get("horizon_minutes"),
                    candidate.get("dataset", {}).get("test_evaluation_start"),
                    candidate.get("sequence_length"),
                    tuple(candidate.get("features", [])),
                )

                arch = candidate.get("architecture")

                if (
                    candidate_signature == signature
                    and arch != metadata.get("architecture")
                ):

                    if arch in candidate.get("metrics", {}):
                        comparable[arch] = candidate["metrics"][arch]

            comparison_metadata = {
                **metadata,
                "metrics": comparable,
            }

            _render_metrics(comparison_metadata)

            missing_architectures = (
                set(ARCHITECTURES)
                - {
                    name
                    for name in comparable
                    if name in ARCHITECTURES
                }
            )

            if missing_architectures:
                st.info(
                    "Cross-architecture comparison includes the "
                    "matching saved runs. Train "
                    + ", ".join(sorted(missing_architectures))
                    + " with the same LSTM sequence length "
                    "to complete the neural comparison."
                )

            history = metadata.get("history", [])

            if history:

                st.markdown("#### Training and validation loss")

                hist = pd.DataFrame(history).set_index("epoch")

                st.line_chart(
                    hist[["train_loss", "val_loss"]],
                    alt=(
                        "Training and validation loss by epoch; "
                        "early stopping selects the lowest validation loss"
                    ),
                )

            with st.expander("Training configuration and split details"):
                st.json({
                    "config": metadata.get("config"),
                    "dataset": metadata.get("dataset"),
                    "features": metadata.get("features"),
                })

    else:
        st.info(
            "No Phase-03 artifacts are saved yet. Train an ANN, DNN, "
            "or LSTM above to create a versioned model."
        )

    if models:

        st.markdown("### Sensor prediction")

        chosen = st.session_state.get(
            "phase03_model_version",
            models[0],
        )

        model_path = chosen["path"]
        arch = chosen["architecture"]

        if arch == "LSTM":

            lstm_metadata_path = (
                PHASE03_DIR / chosen["version"] / "metadata.json"
            )

            try:
                lstm_metadata = json.loads(
                    lstm_metadata_path.read_text(encoding="utf-8")
                )

                sequence_length = int(
                    lstm_metadata["config"]["sequence_length"]
                )

            except (OSError, ValueError, KeyError, TypeError):
                sequence_length = 12

            st.caption(
                f"LSTM scoring needs at least {sequence_length} "
                "chronological rows per pump. Upload a CSV with "
                "those sensor columns."
            )

            uploaded = st.file_uploader(
                "Sensor history CSV",
                type=["csv"],
                key="phase03_lstm_upload",
            )

            if uploaded is not None and st.button(
                "Score sensor history",
                key="phase03_lstm_score",
            ):

                try:
                    rows = pd.read_csv(uploaded)

                    probability = predict_rows(
                        model_path,
                        rows,
                    )

                    output = rows.iloc[
                        len(rows) - len(probability):
                    ].copy()

                    output["failure_probability"] = probability

                    output["warning_class"] = np.where(
                        probability >= 0.5,
                        "WARNING",
                        "NORMAL",
                    )

                    st.dataframe(
                        output.tail(100),
                        width="stretch",
                        alt=(
                            "Uploaded sensor rows with predicted "
                            "failure probabilities"
                        ),
                    )

                    st.download_button(
                        "Download scored rows",
                        output.to_csv(index=False),
                        "phase03_predictions.csv",
                        "text/csv",
                    )

                except Exception as exc:
                    st.error(
                        f"Could not score this file: {exc}",
                        title="Prediction failed",
                    )

        else:

            medians = info["medians"]
            features = info["features"]

            with st.form("phase03_sensor_form"):

                values: dict[str, float] = {}

                cols = st.columns(3)

                for idx, feature in enumerate(features):

                    with cols[idx % 3]:

                        values[feature] = st.number_input(
                            sensor_labels.sensor_label_with_id(feature),
                            value=float(
                                medians.get(feature, 0.0)
                            ),
                            format="%.5f",
                            key=f"phase03_sensor_{feature}",
                        )

                submitted_prediction = st.form_submit_button(
                    "Predict failure probability"
                )

            if submitted_prediction:

                try:
                    probability = float(
                        predict_rows(
                            model_path,
                            pd.DataFrame([values]),
                        )[0]
                    )

                    if probability >= 0.5:
                        st.warning(
                            f"WARNING · estimated failure probability "
                            f"{probability:.1%}"
                        )
                    else:
                        st.success(
                            f"NORMAL · estimated failure probability "
                            f"{probability:.1%}"
                        )

                except Exception as exc:
                    st.error(
                        f"Could not score sensor values: {exc}",
                        title="Prediction failed",
                    )

            uploaded = st.file_uploader(
                "Batch sensor CSV",
                type=["csv"],
                key="phase03_tabular_upload",
            )

            if uploaded is not None and st.button(
                "Score CSV batch",
                key="phase03_tabular_score",
            ):

                try:
                    rows = pd.read_csv(uploaded)

                    probability = predict_rows(
                        model_path,
                        rows,
                    )

                    rows["failure_probability"] = probability

                    rows["warning_class"] = np.where(
                        probability >= 0.5,
                        "WARNING",
                        "NORMAL",
                    )

                    st.dataframe(
                        rows,
                        width="stretch",
                        alt=(
                            "Batch sensor predictions with failure "
                            "probabilities and warning classes"
                        ),
                    )

                    st.download_button(
                        "Download scored CSV",
                        rows.to_csv(index=False),
                        "phase03_predictions.csv",
                        "text/csv",
                    )

                except Exception as exc:
                    st.error(
                        f"Could not score this file: {exc}",
                        title="Prediction failed",
                    )
