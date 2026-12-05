import pandas as pd

from src.config import (
    TIME_COL,
    STATUS_COL,
    RAW_CSV,
    SENSOR_COLS,
    ENGINEERED_NUMERIC_COLS,
    TARGET,
)

from src.extract import ensure_dataset, extract_csv, validate_raw_frame
from src.clean import clean_data
from src.schemas import validate_dataframe
from src.features import engineer_features
from src import eda
from src.load import load_to_db


def run_pipeline(
    source=RAW_CSV,
    save=True,
    inject_noise=False,
    noise_level=1.0,
    make_figs=True,
    raw_df=None,
    trim_after=None,
):
    """
    Full ETL + EDA pipeline on the backend pump dataset.

    Args:
        source:       path of sensor.csv (default: data/raw/sensor.csv)
        save:         write plots, processed CSV and SQLite DB to disk.
        inject_noise: DEMO ONLY - corrupt the raw data so cleaning has visible work to do.
        noise_level:  multiplier for the injected noise.
        make_figs:    build the matplotlib figures (the Streamlit app builds them
                      on demand instead, so it passes False).
        raw_df:       Phase 02: raw DataFrame already extracted through the Flask
                      API. When given, the CSV is not read at all.
        trim_after:   Phase 02: timestamp of the last row of the REAL extraction window.
                      The API client appends look-ahead rows from the next raw file so
                      the 24 h early-warning target is correct at the end of the window;
                      those context rows are used to build the target and are removed
                      right after cleaning (never trained on, never shown).
    """

    # ========================================================
    # 1. EXTRACT
    # ========================================================

    if raw_df is not None:
        raw = validate_raw_frame(raw_df, inject_noise=inject_noise, noise_level=noise_level)
    else:
        if source == RAW_CSV:
            source = ensure_dataset(RAW_CSV)

        raw = extract_csv(source, inject_noise=inject_noise, noise_level=noise_level)

    # ========================================================
    # 2. EDA BEFORE CLEANING
    # ========================================================

    before_figs = {}

    if make_figs:
        before_figs = {
            "missing_before": eda.plot_missing(
                raw, "Missing Values — BEFORE Cleaning",
                "missing_before" if save else None),
            "dist_before": eda.plot_distributions(
                raw, "Distributions — BEFORE Cleaning",
                "dist_before" if save else None),
            "box_before": eda.plot_boxplots(
                raw, "Boxplots — BEFORE Cleaning",
                "box_before" if save else None),
        }

    # ========================================================
    # 3. CLEANING
    # ========================================================

    raw_with_context = raw

    if trim_after is not None:
        cutoff = pd.Timestamp(trim_after)
        in_window = pd.to_datetime(raw[TIME_COL], errors="coerce") <= cutoff
        raw = raw.loc[in_window].reset_index(drop=True)

    # the target (breakdown within the next HORIZON_MIN minutes) is built on the
    # extraction INCLUDING the look-ahead rows, so labels near the window end are correct
    clean, report = clean_data(raw_with_context)

    if trim_after is not None:
        before = len(clean)
        clean = clean[clean[TIME_COL] <= cutoff].reset_index(drop=True)
        trimmed = before - len(clean)

        report["context_rows_trimmed"] = trimmed
        report["rows_in"] = len(raw)
        report["rows_out"] = len(clean)
        report["rows_removed_total"] = report["rows_in"] - report["rows_out"]
        report["broken_events"] = int((clean[STATUS_COL] == "BROKEN").sum())
        report["target_distribution"] = {
            int(k): int(v) for k, v in clean[TARGET].value_counts().items()
        }

    # ========================================================
    # 4. PYDANTIC VALIDATION (bad rows are quarantined)
    # ========================================================

    valid, rejected = validate_dataframe(clean)

    report["pydantic_rejected_rows"] = rejected.attrs.get("total_rejected", len(rejected))

    # ========================================================
    # 5. FEATURE ENGINEERING
    # ========================================================

    final, scale_stats = engineer_features(valid)

    top_sensors = eda.top_correlated(final, 14)

    # ========================================================
    # 6. EDA AFTER CLEANING
    # ========================================================

    after_figs = {}

    if make_figs:
        correlation_columns = top_sensors + ["deviation_mean_abs", TARGET]

        after_figs = {
            "missing_after": eda.plot_missing(
                valid[SENSOR_COLS], "Missing Values — AFTER Cleaning",
                "missing_after" if save else None),
            "dist_after": eda.plot_distributions(
                valid, "Distributions — AFTER Cleaning",
                "dist_after" if save else None),
            "box_after": eda.plot_boxplots(
                valid, "Boxplots — AFTER Cleaning",
                "box_after" if save else None),
            "correlation": eda.plot_correlation(
                final, "Correlation Matrix", correlation_columns,
                "correlation_after" if save else None),
            "class_balance": eda.plot_class_balance(
                final, "class_balance" if save else None),
            "status_distribution": eda.plot_status_distribution(
                final, "status_distribution" if save else None),
        }

    # ========================================================
    # 7. LOAD
    # ========================================================

    if save:
        load_to_db(final)

    # ========================================================
    # 8. RETURN COMPLETE RESULT
    # ========================================================

    return {
        "raw": raw,
        "clean": valid,
        "final": final,
        "report": report,
        "rejected": rejected,
        "scale_stats": scale_stats,
        "top_sensors": top_sensors,
        "figs": {**before_figs, **after_figs},
    }


if __name__ == "__main__":
    import json
    import matplotlib.pyplot as plt

    result = run_pipeline(save=True, inject_noise=True)

    print(json.dumps(
        {k: v for k, v in result["report"].items() if not isinstance(v, (dict, list))},
        indent=2,
        default=str,
    ))
    print("Plots saved to outputs/plots, data saved to data/")

    plt.close("all")