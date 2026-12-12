"""
PumpSensor raw sensor profiling and neutral feature-label report.

Run from the Phase-02 project root:
    python analyze_sensor_channels.py

Requires:
    pip install pandas pyarrow numpy
Outputs:
    reports/sensor_profile.csv
    reports/sensor_correlations.csv
    reports/sensor_status_profile.csv
    reports/sensor_mapping_report.md
"""
from pathlib import Path
import glob
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(exist_ok=True)

files = sorted(glob.glob(str(RAW_DIR / "sensor_part_*.parquet")))
if not files:
    raise FileNotFoundError(f"No sensor_part_*.parquet files found in {RAW_DIR}")

frames = []
for path in files:
    df = pd.read_parquet(path)
    df["_source_file"] = Path(path).name
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
if "timestamp" in data:
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.sort_values("timestamp").reset_index(drop=True)

sensor_cols = sorted(
    [c for c in data.columns if c.startswith("sensor_")],
    key=lambda x: int(x.split("_")[1])
)
if not sensor_cols:
    raise ValueError("No sensor_XX columns found in the Parquet files.")

status_col = "machine_status" if "machine_status" in data.columns else None
usable = [c for c in sensor_cols if data[c].notna().any()]
dead = [c for c in sensor_cols if c not in usable]

# Overall descriptive profile.
rows = []
for col in sensor_cols:
    s = pd.to_numeric(data[col], errors="coerce")
    nonnull = s.dropna()
    nunique = int(nonnull.nunique())
    missing_pct = float(s.isna().mean() * 100)
    if len(nonnull):
        q01, q25, q50, q75, q99 = nonnull.quantile([.01, .25, .50, .75, .99])
        mean, std = float(nonnull.mean()), float(nonnull.std())
        cv = abs(std / mean) if mean != 0 and np.isfinite(std) else np.nan
        if nunique <= 1:
            behavior = "constant"
        elif missing_pct >= 50:
            behavior = "highly_sparse"
        elif cv >= 1:
            behavior = "high_relative_variability"
        elif cv <= .05:
            behavior = "low_relative_variability"
        else:
            behavior = "variable"
        rows.append({
            "sensor": col, "rows": len(s), "non_null": len(nonnull),
            "missing_pct": round(missing_pct, 3), "unique_values": nunique,
            "mean": mean, "std": std, "min": float(nonnull.min()),
            "q01": float(q01), "q25": float(q25), "median": float(q50),
            "q75": float(q75), "q99": float(q99), "max": float(nonnull.max()),
            "coefficient_of_variation": cv, "behavior_class": behavior
        })
    else:
        rows.append({
            "sensor": col, "rows": len(s), "non_null": 0,
            "missing_pct": 100.0, "unique_values": 0,
            "mean": np.nan, "std": np.nan, "min": np.nan,
            "q01": np.nan, "q25": np.nan, "median": np.nan,
            "q75": np.nan, "q99": np.nan, "max": np.nan,
            "coefficient_of_variation": np.nan, "behavior_class": "all_missing"
        })

profile = pd.DataFrame(rows)
profile.to_csv(OUT_DIR / "sensor_profile.csv", index=False)

# Correlations between sensor channels.
corr = data[usable].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
corr.rename_axis("sensor").to_csv(OUT_DIR / "sensor_correlations.csv")

# Sensor behavior by machine status (descriptive only; not causal).
status_rows = []
if status_col:
    for status, group in data.groupby(status_col, dropna=False):
        for col in sensor_cols:
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            status_rows.append({
                "machine_status": str(status), "sensor": col,
                "count": int(vals.size),
                "mean": float(vals.mean()) if len(vals) else np.nan,
                "median": float(vals.median()) if len(vals) else np.nan,
                "std": float(vals.std()) if len(vals) > 1 else np.nan,
                "missing_pct": float(group[col].isna().mean() * 100)
            })
status_profile = pd.DataFrame(status_rows)
status_profile.to_csv(OUT_DIR / "sensor_status_profile.csv", index=False)

# Generate cautious display-label suggestions from measurable behavior.
def suggested_label(row):
    name = row["sensor"].replace("_", " ").title()
    cls = row["behavior_class"]
    if cls == "all_missing":
        return f"{name} — Unavailable channel"
    if cls == "constant":
        return f"{name} — Constant channel"
    if cls == "highly_sparse":
        return f"{name} — High missingness"
    if cls == "low_relative_variability":
        return f"{name} — Low variability"
    if cls == "high_relative_variability":
        return f"{name} — High variability"
    return f"{name} — Variable channel"

profile["suggested_display_label"] = profile.apply(suggested_label, axis=1)
profile.to_csv(OUT_DIR / "sensor_profile.csv", index=False)

# Summary report.
lines = [
    "# PumpSensor Sensor Channel Profiling Report",
    "",
    "## Scope",
    f"- Files analyzed: {len(files)}",
    f"- Rows combined: {len(data):,}",
    f"- Sensor columns found: {len(sensor_cols)}",
    f"- Channels with at least one value: {len(usable)}",
    f"- Entirely empty channels: {len(dead)}",
]
if "timestamp" in data and data["timestamp"].notna().any():
    lines.append(
        f"- Timestamp coverage: {data['timestamp'].min()} to {data['timestamp'].max()}"
    )
if status_col:
    lines += ["", "## Machine status counts"]
    lines += [f"- {k}: {v:,}" for k, v in data[status_col].value_counts(dropna=False).items()]

lines += [
    "",
    "## Important interpretation note",
    "The source uses anonymous sensor_XX identifiers and does not publish physical sensor "
    "definitions or units. Statistical behavior cannot establish whether a channel measures "
    "temperature, pressure, vibration, flow, or another physical quantity. The suggested "
    "labels below are safe descriptive UI labels, not engineering identities.",
    "",
    "## Channel mapping and profile",
    "| Original column | Suggested display label | Missing % | Mean | Std dev | Median | Min | Max | Behavior |",
    "|---|---|---:|---:|---:|---:|---:|---:|---|"
]
for _, r in profile.iterrows():
    def fmt(v):
        return "—" if pd.isna(v) else f"{v:.4g}"
    lines.append(
        f"| `{r['sensor']}` | {r['suggested_display_label']} | "
        f"{fmt(r['missing_pct'])} | {fmt(r['mean'])} | {fmt(r['std'])} | "
        f"{fmt(r['median'])} | {fmt(r['min'])} | {fmt(r['max'])} | "
        f"{r['behavior_class']} |"
    )

lines += [
    "",
    "## Files produced",
    "- `sensor_profile.csv`: overall statistics and suggested neutral labels.",
    "- `sensor_correlations.csv`: Spearman correlation matrix across available channels.",
    "- `sensor_status_profile.csv`: per-status descriptive statistics where machine_status exists.",
    "",
    "## Safe implementation recommendation",
    "Keep `sensor_XX` as the internal column names in Parquet, ETL, API payloads, and model "
    "pipelines. Use the suggested labels only in Streamlit display components. Do not rename "
    "the underlying model features unless the complete training, inference, validation, and "
    "API schema are updated together."
]
(OUT_DIR / "sensor_mapping_report.md").write_text("\n".join(lines), encoding="utf-8")

print(f"Analyzed {len(files)} files and {len(data):,} rows.")
print(f"Sensor columns: {len(sensor_cols)}; usable: {len(usable)}; all-missing: {dead}")
print(f"Reports saved in: {OUT_DIR}")
print("\nTop channels by missing percentage:")
print(profile.sort_values("missing_pct", ascending=False)[
    ["sensor", "missing_pct", "behavior_class", "suggested_display_label"]
].head(12).to_string(index=False))
