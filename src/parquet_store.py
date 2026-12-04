"""
Raw sensor dataset storage using monthly Parquet partitions.

The original CSV remains unchanged.
This module does not perform data cleaning or feature engineering.
"""

import json
import os
import shutil
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import pandas as pd
import pyarrow.parquet as pq

from src.config import BASE_DIR, RAW_CSV, TIME_COL


PARQUET_DIR = BASE_DIR / "data" / "parquet"


def convert_csv_to_parquet(
    source=RAW_CSV,
    output_dir=PARQUET_DIR,
):
    """
    Convert the original sensor CSV into monthly Parquet partitions.

    Existing output directories are never overwritten automatically.
    """

    source = Path(source)
    output_dir = Path(output_dir)

    if not source.exists():
        raise FileNotFoundError(f"Source CSV not found: {source}")

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}\n"
            "Move or rename it before running conversion again."
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    print("Loading original CSV...")

    df = pd.read_csv(source, low_memory=False)

    if df.empty:
        raise ValueError("Source CSV contains no records.")

    # Normalize column names.
    df.columns = df.columns.astype(str).str.strip()

    # Remove redundant CSV index columns.
    unnamed = [
        col for col in df.columns
        if col.lower().startswith("unnamed:")
    ]

    if unnamed:
        df = df.drop(columns=unnamed)
        print("Removed redundant columns:", unnamed)

    if TIME_COL not in df.columns:
        raise ValueError(f"Missing required timestamp column: {TIME_COL}")

    # Convert timestamp to proper datetime.
    df[TIME_COL] = pd.to_datetime(
        df[TIME_COL],
        errors="coerce",
    )

    invalid_timestamps = int(df[TIME_COL].isna().sum())

    if invalid_timestamps:
        raise ValueError(
            f"Found {invalid_timestamps} invalid timestamps. "
            "Conversion cancelled."
        )

    duplicate_timestamps = int(df[TIME_COL].duplicated().sum())

    if duplicate_timestamps:
        raise ValueError(
            f"Found {duplicate_timestamps} duplicate timestamps. "
            "Conversion cancelled."
        )

    expected_rows = len(df)

    timestamp_min = str(df[TIME_COL].min())
    timestamp_max = str(df[TIME_COL].max())

    status_distribution = {}

    if "machine_status" in df.columns:
        status_distribution = {
            str(key): int(value)
            for key, value in df["machine_status"]
            .value_counts(dropna=False)
            .items()
        }

    missing_values = {
        str(col): int(count)
        for col, count in df.isna().sum().items()
        if count > 0
    }

    print(f"Records: {expected_rows:,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Time range: {timestamp_min} -> {timestamp_max}")

    # Create temporary output beside the final directory.
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=".parquet_build_",
            dir=output_dir.parent,
        )
    )

    partition_summary = []
    total_parquet_bytes = 0

    try:
        # Derive partition keys without changing the stored schema.
        partitioned = df.assign(
            _year=df[TIME_COL].dt.year,
            _month=df[TIME_COL].dt.month,
        )

        grouped = partitioned.groupby(
            ["_year", "_month"],
            sort=True,
        )

        print("\nWriting monthly Parquet partitions...")

        for (year, month), group in grouped:

            year = int(year)
            month = int(month)

            partition_path = (
                temp_dir
                / f"year={year}"
                / f"month={month}"
            )

            partition_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Partition columns are directory metadata, not sensor columns.
            output_df = group.drop(
                columns=["_year", "_month"]
            )

            parquet_file = partition_path / "part-00000.parquet"

            output_df.to_parquet(
                parquet_file,
                engine="pyarrow",
                compression="snappy",
                index=False,
            )

            file_rows = pq.read_metadata(parquet_file).num_rows
            file_bytes = parquet_file.stat().st_size

            if file_rows != len(output_df):
                raise RuntimeError(
                    f"Row verification failed for {parquet_file}"
                )

            total_parquet_bytes += file_bytes

            partition_summary.append({
                "year": year,
                "month": month,
                "rows": int(file_rows),
                "file": str(
                    parquet_file.relative_to(temp_dir)
                ).replace("\\", "/"),
                "size_bytes": int(file_bytes),
            })

            print(
                f"2018-{month:02d}: "
                f"{file_rows:,} rows | "
                f"{file_bytes / (1024 ** 2):.2f} MB"
            )

        # Verify all written partitions.
        actual_rows = sum(
            item["rows"] for item in partition_summary
        )

        if actual_rows != expected_rows:
            raise RuntimeError(
                f"Dataset verification failed: "
                f"expected {expected_rows}, got {actual_rows}"
            )

        manifest = {
            "dataset": "PumpSensor raw dataset",
            "format": "parquet",
            "compression": "snappy",
            "partitioning": ["year", "month"],
            "source_file": source.name,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_rows": expected_rows,
            "total_columns": len(df.columns),
            "columns": list(df.columns),
            "timestamp_column": TIME_COL,
            "timestamp_min": timestamp_min,
            "timestamp_max": timestamp_max,
            "duplicate_timestamps": duplicate_timestamps,
            "status_distribution": status_distribution,
            "missing_values": missing_values,
            "partition_count": len(partition_summary),
            "parquet_size_bytes": total_parquet_bytes,
            "partitions": partition_summary,
        }

        manifest_path = temp_dir / "dataset_manifest.json"

        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=4)

        # Publish only after successful verification.
        os.replace(temp_dir, output_dir)

        print("\n========== CONVERSION SUCCESS ==========")
        print(f"Verified records: {actual_rows:,}")
        print(f"Partitions: {len(partition_summary)}")
        print(f"Parquet size: {total_parquet_bytes / (1024 ** 2):.2f} MB")
        print(f"Output: {output_dir}")
        print(f"Manifest: {output_dir / 'dataset_manifest.json'}")

        return manifest

    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _get_partition_files():
    """Return all monthly Parquet files in chronological order."""

    files = sorted(
        PARQUET_DIR.glob("year=*/month=*/*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet partitions found in {PARQUET_DIR}"
        )

    return files


def _validate_limit(limit, maximum=10_000):
    """Validate API batch limits."""

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError("Limit must be an integer.")

    if limit < 1 or limit > maximum:
        raise ValueError(
            f"Limit must be between 1 and {maximum}."
        )

    return limit


def read_random_batch(limit=100, random_state=None):
    """
    Return a uniformly random sample of existing sensor records.

    Samples are distributed across monthly partitions.
    No synthetic readings are generated.
    """

    limit = _validate_limit(limit)

    files = _get_partition_files()

    # Read partition sizes from Parquet metadata.
    row_counts = np.array([
        pq.read_metadata(file).num_rows
        for file in files
    ])

    total_rows = int(row_counts.sum())
    sample_size = min(limit, total_rows)

    rng = np.random.default_rng(random_state)

    # Distribute the sample across partitions in proportion
    # to their respective record counts.
    allocations = rng.multinomial(
        sample_size,
        row_counts / total_rows,
    )

    sampled_parts = []

    for file, count in zip(files, allocations):

        if count == 0:
            continue

        partition_df = pd.read_parquet(file)

        sampled_parts.append(
            partition_df.sample(
                n=int(count),
                replace=False,
                random_state=int(
                    rng.integers(0, 2**32 - 1)
                ),
            )
        )

    result = pd.concat(
        sampled_parts,
        ignore_index=True,
    )

    return result.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)


def read_latest(limit=100):
    """
    Return the latest sensor records.

    The newest timestamp appears first.
    """

    limit = _validate_limit(limit)

    files = _get_partition_files()

    latest_df = pd.read_parquet(files[-1])

    return (
        latest_df
        .sort_values(TIME_COL, ascending=False)
        .head(limit)
        .reset_index(drop=True)
    )


def read_time_range(start, end, limit=100_000):
    """
    Return sensor readings between two timestamps (inclusive).

    Only the relevant monthly partitions are read.
    Results are returned in chronological order.
    """

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    if pd.isna(start) or pd.isna(end):
        raise ValueError("Invalid start or end timestamp.")

    if start.tz is not None or end.tz is not None:
        raise ValueError(
            "Timezone-aware timestamps are not supported. "
            "Use the dataset's local naive timestamps."
        )

    if end < start:
        raise ValueError(
            "End timestamp must be greater than or equal to start."
        )

    if limit is not None:
        limit = _validate_limit(limit, maximum=100_000)

    files = _get_partition_files()

    selected_files = []

    for file in files:

        # Directory names: year=2018/month=4
        year = int(file.parent.parent.name.split("=")[1])
        month = int(file.parent.name.split("=")[1])

        partition_start = pd.Timestamp(
            year=year,
            month=month,
            day=1,
        )

        if month == 12:
            partition_end = pd.Timestamp(
                year=year + 1,
                month=1,
                day=1,
            )
        else:
            partition_end = pd.Timestamp(
                year=year,
                month=month + 1,
                day=1,
            )

        # Skip partitions outside the requested time range.
        if partition_end <= start or partition_start > end:
            continue

        selected_files.append(file)

    if not selected_files:
        return pd.DataFrame()

    results = []

    for file in selected_files:

        df = pd.read_parquet(file)

        mask = (
            (df[TIME_COL] >= start)
            & (df[TIME_COL] <= end)
        )

        filtered = df.loc[mask]

        if not filtered.empty:
            results.append(filtered)

    if not results:
        return pd.DataFrame(
            columns=pd.read_parquet(
                selected_files[0]
            ).columns
        )

    result = pd.concat(
        results,
        ignore_index=True,
    )

    result = result.sort_values(TIME_COL)

    if limit is not None:
        result = result.head(limit)

    return result.reset_index(drop=True)


def read_partition(year, month):
    """
    Read one complete monthly Parquet partition.
    """

    if not isinstance(year, int) or isinstance(year, bool):
        raise ValueError("Year must be an integer.")

    if not isinstance(month, int) or isinstance(month, bool):
        raise ValueError("Month must be an integer.")

    if month < 1 or month > 12:
        raise ValueError("Month must be between 1 and 12.")

    partition_dir = (
        PARQUET_DIR
        / f"year={year}"
        / f"month={month}"
    )

    files = sorted(partition_dir.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No partition exists for {year}-{month:02d}."
        )

    return pd.concat(
        [pd.read_parquet(file) for file in files],
        ignore_index=True,
    )


def get_dataset_stats():
    """
    Return dataset statistics using the saved manifest.
    """

    manifest_path = PARQUET_DIR / "dataset_manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            "Dataset manifest not found."
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as file:

        manifest = json.load(file)

    return {
        "dataset": manifest["dataset"],
        "format": manifest["format"],
        "total_rows": manifest["total_rows"],
        "total_columns": manifest["total_columns"],
        "timestamp_column": manifest["timestamp_column"],
        "timestamp_min": manifest["timestamp_min"],
        "timestamp_max": manifest["timestamp_max"],
        "partition_count": manifest["partition_count"],
        "status_distribution": manifest["status_distribution"],
        "missing_values": manifest["missing_values"],
        "parquet_size_mb": round(
            manifest["parquet_size_bytes"] / (1024 ** 2),
            2,
        ),
        "partitions": manifest["partitions"],
    }




if __name__ == "__main__":
    convert_csv_to_parquet()
