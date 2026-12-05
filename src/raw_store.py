"""Raw sensor Parquet files: data/raw/sensor_part_01.parquet ... sensor_part_25.parquet.

This module is the ONLY place that opens those files. The Flask API (src/api.py)
uses it to serve them; the dashboard never reads them directly, it asks the API.

No cleaning and no feature engineering happens here: the files are served as they
are, so Phase-01 ETL stays in src/clean.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config
from src.config import REQUIRED_COLS, STATUS_COL, TIME_COL

FILE_PATTERN = re.compile(r"^sensor_part_\d{2,3}\.parquet$")

_DESCRIBE_CACHE: dict = {}


class RawFileNotFoundError(FileNotFoundError):
    """The raw Parquet file (or the whole raw folder) does not exist."""


class RawFileError(RuntimeError):
    """A raw Parquet file exists but is unreadable, corrupted or has the wrong schema."""


# ----------------------------------------------------------------------------
# discovery
# ----------------------------------------------------------------------------
def raw_dir() -> Path:
    return Path(config.RAW_PARQUET_DIR)


def _file_number(path: Path) -> int:
    return int(re.search(r"\d+", path.name).group())


def list_raw_files() -> list[Path]:
    """All raw Parquet files in chronological (file-number) order."""

    folder = raw_dir()

    if not folder.is_dir():
        raise RawFileNotFoundError(f"Raw data folder not found: {folder}")

    files = sorted(
        (p for p in folder.glob(config.RAW_PARQUET_PATTERN) if FILE_PATTERN.fullmatch(p.name)),
        key=_file_number,
    )

    if not files:
        raise RawFileNotFoundError(f"No raw Parquet files (sensor_part_XX.parquet) found in {folder}")

    return files


def resolve_raw_file(name: str) -> Path:
    """Validate a requested file name and return its path (blocks path traversal)."""

    if not isinstance(name, str) or not FILE_PATTERN.fullmatch(name):
        raise ValueError("Invalid raw file name. Expected a name like sensor_part_01.parquet.")

    path = raw_dir() / name

    if not path.is_file():
        raise RawFileNotFoundError(f"Raw file not found: {name}")

    return path


# ----------------------------------------------------------------------------
# events
# ----------------------------------------------------------------------------
def count_events(status: pd.Series) -> int:
    """Number of breakdown EVENTS = contiguous runs of BROKEN rows (not BROKEN rows)."""

    broken = (
        status.astype("string").str.strip().str.upper().eq("BROKEN").fillna(False).to_numpy(dtype=bool)
    )

    if broken.size == 0:
        return 0

    previous = np.concatenate(([False], broken[:-1]))

    return int((broken & ~previous).sum())


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
def read_raw_file(name: str, head: Optional[int] = None) -> pd.DataFrame:
    """Read one raw file, check its schema and return it sorted by timestamp.

    Raises RawFileNotFoundError, ValueError (bad name) or RawFileError (corrupted).
    """

    path = resolve_raw_file(name)

    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        raise RawFileError(f"{name} is corrupted or unreadable ({type(exc).__name__}: {exc}).") from exc

    df.columns = df.columns.astype(str).str.strip()
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])

    missing = [c for c in REQUIRED_COLS if c not in df.columns]

    if missing:
        raise RawFileError(f"{name} is missing {len(missing)} required column(s): {', '.join(missing[:6])}")

    if df.empty:
        raise RawFileError(f"{name} contains no rows.")

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

    invalid = int(df[TIME_COL].isna().sum())

    if invalid:
        raise RawFileError(f"{name} contains {invalid} invalid timestamp(s).")

    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)

    if head is not None:
        df = df.head(int(head))

    return df


def _fmt(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def describe_file(path: Path) -> dict:
    """Cheap health record of one file (reads only timestamp + status columns)."""

    stat = path.stat()
    key = (path.name, stat.st_mtime_ns, stat.st_size)

    if key in _DESCRIBE_CACHE:
        return dict(_DESCRIBE_CACHE[key])

    info = {
        "file": path.name,
        "rows": None,
        "size_kb": round(stat.st_size / 1024, 1),
        "ts_min": None,
        "ts_max": None,
        "broken_rows": 0,
        "events": 0,
        "duplicate_timestamps": 0,
        "status": "CORRUPT",
        "error": None,
    }

    try:
        parquet = pq.ParquetFile(path)
        names = [str(n).strip() for n in parquet.schema_arrow.names]
        missing = [c for c in REQUIRED_COLS if c not in names]

        if missing:
            raise RawFileError(f"missing {len(missing)} required column(s): {', '.join(missing[:4])}")

        small = pd.read_parquet(path, columns=[TIME_COL, STATUS_COL])
        ts = pd.to_datetime(small[TIME_COL], errors="coerce")

        invalid = int(ts.isna().sum())
        ordered = small.assign(**{TIME_COL: ts}).dropna(subset=[TIME_COL]).sort_values(TIME_COL, kind="stable")

        info.update(
            rows=int(parquet.metadata.num_rows),
            ts_min=_fmt(ts.min()) if invalid < len(ts) else None,
            ts_max=_fmt(ts.max()) if invalid < len(ts) else None,
            broken_rows=int(ordered[STATUS_COL].astype("string").str.strip().str.upper().eq("BROKEN").sum()),
            events=count_events(ordered[STATUS_COL]),
            duplicate_timestamps=int(ts.duplicated().sum()),
        )

        if invalid:
            info["error"] = f"{invalid} invalid timestamp(s)"
        else:
            info["status"] = "OK" if not info["duplicate_timestamps"] else "WARN"

            if info["duplicate_timestamps"]:
                info["error"] = f"{info['duplicate_timestamps']} duplicate timestamp(s) inside the file"

    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"

    _DESCRIBE_CACHE[key] = dict(info)

    return info


def scan_raw_files() -> list[dict]:
    """Health record of every raw file plus the chronological link to the previous one."""

    records = []
    previous_max: Optional[pd.Timestamp] = None

    for order, path in enumerate(list_raw_files(), start=1):
        info = describe_file(path)
        info["order"] = order
        info["gap_from_previous_min"] = None
        info["overlaps_previous"] = False

        if info["ts_min"] and previous_max is not None:
            gap = (pd.Timestamp(info["ts_min"]) - previous_max).total_seconds() / 60
            info["gap_from_previous_min"] = round(gap, 1)
            info["overlaps_previous"] = gap <= 0

        if info["ts_max"]:
            previous_max = pd.Timestamp(info["ts_max"])

        records.append(info)

    return records


def frame_metadata(df: pd.DataFrame, name: str) -> dict:
    """Metadata returned with every served file."""

    sensors = [c for c in df.columns if c.startswith("sensor_")]

    return {
        "file": name,
        "rows": int(len(df)),
        "ts_min": _fmt(df[TIME_COL].min()),
        "ts_max": _fmt(df[TIME_COL].max()),
        "breakdown_events": count_events(df[STATUS_COL]),
        "null_pct": round(float(df[sensors].isna().to_numpy().mean() * 100), 2) if sensors else 0.0,
    }
