"""Run History: one record for every pipeline / training run (successful or failed).

Storage (all disposable):
    outputs/history/run_history.json      the list of records
    outputs/history/reports/<run_id>.json the extraction report of each run

Deleting history removes ONLY those two kinds of files. Raw data, Parquet files,
processed data and trained models are never touched: this module has no code that
knows their paths, and every delete is checked to stay inside HISTORY_DIR.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from src import config

RUN_ID_PATTERN = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")

HISTORY_FILE_NAME = "run_history.json"


def new_run_id() -> str:
    """Unique, sortable id, e.g. 20261205-094512-a3f1."""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def _history_dir() -> Path:
    return Path(config.HISTORY_DIR)


def _history_file() -> Path:
    return _history_dir() / HISTORY_FILE_NAME


def _reports_dir() -> Path:
    return _history_dir() / "reports"


def _write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")

    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, default=str)

        os.replace(temp_name, path)

    except Exception:
        Path(temp_name).unlink(missing_ok=True)
        raise


def load_history() -> list[dict]:
    """All records, oldest first. A damaged history file is set aside, never crashes the app."""

    path = _history_file()

    if not path.exists():
        return []

    try:
        records = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(records, list):
            raise ValueError("history file is not a list")

        return [r for r in records if isinstance(r, dict) and r.get("run_id")]

    except (OSError, ValueError):
        path.replace(path.with_suffix(".json.corrupt"))
        return []


def add_record(record: dict, extract_report: Optional[dict] = None) -> dict:
    """Append a run record (and optionally its extraction report)."""

    run_id = record.get("run_id") or new_run_id()

    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"Invalid run id: {run_id}")

    record = {**record, "run_id": run_id}
    record.setdefault("logged_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))

    records = [r for r in load_history() if r["run_id"] != run_id]
    records.append(record)

    _write_json_atomic(_history_file(), records)

    if extract_report:
        _write_json_atomic(_reports_dir() / f"{run_id}.json", extract_report)

    return record


def load_report(run_id: str) -> dict:
    """Stored extraction report of one run ({} when there is none)."""

    if not RUN_ID_PATTERN.fullmatch(run_id or ""):
        return {}

    try:
        return json.loads((_reports_dir() / f"{run_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def delete_records(run_ids: Iterable[str]) -> int:
    """Delete the chosen history records (and their stored reports). Returns how many."""

    wanted = {r for r in run_ids if RUN_ID_PATTERN.fullmatch(r or "")}

    if not wanted:
        return 0

    records = load_history()
    kept = [r for r in records if r["run_id"] not in wanted]
    removed = len(records) - len(kept)

    _write_json_atomic(_history_file(), kept)

    for run_id in wanted:
        _delete_report(run_id)

    return removed


def clear_history() -> int:
    """Delete every history record and stored report. Returns how many records were removed."""

    records = load_history()

    _write_json_atomic(_history_file(), [])

    folder = _reports_dir()

    if folder.is_dir():
        for path in folder.glob("*.json"):
            if RUN_ID_PATTERN.fullmatch(path.stem):
                _delete_report(path.stem)

    return len(records)


def _delete_report(run_id: str) -> None:
    folder = _reports_dir().resolve()
    target = (folder / f"{run_id}.json").resolve()

    # safety net: only ever delete a file directly inside the reports folder
    if target.parent == folder and target.is_file():
        target.unlink()
