"""Client for the PumpSensor Flask API (Phase 02 extraction).

Every extraction goes through the authenticated Flask API (``src/api.py``), which
serves the 25 chronological raw Parquet files of ``data/raw/``. This client never
opens those files itself.

Two workflows
    extract_pipeline_batch()   "Run Pipeline": the NEXT raw file(s) in rotation, so
                               every run uses different data.
    extract_training_data()    "Train / Compare Models": enough consecutive files to
                               hold the required number of breakdown events.

Early-warning target and file boundaries
    The target looks 1440 minutes into the future. The first rows of the file that
    FOLLOWS the extracted window are therefore fetched as look-ahead context and
    returned together with the data; ``report["trim_after"]`` tells the pipeline
    where the real window ends so the context rows can be removed after the target
    was built (``run_pipeline(..., trim_after=...)``).

Per-request health (HTTP status, rows, latency, payload size, null share,
timestamp range) is recorded for every call. Nothing is simulated.

Configuration (environment variables / .env / Streamlit secrets)
    PUMPSENSOR_API_KEY   secret expected in the X-API-Key header (required)
    PUMPSENSOR_API_URL   API base URL (default http://127.0.0.1:5000)
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from src import run_history
from src.config import (
    ALL_SENSOR_COLS,
    HORIZON_MIN,
    MIN_TRAIN_EVENTS,
    PIPELINE_FILES_PER_RUN,
    STATE_DIR,
    STATUS_COL,
    TIME_COL,
)
from src.raw_store import count_events

DEFAULT_API_URL = "http://127.0.0.1:5000"
STATE_FILE = STATE_DIR / "extract_state.json"
LAST_REPORT_FILE = STATE_DIR / "last_extract.json"
LAST_TRAIN_REPORT_FILE = STATE_DIR / "last_training_extract.json"

REQUEST_TIMEOUT = (5, 120)     # connect, read (seconds)
MAX_ATTEMPTS = 3
SLOW_REQUEST_MS = 5_000
HIGH_NULL_PCT = 10.0           # per-file share of missing sensor values that earns a WARN
MIN_COMPLETENESS = 0.95        # received / expected rows needed for a usable extract

TRAIN_SCOPES = {
    "all": "All raw files (recommended: only 7 breakdown rows exist in the whole dataset)",
    "window": "Smallest window of consecutive files with enough breakdown events",
}


class ApiError(RuntimeError):
    """The API is unreachable, rejected the key, or returned unusable data.

    ``partial`` carries what is known about the failed run (files, requests) so the
    run history can still record it.
    """

    def __init__(self, message: str, partial: Optional[dict] = None) -> None:
        super().__init__(message)
        self.partial = partial or {}


class InsufficientEventsError(ApiError):
    """The extracted data holds fewer breakdown events than training needs."""


# ----------------------------------------------------------------------------
# configuration + connection
# ----------------------------------------------------------------------------
def api_url() -> str:
    return os.getenv("PUMPSENSOR_API_URL", DEFAULT_API_URL).rstrip("/")


def api_key() -> str:
    return os.getenv("PUMPSENSOR_API_KEY", "")


def _headers() -> Dict[str, str]:
    return {"X-API-Key": api_key()}


def api_health(base_url: Optional[str] = None) -> dict:
    """Public health check (no key needed)."""
    base_url = (base_url or api_url()).rstrip("/")
    started = time.perf_counter()
    try:
        resp = requests.get(f"{base_url}/api/health", timeout=(2, 5))
        latency = (time.perf_counter() - started) * 1000
        ok = resp.status_code == 200 and bool(resp.json().get("success"))
        return {
            "online": ok,
            "latency_ms": round(latency, 1),
            "http_status": resp.status_code,
            "api_version": resp.json().get("api_version") if ok else None,
            "error": None if ok else f"HTTP {resp.status_code}",
        }
    except Exception as exc:  # connection refused, timeout, bad JSON ...
        return {"online": False, "latency_ms": None, "http_status": None,
                "api_version": None, "error": f"{type(exc).__name__}: {exc}"}


_server = None
_server_lock = threading.Lock()


def ensure_api_running(timeout_s: float = 25.0) -> dict:
    """Make sure the Flask API answers; start it inside this process if it is local.

    So a single ``streamlit run app.py`` is enough: if nothing listens on the
    configured local address, the API from ``src/api.py`` is started in a
    background thread. A remote API URL is never started, only checked.
    """
    global _server
    base_url = api_url()
    health = api_health(base_url)
    if health["online"]:
        return {**health, "started_by_app": False, "url": base_url}

    parsed = urlparse(base_url)
    if parsed.hostname not in ("127.0.0.1", "localhost"):
        return {**health, "started_by_app": False, "url": base_url}

    with _server_lock:
        if _server is None:
            try:
                from werkzeug.serving import make_server
                from src.api import app as flask_app

                _server = make_server(parsed.hostname, parsed.port or 5000, flask_app, threaded=True)
                threading.Thread(target=_server.serve_forever, daemon=True, name="pumpsensor-api").start()
            except Exception as exc:
                return {**health, "started_by_app": False, "url": base_url,
                        "error": f"Could not start the API: {type(exc).__name__}: {exc}"}

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        health = api_health(base_url)
        if health["online"]:
            return {**health, "started_by_app": True, "url": base_url}
        time.sleep(0.4)
    return {**health, "started_by_app": True, "url": base_url}


def _error_text(resp: requests.Response) -> str:
    try:
        message = resp.json().get("error") or resp.text[:200]
    except ValueError:
        message = resp.text[:200]
    return f"HTTP {resp.status_code}: {message}"


def list_raw_files(session: Optional[requests.Session] = None) -> dict:
    """Authenticated discovery call: health of every raw Parquet file (proves the key works)."""
    if not api_key():
        raise ApiError("PUMPSENSOR_API_KEY is not set. Add it to the .env file (local) or to the app secrets (cloud).")
    http = session or requests
    started = time.perf_counter()
    try:
        resp = http.get(f"{api_url()}/api/raw/files", headers=_headers(), timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f"API unreachable: {exc}") from exc
    latency = (time.perf_counter() - started) * 1000
    if resp.status_code == 401:
        raise ApiError("The API rejected the key (HTTP 401). Check that PUMPSENSOR_API_KEY matches the server.")
    if resp.status_code == 503:
        raise ApiError("The API has no key configured (HTTP 503). Set PUMPSENSOR_API_KEY on the server side too.")
    if resp.status_code != 200:
        raise ApiError(f"Raw file discovery failed: {_error_text(resp)}")
    body = resp.json()
    files = sorted(body.get("files", []), key=lambda f: f["order"])
    if not files:
        raise ApiError("The API reports no raw Parquet files in data/raw/.")
    return {**body, "files": files, "latency_ms": round(latency, 1)}


# ----------------------------------------------------------------------------
# state: which raw file is next (rotation)
# ----------------------------------------------------------------------------
def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"cursor": 0}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def _usable(file_info: dict) -> bool:
    return file_info.get("status") != "CORRUPT"


def _pick_start(files: List[dict], per_run: int, state: dict, advance: bool) -> int:
    """Index of the first file of the next window of ``per_run`` consecutive usable files."""
    n = len(files)
    per_run = max(1, min(int(per_run), n))
    starts = n - per_run + 1
    first = int(state.get("cursor", 0)) % starts
    for step in range(starts):
        start = (first + step) % starts
        if all(_usable(f) for f in files[start:start + per_run]):
            if advance:
                state["cursor"] = start + per_run
            return start
    raise ApiError(f"No {per_run} consecutive readable raw file(s) are available. "
                   f"Corrupted: {', '.join(f['file'] for f in files if not _usable(f))}")


def preview_next_batch(files: List[dict], per_run: int = PIPELINE_FILES_PER_RUN) -> List[dict]:
    """Which raw files the NEXT pipeline run will use (does not advance the rotation)."""
    start = _pick_start(files, per_run, load_state(), advance=False)
    return files[start:start + max(1, min(int(per_run), len(files)))]


# ----------------------------------------------------------------------------
# fetching one file with per-request health
# ----------------------------------------------------------------------------
def _fetch_file(session: requests.Session, name: str, head: Optional[int] = None, label: Optional[str] = None) -> dict:
    """One file request with retries. Returns a health record plus the data frame."""
    params = {"head": int(head)} if head else {}
    record = {"request": label or name, "file": name, "attempts": 0, "http_status": None,
              "rows": 0, "latency_ms": None, "server_ms": None, "payload_kb": 0.0, "null_pct": None,
              "ts_min": None, "ts_max": None, "status": "FAIL", "note": "", "frame": None}
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        record["attempts"] = attempt
        started = time.perf_counter()
        try:
            resp = session.get(f"{api_url()}/api/raw/file/{name}", params=params,
                               headers=_headers(), timeout=REQUEST_TIMEOUT)
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            record["http_status"] = resp.status_code
            record["payload_kb"] = round(len(resp.content) / 1024, 1)
            if resp.status_code in (400, 401, 404, 422, 503):
                last_error = _error_text(resp)
                break  # retrying will not help: bad key, missing or corrupted file
            if resp.status_code != 200:
                last_error = _error_text(resp)
                time.sleep(0.4 * attempt)
                continue
            body = resp.json()
            if not body.get("success"):
                last_error = str(body.get("error", "unsuccessful response"))
                time.sleep(0.4 * attempt)
                continue
            data = body["data"]
            frame = pd.DataFrame(data["data"], columns=data["columns"])
            record["rows"] = len(frame)
            record["frame"] = frame
            record["server_ms"] = body.get("meta", {}).get("response_ms")
            if frame.empty:
                record["status"], record["note"] = "WARN", "no rows returned"
                return record
            sensors = [c for c in ALL_SENSOR_COLS if c in frame.columns]
            record["null_pct"] = round(float(frame[sensors].isna().to_numpy().mean() * 100), 2)
            ts = pd.to_datetime(frame[TIME_COL], errors="coerce")
            record["ts_min"], record["ts_max"] = str(ts.min()), str(ts.max())
            notes = []
            if record["null_pct"] > HIGH_NULL_PCT:
                notes.append(f"{record['null_pct']}% missing sensor values")
            if record["latency_ms"] > SLOW_REQUEST_MS:
                notes.append("slow response")
            if attempt > 1:
                notes.append(f"succeeded on attempt {attempt}")
            record["status"] = "WARN" if any(not n.startswith("succeeded") for n in notes) else "OK"
            record["note"] = "; ".join(notes)
            return record
        except (requests.RequestException, ValueError, KeyError) as exc:
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.4 * attempt)
    record["note"] = last_error
    return record


# ----------------------------------------------------------------------------
# extraction core
# ----------------------------------------------------------------------------
def _events_of(frames: List[pd.DataFrame]) -> int:
    """Breakdown events of the frames received so far (chronological, contiguous runs)."""
    if not frames:
        return 0
    joined = pd.concat(frames, ignore_index=True)
    order = pd.to_datetime(joined[TIME_COL], errors="coerce").argsort(kind="stable")
    return count_events(joined[STATUS_COL].iloc[order])


def _extract(
    kind: str,
    *,
    per_run: int = PIPELINE_FILES_PER_RUN,
    min_events: int = 0,
    run_id: Optional[str] = None,
    progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Shared extraction. kind: 'pipeline' | 'train_all' | 'train_window'."""
    say = progress or (lambda frac, text: None)
    run_id = run_id or run_history.new_run_id()
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    is_training = kind != "pipeline"

    session = requests.Session()
    say(0.02, "Checking API health and key…")
    health = ensure_api_running()
    if not health["online"]:
        raise ApiError(health.get("error") or f"The API at {api_url()} is not reachable.")
    listing = list_raw_files(session)
    files = listing["files"]
    n = len(files)

    state = load_state()
    if kind == "pipeline":
        start = _pick_start(files, per_run, state, advance=True)
        save_state(state)  # the rotation moves on even if this run fails (a bad file never blocks it)
        first_count = max(1, min(int(per_run), n))
        mode_label = f"Automatic rotation: next {first_count} raw file(s)"
    elif kind == "train_all":
        bad = [f["file"] for f in files if not _usable(f)]
        if bad:
            raise ApiError("Training needs an unbroken chronological series, but these raw files are "
                           f"corrupted or unreadable: {', '.join(bad)}. Repair or replace them first.")
        start, first_count = 0, n
        mode_label = TRAIN_SCOPES["all"]
    else:
        start, first_count = 0, 1
        mode_label = TRAIN_SCOPES["window"]

    frames: List[pd.DataFrame] = []
    request_rows: List[dict] = []
    file_rows: List[dict] = []
    main_names: List[str] = []
    extended: List[str] = []
    total_planned = first_count + (0 if is_training and kind == "train_all" else 1)
    done = 0

    def partial() -> dict:
        return {"run_id": run_id, "window": list(main_names), "requests": request_rows}

    def pull(index: int) -> None:
        nonlocal done
        info = files[index]
        say(0.05 + 0.80 * min(done / max(total_planned, 1), 1.0), f"Extracting {info['file']} through the API…")
        rec = _fetch_file(session, info["file"])
        frame = rec.pop("frame")
        request_rows.append(rec)
        done += 1
        received = 0 if frame is None else len(frame)
        expected = int(info.get("rows") or 0)
        ratio = received / expected if expected else 0.0
        status = "OK" if ratio >= 0.999 and rec["status"] != "FAIL" else ("WARN" if ratio >= MIN_COMPLETENESS else "FAIL")
        file_rows.append({"file": info["file"], "rows_expected": expected, "rows_received": received,
                          "completeness_pct": round(ratio * 100, 2), "status": status,
                          "ts_min": rec["ts_min"], "ts_max": rec["ts_max"]})
        main_names.append(info["file"])
        if status == "FAIL" or frame is None or frame.empty:
            raise ApiError(f"{info['file']} could not be extracted: {rec['note'] or 'no rows received'}", partial())
        frames.append(frame)

    last_index = start - 1
    for index in range(start, start + first_count):
        pull(index)
        last_index = index

    if kind == "train_window":
        while _events_of(frames) < min_events and last_index + 1 < n and _usable(files[last_index + 1]):
            total_planned += 1
            last_index += 1
            extended.append(files[last_index]["file"])
            pull(last_index)

    events = _events_of(frames)
    if is_training and events < min_events:
        raise InsufficientEventsError(
            f"Only {events} breakdown event(s) were found in {len(main_names)} raw file(s); training and "
            f"cross-validation need at least {min_events}. No model was trained. "
            "Use the option 'All raw files' or check that the raw Parquet files are complete.", partial())

    # look-ahead rows from the NEXT file so the 24 h early-warning target is correct at the window end
    context_frame, context_name = None, None
    if last_index + 1 < n and _usable(files[last_index + 1]):
        context_name = files[last_index + 1]["file"]
        say(0.88, f"Fetching {HORIZON_MIN} look-ahead rows from {context_name}…")
        rec = _fetch_file(session, context_name, head=HORIZON_MIN, label=f"{context_name} · look-ahead")
        context_frame = rec.pop("frame")
        request_rows.append(rec)
        if context_frame is None or context_frame.empty:
            context_frame = None

    say(0.93, "Assembling and checking the extract…")
    main = pd.concat(frames, ignore_index=True)
    raw = pd.concat([main] + ([context_frame] if context_frame is not None else []), ignore_index=True)
    raw[TIME_COL] = pd.to_datetime(raw[TIME_COL], errors="coerce")
    raw = raw.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    duplicates = int(raw[TIME_COL].duplicated().sum())
    raw = raw.drop_duplicates(subset=[TIME_COL], keep="first").reset_index(drop=True)  # never double-count a reading
    for col in ALL_SENSOR_COLS:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)

    main_ts = pd.to_datetime(main[TIME_COL], errors="coerce")
    trim_after = main_ts.max()
    in_window = raw[TIME_COL] <= trim_after
    gaps = int((raw[TIME_COL].diff().dt.total_seconds().fillna(60) > 60).sum())
    rows_main = int(in_window.sum())
    rows_context = int(len(raw) - rows_main)
    events = count_events(raw.loc[in_window, STATUS_COL])
    raw[TIME_COL] = raw[TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S")

    expected_total = sum(int(files[i].get("rows") or 0) for i in range(start, last_index + 1))
    completeness = rows_main / expected_total if expected_total else 0.0
    n_fail = sum(r["status"] == "FAIL" for r in request_rows)
    n_warn = sum(r["status"] == "WARN" for r in request_rows)
    latencies = [r["latency_ms"] for r in request_rows if r["latency_ms"]]
    server = [r["server_ms"] for r in request_rows if r["server_ms"]]

    if completeness < MIN_COMPLETENESS:
        overall = "FAILED" if completeness < 0.5 else "DEGRADED"
    elif duplicates or n_fail or n_warn:
        overall = "DEGRADED"
    else:
        overall = "HEALTHY"

    look_ahead_needed = last_index + 1 < n
    checks = [
        {"check": "API reachable", "status": "OK", "detail": f"{health['url']} · {health['latency_ms']} ms"
            + (" · started by the app" if health.get("started_by_app") else "")},
        {"check": "API key accepted", "status": "OK", "detail": f"/api/raw/files answered in {listing['latency_ms']} ms"},
        {"check": "Raw data source", "status": "OK" if listing["source_health"] == "HEALTHY" else "WARN",
         "detail": f"{listing['source_health']} · {listing['usable_files']}/{listing['file_count']} files readable"
                   + (f" · corrupted: {', '.join(listing['corrupt_files'])}" if listing["corrupt_files"] else "")},
        {"check": "Rows complete", "status": "OK" if completeness >= 0.999 else ("WARN" if completeness >= MIN_COMPLETENESS else "FAIL"),
         "detail": f"{rows_main:,} of {expected_total:,} expected rows ({completeness:.2%})"},
        {"check": "Duplicate timestamps", "status": "OK" if not duplicates else "WARN",
         "detail": f"{duplicates:,} found" + (" and removed (first occurrence kept)" if duplicates else "")},
        {"check": "Chronological order", "status": "OK" if gaps == 0 else "WARN",
         "detail": "files are consecutive, no gap > 1 min" if gaps == 0 else f"{gaps:,} gap(s) > 1 min in the extracted series"},
        {"check": "Breakdown events", "status": "OK" if (not min_events or events >= min_events) else "FAIL",
         "detail": f"{events} event(s) in the extracted window" + (f" (training needs at least {min_events})" if min_events else "")},
        {"check": "Target look-ahead", "status": "OK" if (context_frame is not None or not look_ahead_needed) else "WARN",
         "detail": (f"{rows_context:,} look-ahead rows from {context_name} (removed again after the target is built)"
                    if context_frame is not None else
                    ("end of the dataset: no later rows exist" if not look_ahead_needed
                     else "look-ahead could not be fetched: targets of the last 24 h may be understated"))},
        {"check": "Requests", "status": "OK" if not n_fail else "FAIL",
         "detail": f"{len(request_rows) - n_fail - n_warn} OK · {n_warn} warning · {n_fail} failed of {len(request_rows)}"},
    ]

    report = {
        "run_id": run_id,
        "kind": kind,
        "started_utc": started_at.isoformat(timespec="seconds"),
        "mode": kind,
        "mode_label": mode_label,
        "window": main_names,
        "context_file": context_name if context_frame is not None else None,
        "context_rows": rows_context,
        "trim_after": str(trim_after),
        "auto_extended_with": extended,
        "api_url": health["url"],
        "api_started_by_app": bool(health.get("started_by_app")),
        "source_health": listing["source_health"],
        "raw_files_available": n,
        "overall_health": overall,
        "rows": rows_main,
        "rows_expected": int(expected_total),
        "completeness": round(completeness, 5),
        "breakdown_events": events,
        "duplicate_timestamps": duplicates,
        "time_gaps": gaps,
        "requests_total": len(request_rows),
        "requests_warn": n_warn,
        "requests_failed": n_fail,
        "avg_latency_ms": round(float(np.mean(latencies or [0])), 1),
        "avg_server_ms": round(float(np.mean(server or [0])), 1),
        "payload_mb": round(sum(r["payload_kb"] for r in request_rows) / 1024, 2),
        "duration_s": round(time.perf_counter() - t0, 2),
        "files": file_rows,
        "requests": request_rows,
        "checks": checks,
    }

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    target = LAST_TRAIN_REPORT_FILE if is_training else LAST_REPORT_FILE
    target.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    say(1.0, "Extraction finished")
    return raw, report


def extract_pipeline_batch(
    files_per_run: int = PIPELINE_FILES_PER_RUN,
    run_id: Optional[str] = None,
    progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Run Pipeline: extract the next raw file(s) in rotation through the API."""
    return _extract("pipeline", per_run=files_per_run, run_id=run_id, progress=progress)


def extract_training_data(
    scope: str = "all",
    min_events: int = MIN_TRAIN_EVENTS,
    run_id: Optional[str] = None,
    progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Train Model: collect enough consecutive raw files through the API.

    scope 'all'    : every raw file (chronological).
    scope 'window' : the smallest run of consecutive files, starting at the first file,
                     that holds ``min_events`` breakdown events.
    Raises InsufficientEventsError instead of returning data that cannot train a model.
    """
    if scope not in TRAIN_SCOPES:
        raise ValueError(f"scope must be one of {list(TRAIN_SCOPES)}")
    return _extract("train_all" if scope == "all" else "train_window",
                    min_events=int(min_events), run_id=run_id, progress=progress)


def load_last_report(kind: str = "pipeline") -> dict:
    path = LAST_TRAIN_REPORT_FILE if kind == "training" else LAST_REPORT_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
