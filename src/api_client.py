"""Client for the PumpSensor Flask API (Phase 02 extraction).

Every pipeline run pulls its raw data from the Flask API (``src/api.py``), which
serves the monthly Parquet partitions. Each run uses a DIFFERENT window of
partitions (rotating, random or user-chosen), so the ETL and EDA results change
from run to run.

Per-request health is recorded for every call (HTTP status, rows, latency,
payload size, null share, timestamp range) so the app can show the health of
every extract. Nothing here is simulated: all numbers come from real responses.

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

from src.config import ALL_SENSOR_COLS, BASE_DIR, STATUS_COL, TIME_COL

DEFAULT_API_URL = "http://127.0.0.1:5000"
STATE_DIR = BASE_DIR / "outputs" / "state"
STATE_FILE = STATE_DIR / "extract_state.json"
LAST_REPORT_FILE = STATE_DIR / "last_extract.json"

CHUNK_DAYS = 7                 # one request per week of a partition
REQUEST_TIMEOUT = (5, 120)     # connect, read (seconds)
MAX_ATTEMPTS = 3
SLOW_REQUEST_MS = 5_000
HIGH_NULL_PCT = 10.0           # per-chunk share of missing sensor values that earns a WARN
MIN_COMPLETENESS = 0.95        # received / expected rows needed for a usable extract

MODES = {
    "rotate": "Rotate: next window of consecutive months",
    "random": "Random: a different random window",
    "custom": "Custom: choose months yourself",
    "all": "All months",
}


class ApiError(RuntimeError):
    """The API is unreachable, rejected the key, or returned unusable data."""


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


def check_auth(session: Optional[requests.Session] = None) -> dict:
    """Call a protected endpoint to prove the API key works. Returns the partition list."""
    if not api_key():
        raise ApiError("PUMPSENSOR_API_KEY is not set. Add it to the .env file (local) or to the app secrets (cloud).")
    http = session or requests
    started = time.perf_counter()
    try:
        resp = http.get(f"{api_url()}/api/files", headers=_headers(), timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f"API unreachable: {exc}") from exc
    latency = (time.perf_counter() - started) * 1000
    if resp.status_code == 401:
        raise ApiError("The API rejected the key (HTTP 401). Check that PUMPSENSOR_API_KEY matches the server.")
    if resp.status_code == 503:
        raise ApiError("The API has no key configured (HTTP 503). Set PUMPSENSOR_API_KEY on the server side too.")
    if resp.status_code != 200:
        raise ApiError(f"Partition list failed: HTTP {resp.status_code} {resp.text[:200]}")
    body = resp.json()
    partitions = sorted(body.get("partitions", []), key=lambda p: (p["year"], p["month"]))
    if not partitions:
        raise ApiError("The API reports no Parquet partitions. Run the CSV -> Parquet conversion first.")
    return {"partitions": partitions, "latency_ms": round(latency, 1)}


# ----------------------------------------------------------------------------
# window selection (which parquet files this run uses)
# ----------------------------------------------------------------------------
def _label(p: dict) -> str:
    return f"{p['year']}-{int(p['month']):02d}"


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"cursor": 0, "history": []}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state["history"] = state.get("history", [])[-50:]
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def preview_window(partitions: List[dict], months: int, mode: str, custom: Optional[List[str]] = None) -> List[dict]:
    """Which partitions the NEXT run would use (does not advance the rotation)."""
    return _pick(partitions, months, mode, custom, load_state(), advance=False)


def _pick(partitions, months, mode, custom, state, advance) -> List[dict]:
    n = len(partitions)
    months = max(1, min(int(months), n))
    if mode == "all":
        return list(partitions)
    if mode == "custom":
        chosen = [p for p in partitions if _label(p) in set(custom or [])]
        if not chosen:
            raise ApiError("Custom mode needs at least one month.")
        return chosen
    starts = n - months + 1
    if mode == "random":
        last = state.get("last_start")
        options = [s for s in range(starts) if s != last] or [0]
        start = int(np.random.default_rng().choice(options))
        if advance:
            state["last_start"] = start
    else:  # rotate
        start = int(state.get("cursor", 0)) % starts
        if advance:
            state["cursor"] = start + 1
    return partitions[start:start + months]


def _chunks(year: int, month: int) -> List[tuple]:
    """Week-sized [start, end] timestamp pairs covering one calendar month."""
    first = pd.Timestamp(year=year, month=month, day=1)
    nxt = first + pd.offsets.MonthBegin(1)
    out, cur = [], first
    while cur < nxt:
        end = min(cur + pd.Timedelta(days=CHUNK_DAYS), nxt) - pd.Timedelta(seconds=1)
        out.append((cur, end))
        cur = end + pd.Timedelta(seconds=1)
    return out


# ----------------------------------------------------------------------------
# extraction with per-request health
# ----------------------------------------------------------------------------
def _fetch_chunk(session: requests.Session, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """One time-range request with retries. Returns a health record plus the data."""
    params = {"start": start.strftime("%Y-%m-%d %H:%M:%S"), "end": end.strftime("%Y-%m-%d %H:%M:%S"), "limit": 100000}
    record = {"start": params["start"], "end": params["end"], "attempts": 0, "http_status": None,
              "rows": 0, "latency_ms": None, "payload_kb": 0.0, "null_pct": None,
              "ts_min": None, "ts_max": None, "status": "FAIL", "note": "", "frame": None}
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        record["attempts"] = attempt
        started = time.perf_counter()
        try:
            resp = session.get(f"{api_url()}/api/data/time-range", params=params,
                               headers=_headers(), timeout=REQUEST_TIMEOUT)
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            record["http_status"] = resp.status_code
            record["payload_kb"] = round(len(resp.content) / 1024, 1)
            if resp.status_code in (401, 503):
                last_error = f"HTTP {resp.status_code}: key rejected or not configured"
                break  # retrying will not help
            if resp.status_code != 200:
                last_error = f"HTTP {resp.status_code}"
                time.sleep(0.4 * attempt)
                continue
            body = resp.json()
            if not body.get("success"):
                last_error = str(body.get("error", "unsuccessful response"))
                time.sleep(0.4 * attempt)
                continue
            frame = pd.DataFrame(body.get("data", []))
            record["rows"] = len(frame)
            record["frame"] = frame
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
        except requests.RequestException as exc:
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.4 * attempt)
    record["note"] = last_error
    return record


def _count_events(status: pd.Series) -> int:
    broken = status.astype("string").str.strip().str.upper().eq("BROKEN").fillna(False)
    return int((broken & ~broken.shift(fill_value=False)).sum())


def extract_via_api(
    months: int = 3,
    mode: str = "rotate",
    custom: Optional[List[str]] = None,
    min_events: int = 4,
    progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Extract a window of Parquet partitions through the Flask API.

    The window is extended automatically (neighbouring months) until it holds at
    least ``min_events`` breakdown events, because the Phase 02 models need
    several failures to train and cross-validate. Returns (raw DataFrame, report).
    """
    say = progress or (lambda frac, text: None)
    run_started = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    session = requests.Session()
    say(0.02, "Checking API health and key…")
    health = ensure_api_running()
    if not health["online"]:
        raise ApiError(health.get("error") or f"The API at {api_url()} is not reachable.")
    auth = check_auth(session)
    partitions = auth["partitions"]
    state = load_state()
    window = _pick(partitions, months, mode, custom, state, advance=True)

    frames: List[pd.DataFrame] = []
    request_rows: List[dict] = []
    file_rows: List[dict] = []
    used: List[dict] = []
    queue = list(window)
    extended: List[str] = []
    total_planned = sum(len(_chunks(p["year"], p["month"])) for p in queue) or 1
    done = 0

    def pull(part: dict) -> None:
        nonlocal done, total_planned
        received = 0
        failed = 0
        for i, (start, end) in enumerate(_chunks(part["year"], part["month"]), 1):
            say(0.05 + 0.85 * min(done / total_planned, 1.0), f"Extracting {_label(part)}  ·  request {i}")
            rec = _fetch_chunk(session, start, end)
            frame = rec.pop("frame")
            rec["partition"] = _label(part)
            rec["request"] = f"{_label(part)} · week {i}"
            request_rows.append(rec)
            if frame is not None and not frame.empty:
                frames.append(frame)
                received += len(frame)
            if rec["status"] == "FAIL":
                failed += 1
            done += 1
        expected = int(part.get("rows", 0))
        ratio = received / expected if expected else 0.0
        status = "OK" if ratio >= 0.999 and not failed else ("WARN" if ratio >= MIN_COMPLETENESS else "FAIL")
        file_rows.append({
            "partition": _label(part), "parquet_file": part.get("file", ""),
            "rows_expected": expected, "rows_received": received,
            "completeness_pct": round(ratio * 100, 2), "failed_requests": failed, "status": status,
        })
        used.append(part)

    while queue:
        pull(queue.pop(0))
        if not queue and mode != "custom":
            events = _count_events(pd.concat(frames, ignore_index=True)[STATUS_COL]) if frames else 0
            if events < min_events:
                have = {_label(p) for p in used}
                lo = min((p["year"], p["month"]) for p in used)
                hi = max((p["year"], p["month"]) for p in used)
                after = [p for p in partitions if _label(p) not in have and (p["year"], p["month"]) > hi]
                before = [p for p in partitions if _label(p) not in have and (p["year"], p["month"]) < lo]
                extra = (after or before or [None])[0 if after else -1]
                if extra is not None:
                    queue.append(extra)
                    extended.append(_label(extra))
                    total_planned += len(_chunks(extra["year"], extra["month"]))

    if not frames:
        raise ApiError("No data could be extracted from the API. See the request log for the HTTP errors.")

    say(0.93, "Assembling and checking the extract…")
    raw = pd.concat(frames, ignore_index=True)
    raw[TIME_COL] = pd.to_datetime(raw[TIME_COL], errors="coerce")
    raw = raw.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    for col in ALL_SENSOR_COLS:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
    raw[TIME_COL] = raw[TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S")

    expected_total = sum(int(p.get("rows", 0)) for p in used)
    completeness = len(raw) / expected_total if expected_total else 0.0
    ts = pd.to_datetime(raw[TIME_COL], errors="coerce")
    gaps = int((ts.diff().dt.total_seconds().fillna(60) > 60).sum())
    duplicates = int(ts.duplicated().sum())
    events = _count_events(raw[STATUS_COL])
    n_fail = sum(r["status"] == "FAIL" for r in request_rows)
    n_warn = sum(r["status"] == "WARN" for r in request_rows)

    if completeness < MIN_COMPLETENESS or duplicates:
        overall = "FAILED" if completeness < 0.5 else "DEGRADED"
    elif n_fail or n_warn:
        overall = "DEGRADED"
    else:
        overall = "HEALTHY"

    checks = [
        {"check": "API reachable", "status": "OK", "detail": f"{health['url']} · {health['latency_ms']} ms"
            + (" · started by the app" if health.get("started_by_app") else "")},
        {"check": "API key accepted", "status": "OK", "detail": f"/api/files answered in {auth['latency_ms']} ms"},
        {"check": "Rows complete", "status": "OK" if completeness >= 0.999 else ("WARN" if completeness >= MIN_COMPLETENESS else "FAIL"),
         "detail": f"{len(raw):,} of {expected_total:,} expected rows ({completeness:.2%})"},
        {"check": "Duplicate timestamps", "status": "OK" if not duplicates else "FAIL", "detail": f"{duplicates:,} found"},
        {"check": "Time gaps (> 1 min)", "status": "OK" if gaps == 0 else "WARN", "detail": f"{gaps:,} gap(s) in the extracted series"},
        {"check": "Breakdown events", "status": "OK" if events >= min_events else "WARN",
         "detail": f"{events} event(s) in the window (models need at least {min_events})"},
        {"check": "Requests", "status": "OK" if not n_fail else "FAIL",
         "detail": f"{len(request_rows) - n_fail - n_warn} OK · {n_warn} warning · {n_fail} failed of {len(request_rows)}"},
    ]

    report = {
        "run_id": run_started.strftime("%Y%m%d-%H%M%S"),
        "started_utc": run_started.isoformat(timespec="seconds"),
        "mode": mode,
        "mode_label": MODES.get(mode, mode),
        "months_requested": months,
        "window": [_label(p) for p in sorted(used, key=lambda p: (p["year"], p["month"]))],
        "auto_extended_with": extended,
        "api_url": health["url"],
        "api_started_by_app": bool(health.get("started_by_app")),
        "overall_health": overall,
        "rows": int(len(raw)),
        "rows_expected": int(expected_total),
        "completeness": round(completeness, 5),
        "breakdown_events": events,
        "duplicate_timestamps": duplicates,
        "time_gaps": gaps,
        "requests_total": len(request_rows),
        "requests_warn": n_warn,
        "requests_failed": n_fail,
        "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in request_rows if r["latency_ms"]] or [0])), 1),
        "payload_mb": round(sum(r["payload_kb"] for r in request_rows) / 1024, 2),
        "duration_s": round(time.perf_counter() - t0, 2),
        "files": file_rows,
        "requests": request_rows,
        "checks": checks,
    }

    state.setdefault("history", []).append({
        "run_id": report["run_id"], "started_utc": report["started_utc"], "window": report["window"],
        "mode": mode, "rows": report["rows"], "overall_health": overall,
        "breakdown_events": events, "duration_s": report["duration_s"],
    })
    save_state(state)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LAST_REPORT_FILE.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    say(1.0, "Extraction finished")
    return raw, report


def load_last_report() -> dict:
    try:
        return json.loads(LAST_REPORT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
