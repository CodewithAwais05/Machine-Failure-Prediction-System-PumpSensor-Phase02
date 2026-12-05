"""Tests for the Phase 02 raw-Parquet workflow.

Raw Parquet FILES -> authenticated Flask API -> API client -> ETL -> run history.

Everything runs on small synthetic files in a temporary folder (6 files x 2,000
rows, one reading per minute) and a real HTTP server on a free port, so the real
data in data/ is never read or changed. Run with:   python -m pytest tests -q
"""

from __future__ import annotations

import json
import socket
import threading

import numpy as np
import pandas as pd
import pytest
from werkzeug.serving import make_server

from src import api_client as ac
from src import config, raw_store, run_history
from src.config import ALL_SENSOR_COLS, HORIZON_MIN, STATUS_COL, TARGET, TIME_COL

KEY = "test-key-123"
ROWS = 2000


# ----------------------------------------------------------------------------
# synthetic data
# ----------------------------------------------------------------------------
def make_raw_files(folder, n_files=6, broken=None, rows=ROWS):
    """Write sensor_part_01..NN.parquet. broken = {(file_no, row_in_file): n_rows_broken}."""

    broken = broken or {}
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2018-04-01 00:00:00")

    for number in range(1, n_files + 1):
        offset = (number - 1) * rows
        frame = pd.DataFrame({TIME_COL: pd.date_range(start + pd.Timedelta(minutes=offset), periods=rows, freq="min")})

        for column in ALL_SENSOR_COLS:
            frame[column] = rng.normal(50, 2, rows)

        frame["sensor_15"] = np.nan  # dead sensor, 100 % empty like the real file
        frame[STATUS_COL] = "NORMAL"

        for (file_no, row), length in broken.items():
            if file_no == number:
                frame.loc[row:row + length - 1, STATUS_COL] = "BROKEN"
                frame.loc[row:row + length - 1, ALL_SENSOR_COLS[:10]] += 40
                frame.loc[row + length:row + length + 30, STATUS_COL] = "RECOVERING"

        frame.to_parquet(folder / f"sensor_part_{number:02d}.parquet", index=False)


FOUR_EVENTS = {(2, 100): 1, (3, 500): 2, (4, 1000): 1, (5, 50): 1}  # file 3 = one 2-row event


@pytest.fixture(scope="session")
def server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    from src.api import app

    http = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    http.shutdown()


@pytest.fixture()
def env(server, tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()

    monkeypatch.setenv("PUMPSENSOR_API_URL", server)
    monkeypatch.setenv("PUMPSENSOR_API_KEY", KEY)
    monkeypatch.setattr(config, "RAW_PARQUET_DIR", raw)
    monkeypatch.setattr(config, "HISTORY_DIR", tmp_path / "history")

    state = tmp_path / "state"
    monkeypatch.setattr(ac, "STATE_DIR", state)
    monkeypatch.setattr(ac, "STATE_FILE", state / "extract_state.json")
    monkeypatch.setattr(ac, "LAST_REPORT_FILE", state / "last_extract.json")
    monkeypatch.setattr(ac, "LAST_TRAIN_REPORT_FILE", state / "last_training_extract.json")
    raw_store._DESCRIBE_CACHE.clear()

    make_raw_files(raw, broken=FOUR_EVENTS)
    return raw


def get(server, path, key=KEY):
    import requests

    return requests.get(server + path, headers={"X-API-Key": key} if key is not None else {}, timeout=30)


# ----------------------------------------------------------------------------
# 1-3 API: health, authentication, discovery
# ----------------------------------------------------------------------------
def test_health_is_public(server):
    body = get(server, "/api/health", key=None).json()
    assert body["success"] and body["status"] == "healthy"


def test_api_key_authentication(server, env, monkeypatch):
    assert get(server, "/api/raw/files", key=None).status_code == 401
    assert get(server, "/api/raw/files", key="wrong").status_code == 401
    assert get(server, "/api/raw/files", key="é-non-ascii").status_code == 401  # must not become a 500
    assert get(server, "/api/raw/files").status_code == 200

    monkeypatch.delenv("PUMPSENSOR_API_KEY")
    assert get(server, "/api/raw/files").status_code == 503


def test_file_discovery_reports_rows_events_and_health(server, env):
    body = get(server, "/api/raw/files").json()

    assert body["file_count"] == 6 and body["source_health"] == "HEALTHY"
    assert body["total_rows"] == 6 * ROWS and body["total_events"] == 4
    first = body["files"][0]
    assert first["file"] == "sensor_part_01.parquet" and first["rows"] == ROWS
    assert body["files"][1]["events"] == 1 and body["files"][2]["events"] == 1  # 2 BROKEN rows = 1 event
    assert all(f["gap_from_previous_min"] == 1.0 for f in body["files"][1:])  # consecutive files
    assert "response_ms" in body


# ----------------------------------------------------------------------------
# 4 raw extraction + 6/7 missing and corrupted files
# ----------------------------------------------------------------------------
def test_raw_file_endpoint_returns_data_and_metadata(server, env):
    body = get(server, "/api/raw/file/sensor_part_02.parquet?head=50").json()
    assert body["meta"]["rows"] == 50 and body["meta"]["file"] == "sensor_part_02.parquet"
    assert body["meta"]["ts_min"] == "2018-04-02 09:20:00" and "response_ms" in body["meta"]
    assert len(body["data"]["data"]) == 50 and TIME_COL in body["data"]["columns"]


def test_invalid_missing_and_unsafe_file_names(server, env):
    assert get(server, "/api/raw/file/sensor_part_99.parquet").status_code == 404
    assert get(server, "/api/raw/file/evil.parquet").status_code == 400
    assert get(server, "/api/raw/file/..%2F..%2F.env").status_code in (400, 404)
    assert get(server, "/api/raw/file/sensor_part_01.parquet?head=abc").status_code == 400
    assert get(server, "/api/raw/file/sensor_part_01.parquet?head=0").status_code == 400


def test_corrupted_file_is_reported_not_crashing(server, env):
    (env / "sensor_part_03.parquet").write_bytes(b"this is not a parquet file")
    raw_store._DESCRIBE_CACHE.clear()

    response = get(server, "/api/raw/file/sensor_part_03.parquet")
    assert response.status_code == 422 and "corrupted" in response.json()["error"]

    listing = get(server, "/api/raw/files").json()
    assert listing["source_health"] == "DEGRADED" and listing["corrupt_files"] == ["sensor_part_03.parquet"]


# ----------------------------------------------------------------------------
# 5 automatic file rotation
# ----------------------------------------------------------------------------
def test_pipeline_runs_rotate_through_different_files(env):
    used = []
    for _ in range(7):  # 6 files, so the 7th run wraps around
        _, report = ac.extract_pipeline_batch()
        used.append(report["window"][0])

    assert used[:6] == [f"sensor_part_{i:02d}.parquet" for i in range(1, 7)]
    assert used[6] == used[0]


def test_rotation_skips_corrupted_file(env):
    (env / "sensor_part_02.parquet").write_bytes(b"broken")
    raw_store._DESCRIBE_CACHE.clear()

    used = [ac.extract_pipeline_batch()[1]["window"][0] for _ in range(3)]
    assert "sensor_part_02.parquet" not in used and len(set(used)) == 3


def test_multi_file_run_uses_consecutive_files(env):
    raw, report = ac.extract_pipeline_batch(files_per_run=2)
    assert report["window"] == ["sensor_part_01.parquet", "sensor_part_02.parquet"]
    assert report["rows"] == 2 * ROWS and report["breakdown_events"] == 1


# ----------------------------------------------------------------------------
# 8/9/10 chronology, duplicates, events, target across file boundaries
# ----------------------------------------------------------------------------
def test_combined_files_are_chronological_without_duplicates(env):
    raw, report = ac.extract_training_data("all")
    ts = pd.to_datetime(raw[TIME_COL])

    assert ts.is_monotonic_increasing and not ts.duplicated().any()
    assert len(raw) == 6 * ROWS and report["duplicate_timestamps"] == 0 and report["context_rows"] == 0


def test_duplicate_rows_between_files_are_removed_and_reported(env):
    frame = pd.read_parquet(env / "sensor_part_02.parquet")
    pd.concat([pd.read_parquet(env / "sensor_part_01.parquet").tail(10), frame]).to_parquet(
        env / "sensor_part_02.parquet", index=False
    )
    raw_store._DESCRIBE_CACHE.clear()

    raw, report = ac.extract_training_data("all")
    assert report["duplicate_timestamps"] == 10 and report["overall_health"] == "DEGRADED"
    assert not pd.to_datetime(raw[TIME_COL]).duplicated().any()


def test_event_counting_uses_contiguous_broken_runs():
    status = pd.Series(["NORMAL", "BROKEN", "BROKEN", "NORMAL", "BROKEN", " broken ", "NORMAL", "BROKEN"])
    assert raw_store.count_events(status) == 3
    assert raw_store.count_events(pd.Series([], dtype=object)) == 0


def test_early_warning_target_is_correct_across_a_file_boundary(env):
    from src.pipeline import run_pipeline

    # run 1 extracts file 01; the BROKEN row sits in file 02 (row 100) -> inside the 1440 min horizon
    raw, report = ac.extract_pipeline_batch()
    assert report["window"] == ["sensor_part_01.parquet"]
    assert report["context_file"] == "sensor_part_02.parquet" and report["context_rows"] == HORIZON_MIN

    result = run_pipeline(save=False, make_figs=False, raw_df=raw, trim_after=report["trim_after"])
    final = result["final"]

    assert len(final) == ROWS                                  # look-ahead rows were removed again
    assert final[TARGET].iloc[-1] == 1                         # last minute of file 01: failure < 24 h away
    assert final[TARGET].iloc[0] == 0                          # start of file 01: failure is > 24 h away
    assert pd.Timestamp(final[TIME_COL].max()) == pd.Timestamp(report["trim_after"])

    # without look-ahead rows the same row would be wrongly labelled 0
    no_context = raw[pd.to_datetime(raw[TIME_COL]) <= pd.Timestamp(report["trim_after"])]
    assert run_pipeline(save=False, make_figs=False, raw_df=no_context)["final"][TARGET].iloc[-1] == 0


def test_full_etl_on_one_file_without_breakdowns(env):
    from src.pipeline import run_pipeline

    raw, report = ac.extract_pipeline_batch()
    assert report["breakdown_events"] == 0                     # a file without events must not fail the run
    result = run_pipeline(save=False, make_figs=False, raw_df=raw, trim_after=report["trim_after"])
    assert result["final"].isna().sum().sum() == 0 and result["report"]["pydantic_rejected_rows"] == 0


# ----------------------------------------------------------------------------
# 11/12 training data: enough events, or a clear error
# ----------------------------------------------------------------------------
def test_training_window_extends_until_enough_events(env):
    raw, report = ac.extract_training_data("window", min_events=4)

    assert report["window"] == [f"sensor_part_{i:02d}.parquet" for i in range(1, 6)]
    assert report["breakdown_events"] == 4 and report["context_file"] == "sensor_part_06.parquet"
    assert report["auto_extended_with"][0] == "sensor_part_02.parquet"


def test_training_all_collects_every_file(env):
    raw, report = ac.extract_training_data("all", min_events=4)
    assert len(report["window"]) == 6 and report["breakdown_events"] == 4 and len(raw) == 6 * ROWS


@pytest.mark.parametrize("scope", ["all", "window"])
def test_insufficient_events_gives_a_clear_error(env, scope):
    for path in env.glob("*.parquet"):
        path.unlink()
    make_raw_files(env, broken={(2, 100): 1, (4, 10): 1})  # only 2 events exist
    raw_store._DESCRIBE_CACHE.clear()

    with pytest.raises(ac.InsufficientEventsError) as error:
        ac.extract_training_data(scope, min_events=4)

    assert "Only 2 breakdown event(s)" in str(error.value) and error.value.partial["window"]


def test_training_refuses_a_gap_in_the_series(env):
    (env / "sensor_part_03.parquet").write_bytes(b"broken")
    raw_store._DESCRIBE_CACHE.clear()

    with pytest.raises(ac.ApiError, match="sensor_part_03"):
        ac.extract_training_data("all")


def test_wrong_api_key_fails_with_clear_message(env, monkeypatch):
    # the in-process test server reads the same environment, so only the CLIENT's key is changed
    monkeypatch.setattr(ac, "api_key", lambda: "wrong")
    with pytest.raises(ac.ApiError, match="rejected the key"):
        ac.extract_pipeline_batch()


# ----------------------------------------------------------------------------
# 14/15 run history
# ----------------------------------------------------------------------------
def test_run_history_records_success_and_failure(env):
    ok = run_history.add_record({"run_id": run_history.new_run_id(), "status": "SUCCESS", "source_files": ["a"]}, {"x": 1})
    bad = run_history.add_record({"run_id": run_history.new_run_id(), "status": "FAILED", "error": "API down"})

    records = run_history.load_history()
    assert [r["status"] for r in records] == ["SUCCESS", "FAILED"] and records[1]["error"] == "API down"
    assert run_history.load_report(ok["run_id"]) == {"x": 1} and run_history.load_report(bad["run_id"]) == {}


def test_deleting_history_never_touches_permanent_files(env, tmp_path):
    sentinels = {
        "model": tmp_path / "outputs" / "models" / "pump_failure_pipeline.joblib",
        "metadata": tmp_path / "outputs" / "models" / "model_metadata.json",
        "processed": tmp_path / "data" / "processed" / "training_features.csv",
        "monthly": tmp_path / "data" / "parquet" / "year=2018" / "month=4" / "part-00000.parquet",
    }
    for path in sentinels.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("keep me")

    raw_before = sorted(p.name for p in env.glob("*.parquet"))
    ids = [run_history.add_record({"run_id": run_history.new_run_id()}, {"r": i})["run_id"] for i in range(3)]

    assert run_history.delete_records([ids[0], "../../outputs/models/model_metadata", "not-an-id"]) == 1
    assert [r["run_id"] for r in run_history.load_history()] == ids[1:]
    assert run_history.load_report(ids[0]) == {}

    assert run_history.clear_history() == 2 and run_history.load_history() == []
    assert not list((tmp_path / "history" / "reports").glob("*.json"))

    assert all(p.read_text() == "keep me" for p in sentinels.values())
    assert sorted(p.name for p in env.glob("*.parquet")) == raw_before


def test_damaged_history_file_does_not_crash(env, tmp_path):
    (tmp_path / "history").mkdir()
    (tmp_path / "history" / "run_history.json").write_text("{not json")
    assert run_history.load_history() == []
    run_history.add_record({"run_id": run_history.new_run_id(), "status": "SUCCESS"})
    assert len(run_history.load_history()) == 1
