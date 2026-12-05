"""Flask REST API for the PumpSensor Parquet dataset.

Primary source (Phase 02): the 25 chronological raw files in data/raw/
    GET /api/raw/files               discovery + health of every raw file
    GET /api/raw/file/<name>?head=N  one raw file (or its first N rows) + metadata

Older monthly-partition endpoints (/api/data/..., /api/files, /api/stats) are kept.
"""

import hmac
import json
import logging
import os
import time
from functools import wraps

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException

from src.config import BASE_DIR
from src.raw_store import (
    RawFileError,
    frame_metadata,
    read_raw_file,
    scan_raw_files,
)
from src.parquet_store import (
    get_dataset_stats,
    read_latest,
    read_partition,
    read_random_batch,
    read_time_range,
)

# Load secrets from the project-root .env file.
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"


def require_api_key(view_function):
    """Protect an endpoint using the X-API-Key request header."""

    @wraps(view_function)
    def decorated(*args, **kwargs):
        configured_key = os.getenv("PUMPSENSOR_API_KEY")

        if not configured_key:
            return jsonify({
                "success": False,
                "error": "API authentication is not configured.",
            }), 503

        supplied_key = request.headers.get("X-API-Key", "")

        if not hmac.compare_digest(
            supplied_key.encode("utf-8"),
            configured_key.encode("utf-8"),
        ):
            return jsonify({
                "success": False,
                "error": "Missing or invalid API key.",
            }), 401

        return view_function(*args, **kwargs)

    return decorated


def parse_limit(default=100, maximum=10_000):
    """Read and validate the limit query parameter."""

    raw_limit = request.args.get("limit", str(default))

    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        raise ValueError("The limit parameter must be an integer.")

    if limit < 1 or limit > maximum:
        raise ValueError(
            f"Limit must be between 1 and {maximum}."
        )

    return limit


def parse_head(maximum=100_000):
    """Read and validate the optional head query parameter (first N rows)."""

    raw_head = request.args.get("head")

    if raw_head is None:
        return None

    try:
        head = int(raw_head)
    except (TypeError, ValueError):
        raise ValueError("The head parameter must be an integer.")

    if head < 1 or head > maximum:
        raise ValueError(f"head must be between 1 and {maximum}.")

    return head


def dataframe_to_records(df):
    """Convert a DataFrame into JSON-safe records."""

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso",
        )
    )


def create_app():
    """Create and configure the Flask application."""

    app = Flask(__name__)

    @app.get("/api/health")
    def health():
        """Public service health check."""

        return jsonify({
            "success": True,
            "service": "PumpSensor API",
            "status": "healthy",
            "api_version": API_VERSION,
        })

    @app.get("/api/stats")
    @require_api_key
    def dataset_stats():
        """Return dataset-level metadata and statistics."""

        return jsonify({
            "success": True,
            "data": get_dataset_stats(),
        })

    @app.get("/api/files")
    @require_api_key
    def list_files():
        """List available monthly Parquet partitions."""

        stats = get_dataset_stats()

        return jsonify({
            "success": True,
            "partition_count": stats["partition_count"],
            "partitions": stats["partitions"],
        })

    @app.get("/api/raw/files")
    @require_api_key
    def raw_files():
        """Discover the raw Parquet files and report the health of each one."""

        started = time.perf_counter()

        files = scan_raw_files()

        usable = [f for f in files if f["status"] != "CORRUPT"]
        corrupt = [f["file"] for f in files if f["status"] == "CORRUPT"]

        if not usable:
            source_health = "FAILED"
        elif corrupt or any(f["status"] == "WARN" for f in files):
            source_health = "DEGRADED"
        else:
            source_health = "HEALTHY"

        return jsonify({
            "success": True,
            "source_health": source_health,
            "file_count": len(files),
            "usable_files": len(usable),
            "corrupt_files": corrupt,
            "total_rows": int(sum(f["rows"] or 0 for f in files)),
            "total_events": int(sum(f["events"] for f in files)),
            "files": files,
            "response_ms": round((time.perf_counter() - started) * 1000, 1),
        })

    @app.get("/api/raw/file/<name>")
    @require_api_key
    def raw_file(name):
        """Return one raw file (all rows, or the first `head` rows) with metadata."""

        started = time.perf_counter()

        head = parse_head()

        df = read_raw_file(name, head=head)

        meta = frame_metadata(df, name)
        meta["head"] = head
        meta["status"] = "OK"

        # The payload is built by pandas directly (compact "split" layout, NaN -> null).
        data_json = df.to_json(orient="split", date_format="iso", index=False)

        meta["response_ms"] = round((time.perf_counter() - started) * 1000, 1)

        body = (
            '{"success": true, "meta": '
            + json.dumps(meta)
            + ', "data": '
            + data_json
            + "}"
        )

        return Response(body, mimetype="application/json")

    @app.get("/api/data/random")
    @require_api_key
    def random_data():
        """Return a random sample of existing sensor readings."""

        limit = parse_limit(default=100, maximum=10_000)

        df = read_random_batch(limit=limit)

        return jsonify({
            "success": True,
            "count": len(df),
            "data": dataframe_to_records(df),
        })

    @app.get("/api/data/latest")
    @require_api_key
    def latest_data():
        """Return the latest sensor readings."""

        limit = parse_limit(default=100, maximum=10_000)

        df = read_latest(limit=limit)

        return jsonify({
            "success": True,
            "count": len(df),
            "data": dataframe_to_records(df),
        })

    @app.get("/api/data/time-range")
    @require_api_key
    def time_range_data():
        """Return readings within a requested timestamp range."""

        start = request.args.get("start")
        end = request.args.get("end")

        if not start or not end:
            raise ValueError(
                "Both start and end query parameters are required."
            )

        limit = parse_limit(
            default=10_000,
            maximum=100_000,
        )

        df = read_time_range(
            start=start,
            end=end,
            limit=limit,
        )

        return jsonify({
            "success": True,
            "count": len(df),
            "data": dataframe_to_records(df),
        })

    @app.get("/api/data/partition/<int:year>/<int:month>")
    @require_api_key
    def partition_data(year, month):
        """Return a limited number of rows from a monthly partition."""

        limit = parse_limit(default=1000, maximum=10_000)

        df = read_partition(year=year, month=month)

        # Keep the API response bounded.
        df = df.head(limit)

        return jsonify({
            "success": True,
            "year": year,
            "month": month,
            "count": len(df),
            "limit": limit,
            "data": dataframe_to_records(df),
        })

    @app.errorhandler(ValueError)
    def handle_value_error(error):
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400

    @app.errorhandler(FileNotFoundError)
    def handle_file_not_found(error):
        return jsonify({
            "success": False,
            "error": str(error),
        }), 404

    @app.errorhandler(RawFileError)
    def handle_corrupted_file(error):
        logger.warning("Raw file problem: %s", error)

        return jsonify({
            "success": False,
            "error": str(error),
        }), 422

    @app.errorhandler(HTTPException)
    def handle_http_error(error):
        return jsonify({
            "success": False,
            "error": error.description,
        }), error.code

    @app.errorhandler(Exception)
    def handle_unexpected_error(error):
        logger.exception("Unexpected API error: %s", error)

        return jsonify({
            "success": False,
            "error": "An internal server error occurred.",
        }), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
