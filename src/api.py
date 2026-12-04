"""Flask REST API for the PumpSensor Parquet dataset."""

import hmac
import json
import logging
import os
from functools import wraps

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from src.config import BASE_DIR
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

        if not hmac.compare_digest(supplied_key, configured_key):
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
