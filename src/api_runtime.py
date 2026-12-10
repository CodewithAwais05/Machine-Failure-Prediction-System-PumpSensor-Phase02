
"""
Start the Phase-01 FastAPI service inside the Streamlit process.

This allows local Streamlit and Streamlit Cloud to use the same
FastAPI service without requiring a separate hosting platform.
"""

import threading
import time

import requests
import uvicorn

from api.main import app as fastapi_app


HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"

_server = None
_server_thread = None
_server_lock = threading.Lock()


def start_api(timeout: int = 20) -> dict:
    """Start FastAPI once and wait until its health endpoint responds."""

    global _server, _server_thread

    # Check whether the API is already running.
    try:
        response = requests.get(
            f"{BASE_URL}/health",
            timeout=2,
        )

        if response.status_code == 200:
            return {
                "online": True,
                "started_by_app": False,
                "url": BASE_URL,
            }

    except requests.RequestException:
        pass

    with _server_lock:

        if _server_thread is None or not _server_thread.is_alive():

            config = uvicorn.Config(
                app=fastapi_app,
                host=HOST,
                port=PORT,
                log_level="warning",
                access_log=False,
            )

            _server = uvicorn.Server(config)

            _server_thread = threading.Thread(
                target=_server.run,
                daemon=True,
                name="phase01-fastapi",
            )

            _server_thread.start()

    # Wait for the API to become available.
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if _server_thread is None or not _server_thread.is_alive():
            break

        try:
            response = requests.get(
                f"{BASE_URL}/health",
                timeout=2,
            )

            if response.status_code == 200:
                return {
                    "online": True,
                    "started_by_app": True,
                    "url": BASE_URL,
                }

        except requests.RequestException:
            pass

        time.sleep(0.3)

    raise RuntimeError(
        "Phase-01 FastAPI could not start. "
        "Check the Streamlit logs for the startup error."
    )
