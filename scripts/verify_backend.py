"""Exercise the normal Uvicorn entry point against the disposable database."""

import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Thread

import httpx
import psutil
from backend.app.config import Settings
from backend.tests.test_backend import test_complete_workflow
from dotenv import dotenv_values

from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "data/processed/backend-local"
    database = dotenv_values(output / ".env.test")["DATABASE_URL"]
    secret = secrets.token_urlsafe(48)
    settings = Settings(app_env="test", database_url=database, jwt_secret_key=secret)
    assert settings.connection_url().host == "127.0.0.1"
    assert settings.connection_url().port == 55432
    check_memory_budget(capture_snapshot(), min_available_bytes=2500000000)
    environment = {
        **os.environ,
        "DATABASE_URL": database,
        "JWT_SECRET_KEY": secret,
        "APP_ENV": "test",
        "CORS_ALLOWED_ORIGINS": "http://localhost:5173",
    }
    start = time.perf_counter()
    with (output / "uvicorn-test.log").open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--no-access-log",
            ],
            cwd=root,
            env=environment,
            stdout=log,
            stderr=log,
        )
        stop = Event()
        peak = [0]
        exceeded = Event()

        def monitor():
            process = psutil.Process(os.getpid())
            while not stop.wait(0.05):
                try:
                    rss = sum(
                        p.memory_info().rss
                        for p in [process, *process.children(recursive=True)]
                        if p.is_running()
                    )
                    peak[0] = max(peak[0], rss)
                    if rss > 2500000000:
                        exceeded.set()
                        server.terminate()
                        return
                except psutil.NoSuchProcess:
                    continue

        thread = Thread(target=monitor, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30) as client:
                for _ in range(120):
                    if server.poll() is not None:
                        raise RuntimeError("Uvicorn exited before readiness")
                    try:
                        if client.get("/health/ready").status_code == 200:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Uvicorn readiness timeout")
                startup = time.perf_counter() - start
                server_process = psutil.Process(server.pid)
                idle_rss = sum(
                    p.memory_info().rss
                    for p in [server_process, *server_process.children(recursive=True)]
                )
                assert client.get("/docs").status_code == 200
                assert client.get("/openapi.json").status_code == 200
                test_complete_workflow(client, settings)
                assert not exceeded.is_set()
                receipt = dict(
                    startup_seconds=startup,
                    startup_idle_server_rss_bytes=idle_rss,
                    elapsed_seconds=time.perf_counter() - start,
                    peak_process_tree_rss_bytes=peak[0],
                    workflow="passed",
                )
                (output / "uvicorn-verification.json").write_text(
                    json.dumps(receipt, indent=2)
                )
                print(receipt)
        finally:
            stop.set()
            thread.join()
            if server.poll() is None:
                server.terminate()
            server.wait(timeout=20)


if __name__ == "__main__":
    main()
