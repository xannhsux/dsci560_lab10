"""Run the actual API in a separate process with an isolated test database."""
import contextlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]

@contextlib.contextmanager
def running_api(database_url=None):
    with tempfile.TemporaryDirectory(prefix="rag-api-") as directory:
        env = os.environ.copy()
        env.update({
            "DATABASE_URL": database_url or f"sqlite+aiosqlite:///{directory}/test.sqlite3",
            "JWT_SECRET": "isolated-test-secret-not-for-deployment",
            "LLM_API_BASE": "http://127.0.0.1:1/v1",
            "LLM_API_KEY": "",
        })
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base_url = f"http://127.0.0.1:{port}"
        with open(Path(directory) / "server.log", "w+") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
                 "--port", str(port), "--no-access-log"],
                cwd=ROOT / "groupchat_app_src/backend", env=env,
                stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 40
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read())
                    try:
                        if httpx.get(base_url + "/api/messages", timeout=1).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.1)
                else:
                    log.seek(0)
                    raise RuntimeError("API startup timed out: " + log.read())
                yield base_url
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
