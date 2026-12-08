import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.chdir(ROOT_DIR)

import uvicorn
from dotenv import load_dotenv


def _should_embed_worker() -> bool:
    raw = os.getenv("EMBEDDED_WORKER", "true").strip().lower()
    return raw in ("true", "1", "yes", "on")


def main() -> None:
    load_dotenv()
    port = int(os.getenv("PORT", "7860"))
    host = os.getenv("HOST", "0.0.0.0")
    worker_proc = None

    if _should_embed_worker():
        print("[Launcher] EMBEDDED_WORKER=true -> starting ARQ worker subprocess...")
        worker_proc = subprocess.Popen(
            [sys.executable, "-m", "arq", "Backend.worker.WorkerSettings"],
            cwd=str(ROOT_DIR),
        )

    def _terminate_worker(*_args):
        if worker_proc and worker_proc.poll() is None:
            worker_proc.terminate()
            try:
                worker_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker_proc.kill()

    signal.signal(signal.SIGTERM, _terminate_worker)
    signal.signal(signal.SIGINT, _terminate_worker)

    try:
        uvicorn.run("Backend.main:app", host=host, port=port)
    finally:
        _terminate_worker()


if __name__ == "__main__":
    main()
