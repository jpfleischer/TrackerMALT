"""Serialize event writers across the API and workers on their shared volume."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path


@contextmanager
def event_write_lock():
    directory = Path(os.getenv("JOB_CONTROL_DIR", "/mnt/video_pipeline/job_control"))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "braking_events.write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
