"""Read the first-frame clock already verified and cached by the worker."""

from datetime import datetime
import json
import os
from pathlib import Path
import re


def reported_start_time(job: dict) -> str | None:
    digest = job.get("content_sha256")
    filename = job.get("filename")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        return None
    if not isinstance(filename, str) or not filename:
        return None
    key = f"{digest[:16]}__{Path(filename).name}"
    cache = Path(os.getenv("VIDEO_BASE_DIR", "/mnt/video_pipeline")) / "state" / "timestamps" / f"{key}.json"
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("content_sha256") != digest:
            return None
        start = datetime.fromisoformat(saved["start_time"])
        return start.isoformat(sep=" ", timespec="seconds")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def with_recording_clock(job: dict) -> dict:
    return {**job, "reported_start_time": reported_start_time(job)}
