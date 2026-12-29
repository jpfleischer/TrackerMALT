"""Inventory retained recordings by the clock printed on their first frame."""

from datetime import datetime, timedelta
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess

from services.job_recording_clock import reported_start_time


@lru_cache(maxsize=1024)
def source_duration_seconds(path: str, mtime_ns: int, size: int) -> float | None:
    """Count video packets because these uploads can have corrupt frame metadata."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-count_packets", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_packets,avg_frame_rate", "-of", "json", path],
            capture_output=True, text=True, timeout=20, check=True,
        )
        stream = json.loads(result.stdout)["streams"][0]
        numerator, denominator = (int(part) for part in stream["avg_frame_rate"].split("/"))
        packets = int(stream["nb_read_packets"])
        duration = packets * denominator / numerator
        return duration if math.isfinite(duration) and duration > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
        return None


@lru_cache(maxsize=1024)
def processed_duration_seconds(path: str, mtime_ns: int, size: int) -> float | None:
    """Use the actual decoded frame count in the generated playback video."""
    import cv2

    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not all(math.isfinite(value) and value > 0 for value in (fps, frames)):
            return None
        duration = frames / fps
        return duration if math.isfinite(duration) and duration > 0 else None
    finally:
        capture.release()


@lru_cache(maxsize=1)
def _archive_manifest() -> list[dict]:
    path = Path(__file__).with_name("footage_archive_manifest.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def footage_inventory(jobs=None, *, upload_root=None, archive_manifest=None) -> dict:
    """Include job uploads and distinct indexed archive files still on disk."""
    if jobs is None:
        from services.jobs_store import list_jobs
        jobs = list_jobs()
    root = Path(upload_root or os.getenv("UPLOAD_DIR", "/mnt/video_pipeline/uploads")).resolve()
    base = root.parent
    if archive_manifest is None:
        archive_manifest = _archive_manifest() if upload_root is None else []
    videos = []
    unplaced = []
    job_keys = {(str(job.get("intersection_id")), job["filename"]) for job in jobs}
    for job in jobs:
        basic = {
            "job_id": job["id"],
            "filename": job["filename"],
            "intersection_id": job.get("intersection_id"),
            "approach_id": job.get("approach_id"),
            "status": job["status"],
        }
        start_text = reported_start_time(job)
        if start_text is None:
            unplaced.append({**basic, "reason": "Video clock unavailable"})
            continue
        path = Path(job["path"]).resolve()
        if root not in path.parents or not path.is_file():
            unplaced.append({**basic, "reason": "Uploaded source file unavailable"})
            continue
        try:
            output = job.get("output_path")
            processed = Path(output).resolve() if output else None
            duration = None
            if job["status"] == "done" and processed and root.parent in processed.parents and processed.is_file():
                stat = processed.stat()
                duration = processed_duration_seconds(str(processed), stat.st_mtime_ns, stat.st_size)
                duration_basis = "processed frames"
            if duration is None:
                stat = path.stat()
                duration = source_duration_seconds(str(path), stat.st_mtime_ns, stat.st_size)
                duration_basis = "source packets"
            if duration is None:
                raise ValueError("Unreadable duration")
            start = datetime.fromisoformat(start_text)
            end = start + timedelta(seconds=duration)
        except (OSError, ValueError, OverflowError):
            unplaced.append({**basic, "reason": "Source duration unavailable"})
            continue
        videos.append({
            **basic,
            "start": start.isoformat(sep=" ", timespec="seconds"),
            "end": end.isoformat(sep=" ", timespec="seconds"),
            "duration_seconds": round(duration, 3),
            "duration_basis": duration_basis,
            "clock_basis": "saved first-frame clock",
        })
    for entry in archive_manifest:
        basic = {
            "job_id": None,
            "filename": entry["filename"],
            "intersection_id": entry["intersection_id"],
            "approach_id": None,
            "status": "archive",
        }
        if (str(entry["intersection_id"]), entry["filename"]) in job_keys:
            continue
        path = (base / entry["relative_path"]).resolve()
        if base not in path.parents or not path.is_file():
            unplaced.append({**basic, "reason": "Archived source file unavailable"})
            continue
        try:
            stat = path.stat()
            if stat.st_size != entry["source_size"] or stat.st_mtime_ns != entry["source_mtime_ns"]:
                raise ValueError("Source changed")
            start = datetime.fromisoformat(entry["start"])
            duration = float(entry["duration_seconds"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Invalid duration")
            end = start + timedelta(seconds=duration)
        except (OSError, ValueError, OverflowError):
            unplaced.append({**basic, "reason": "Archive changed since clock reading"})
            continue
        videos.append({
            **basic,
            "start": start.isoformat(sep=" ", timespec="seconds"),
            "end": end.isoformat(sep=" ", timespec="seconds"),
            "duration_seconds": round(duration, 3),
            "duration_basis": "source packets / next clip",
            "clock_basis": entry["clock_basis"],
        })
    videos.sort(key=lambda item: (item["start"], item["filename"], item["job_id"] or ""))
    return {"videos": videos, "unplaced": unplaced}
