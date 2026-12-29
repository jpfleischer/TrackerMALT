"""Progress for current worker reports and recordings already being tracked."""
from datetime import datetime
from functools import lru_cache
import json
import math
import os
from pathlib import Path


@lru_cache(maxsize=128)
def previous_video_frames(path, mtime_ns, size, fps, width, height):
    """Read the frame count from a completed, constant-frame-rate worker output."""
    import cv2

    capture = cv2.VideoCapture(path)
    try:
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        output_fps = capture.get(cv2.CAP_PROP_FPS)
        dimensions = (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (capture.isOpened() and math.isfinite(count) and count > 0 and count.is_integer()
                and math.isclose(output_fps, fps, abs_tol=.01) and dimensions == (width, height)):
            return int(count)
    finally:
        capture.release()
    return None


def current_motion_progress(job):
    """Recover a lower bound from the current attempt's live motion-quality evidence."""
    if job.get('message') != 'Tracking vehicles':
        return None
    quality = (job.get('processing') or {}).get('motion_quality') or {}
    if not quality.get('path') or not job.get('started_at'):
        return None
    try:
        started = datetime.fromisoformat(job['started_at']).timestamp()
        root = Path(os.getenv('OUT_DIR', '/mnt/video_pipeline/tracking_ultra')).resolve()
        job_root = (root / job['id']).resolve()
        path = Path(quality['path']).resolve()
        if root not in job_root.parents or job_root not in path.parents:
            return None
        stat = path.stat()
        if stat.st_mtime < started:
            return None
        with path.open('rb') as source:
            header = json.loads(source.readline(16384))
            video_key = Path(job['path']).name
            if job.get('content_sha256'):
                video_key = f"{job['content_sha256'][:16]}__{video_key}"
            if (header.get('type') != 'header' or header.get('video') != video_key
                    or Path(header.get('source', '')).resolve() != Path(job['path']).resolve()):
                return None
            # The log is appended continuously; omit an incomplete final line
            # and read only a bounded tail, even for long recordings.
            source.seek(max(0, stat.st_size - 65536))
            if stat.st_size > 65536:
                source.readline(65536)
            lines = source.read(max(0, stat.st_size - source.tell())).splitlines(keepends=True)
        count = 0
        complete = False
        for line in lines:
            if not line.endswith(b'\n'):
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if type(row.get('frame')) is int and row['frame'] >= 0:
                count = max(count, row['frame'] + 1)
            if row.get('type') == 'footer' and row.get('complete') is True:
                complete = True
        total = None
        output = Path(job.get('output_path') or root).resolve()
        if job_root in output.parents and output.is_file():
            old_stat = output.stat()
            if old_stat.st_mtime < started:
                width, height = header['frame_size']
                total = previous_video_frames(str(output), old_stat.st_mtime_ns, old_stat.st_size,
                                              float(header['fps']), width, height)
        return {'stage': 'encoding' if complete else 'tracking', 'frames': count,
                'total_frames': total, 'total_estimated': False, 'lower_bound': True}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError):
        # Telemetry must never make the jobs endpoint fail or disrupt analysis.
        return None


def with_job_progress(job):
    if job.get('status') not in ('processing', 'cancelling'):
        return job
    progress = (job.get('processing') or {}).get('progress')
    if not isinstance(progress, dict) or progress.get('attempt') != job.get('attempt'):
        progress = current_motion_progress(job)
    elif progress.get('stage') == 'tracking' and progress.get('total_estimated'):
        previous = current_motion_progress(job)
        if previous and previous.get('total_frames'):
            progress = {**progress, 'total_frames': previous['total_frames'], 'total_estimated': False}
    return {**job, 'progress': progress}
