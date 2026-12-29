import json
import asyncio
import hashlib
import os
import re
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Optional

import aiofiles
import rasterio
from services.calibration_grid import ortho_grid, require_binding
from services.geometry_validation import validate_saved_geometry
from services.calibration_profiles import calibration_tag as choose_calibration_tag
import pika
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from services.jobs_store import (
    DuplicateJob,
    TERMINAL_STATUSES,
    apply_event,
    create_job,
    delete_job,
    get_job,
    find_duplicate_job,
    list_jobs as stored_jobs,
    retry_job,
    update_job,
)
from services.rabbitmq import get_rabbitmq_channel, IN_QUEUE, LOG_QUEUE
from services.clickhouse import CH_DB, clickhouse_query, sql_escape
from services.braking_settings import DEFAULT_ACCEL_G, default_settings, validate_settings
from services.job_control import cancellation_path
from services.job_progress import with_job_progress
from services.job_recording_clock import with_recording_clock

router = APIRouter(tags=["jobs"])


def checked_settings(accel_g, speed_drop):
    try:
        return validate_settings(accel_g, speed_drop)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc))


def checked_calibration_tag(value):
    tag = value.strip() if isinstance(value, str) else ""
    if tag and not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", tag):
        raise HTTPException(400, "Invalid calibration profile")
    return tag or None


@router.get("/api/braking/settings")
def braking_defaults():
    return default_settings()


def observed_worker_job(job_id: str, attempt: int):
    job = get_job(job_id)
    if job and job.get("attempt", 1) == attempt and job["status"] in {"processing", "done"}:
        return job
    return None


@router.post("/jobs/{job_id}/recalculate")
def recalculate_braking(job_id: str, accel_g: float = Form(...), speed_drop: float = Form(...),
                        calibration_tag: Optional[str] = Form(None),
                        full_tracking: bool = Form(False)):
    settings = checked_settings(accel_g, speed_drop)
    # Serialize the status transition so repeated clicks cannot enqueue the same job twice.
    with JOBS_LOCK:
        job = get_job(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        if job["status"] != "done":
            raise HTTPException(409, "Only completed videos can be recalculated")
        if not safe_upload_path(job["path"]).is_file():
            raise HTTPException(409, "Source video is needed to read frame rate and dimensions")
        calibration = job.get("calibration")
        tag = checked_calibration_tag(calibration_tag)
        if tag:
            response = clickhouse_query(f"""SELECT count() AS count FROM trajectories.homography_metadata
                WHERE intersection_id='{sql_escape(job['intersection_id'])}'
                  AND approach_id='{sql_escape(job['approach_id'])}' AND tag='{sql_escape(tag)}' FORMAT JSON""")
            if not response.ok:
                raise HTTPException(502, "Could not check calibration profile")
            if not response.json().get('data', [{}])[0].get('count'):
                raise HTTPException(409, "Selected calibration profile does not exist for this approach")
            calibration = {**(calibration or {}), 'selected_tag': tag}
        # A full tracking request invalidates completion evidence, so retries
        # also regenerate observations rather than reusing the previous run.
        retrack = full_tracking is True
        if retrack:
            calibration = {key: value for key, value in (calibration or {}).items()
                           if key in ("tag", "selected_tag")}
        attempt = job.get("attempt", 1) + 1
        message = "Full tracking queued" if retrack else "Braking recalculation queued"
        if not update_job(job_id, "queued", message, braking_settings=settings,
                          braking_only=0 if retrack else 1, error=None, started_at=None, completed_at=None,
                          worker_id=None, calibration=calibration, attempt=attempt,
                          expected_attempt=attempt - 1, expected_statuses=("done",)):
            raise HTTPException(409, "Job changed before recalculation could be queued")
        try:
            publish_job(get_job(job_id))
        except Exception as exc:
            restored = update_job(job_id, "done", job["message"], braking_settings=job.get("braking_settings"),
                       braking_only=job.get("braking_only", 0), calibration=job.get('calibration'),
                       started_at=job.get('started_at'), completed_at=job.get('completed_at'),
                       worker_id=job.get('worker_id'), error=job.get('error'),
                       expected_attempt=attempt, expected_statuses=("queued",))
            # A restored old result is not proof that this attempt was delivered.
            accepted = observed_worker_job(job_id, attempt) if not restored else None
            if accepted:
                return accepted
            raise HTTPException(503, f"Could not queue recalculation: {exc}")
    return get_job(job_id)

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/mnt/video_pipeline/uploads"))
CONTROL_DIR = Path(
    os.getenv("JOB_CONTROL_DIR", "/mnt/video_pipeline/job_control")
)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CONTROL_DIR.mkdir(parents=True, exist_ok=True)
MAX_VIDEO_UPLOAD_BYTES = int(
    os.getenv("MAX_VIDEO_UPLOAD_BYTES", str(20 * 1024 * 1024 * 1024))
)

# Kept for compatibility with api.py's existing listener startup signature.
JOBS: dict = {}
CHUNK_LOCKS = weakref.WeakValueDictionary()


@router.post("/upload/chunk")
async def upload_video_chunk(
    file: UploadFile = File(...),
    upload_id: str = Form(...), offset: int = Form(...), total: int = Form(...),
    filename: str = Form(...), intersection_id: str = Form(...), approach_id: str = Form(...),
    accel_g: float = Form(DEFAULT_ACCEL_G), speed_drop: float = Form(0.6),
    calibration_tag: Optional[str] = Form(None),
):
    """Transfer bounded requests; finalize using the normal validation/queue path."""
    try:
        upload_id = str(uuid.UUID(upload_id))
    except ValueError:
        raise HTTPException(400, "Invalid upload identifier")
    if not 0 < total <= MAX_VIDEO_UPLOAD_BYTES or offset < 0:
        raise HTTPException(413, "Invalid video size or upload exceeds server limit")
    chunk = await file.read(8 * 1024 * 1024 + 1)
    if not chunk or len(chunk) > 8 * 1024 * 1024 or offset + len(chunk) > total:
        raise HTTPException(400, "Invalid upload chunk")
    root = UPLOAD_DIR / '.chunks'
    root.mkdir(exist_ok=True)
    partial = root / f'{upload_id}.part'
    metadata = root / f'{upload_id}.json'
    receipt = root / f'{upload_id}.result.json'
    settings = checked_settings(accel_g, speed_drop)
    calibration_tag = checked_calibration_tag(calibration_tag)
    expected = dict(filename=filename, total=total, intersection_id=intersection_id, approach_id=approach_id, braking_settings=settings)
    if calibration_tag:
        expected['calibration_tag'] = calibration_tag
    # Keep retries for one upload serialized while other uploads continue.
    upload_lock = CHUNK_LOCKS.setdefault(upload_id, asyncio.Lock())
    async with upload_lock:
        if metadata.exists():
            if json.loads(metadata.read_text()) != expected:
                raise HTTPException(409, "Upload selection changed; start a new upload")
        else:
            if offset != 0:
                raise HTTPException(409, "Upload session missing; start again")
            readiness = await run_in_threadpool(get_intersection_readiness, intersection_id, approach_id, calibration_tag, filename)
            if not readiness['ready']:
                raise HTTPException(409, readiness.get("calibration_issue") or readiness.get("geometry_issue") or "Selected camera requires an orthophoto, calibration, and geometry")
            metadata.write_text(json.dumps(expected))
        if receipt.exists():
            return json.loads(receipt.read_text())
        size = partial.stat().st_size if partial.exists() else 0
        if size == offset:
            async with aiofiles.open(partial, 'ab') as output:
                await output.write(chunk)
            size += len(chunk)
        elif size >= offset + len(chunk):
            with partial.open('rb') as previous:
                previous.seek(offset)
                if previous.read(len(chunk)) != chunk:
                    raise HTTPException(409, "Retried upload data differs from original")
        else:
            raise HTTPException(409, "Chunk offset does not match; restart upload")
        if offset + len(chunk) < total:
            return {'received': size, 'complete': False}
        if size < total:
            return {'received': size, 'complete': False}
        with partial.open('rb') as source:
            result = await upload_video(UploadFile(file=source, filename=filename), intersection_id, approach_id, accel_g, speed_drop, calibration_tag)
        result['complete'] = True
        receipt.write_text(json.dumps(result))
        partial.unlink()
        return result
JOBS_LOCK = threading.Lock()


def cancel_marker(job_id: str, attempt: int) -> Path:
    return cancellation_path(CONTROL_DIR, job_id, attempt)


def publish_job(job: dict) -> None:
    payload = json.dumps(
        {
            "type": "trackermalt.job",
            "job_id": job["id"],
            "path": job["path"],
            "filename": job["filename"],
            "intersection_id": job.get("intersection_id"),
            "approach_id": job.get("approach_id"),
            "content_sha256": job.get("content_sha256"),
            "attempt": job.get("attempt", 1),
            "braking_settings": job.get("braking_settings"),
            "braking_only": bool(job.get("braking_only")),
            # Raw rows may outlive a deleted job. A new full job must apply the
            # current tracker rather than treating those rows as its own result.
            "force_tracking": bool(job.get("force_tracking")) or (
                not job.get("braking_only") and not (job.get("calibration") or {}).get("fingerprint")
            ),
            "calibration": job.get("calibration"),
            "processing": job.get("processing"),
        }
    ).encode("utf-8")
    connection = None
    channel = None
    try:
        connection, channel = get_rabbitmq_channel()
        channel.basic_publish(
            exchange="",
            routing_key=IN_QUEUE,
            body=payload,
            properties=pika.BasicProperties(
                content_type="application/json",
                delivery_mode=2,
            ),
        )
    finally:
        try:
            if channel and channel.is_open:
                channel.close()
        except Exception:
            pass
        try:
            if connection and connection.is_open:
                connection.close()
        except Exception:
            pass


def update_job_from_log(message: str) -> None:
    try:
        event = json.loads(message)
    except json.JSONDecodeError:
        event = None
    if isinstance(event, dict) and event.get("type") == "trackermalt.job_status":
        apply_event(event)
        return

    # Free-text logs have neither a job identity nor an attempt generation.
    # A filename can be reused by another job; it cannot authorize state changes.


def log_queue_listener(jobs: dict, jobs_lock: threading.Lock) -> None:
    while True:
        connection = None
        try:
            connection, channel = get_rabbitmq_channel()

            def callback(ch_, method, props, body):
                update_job_from_log(body.decode("utf-8", errors="replace"))
                ch_.basic_ack(delivery_tag=method.delivery_tag)

            channel.basic_qos(prefetch_count=20)
            channel.basic_consume(queue=LOG_QUEUE, on_message_callback=callback)
            channel.start_consuming()
        except Exception:
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass
            time.sleep(5)


def safe_filename(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    if not name:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return name


def safe_intersection_id(value: Optional[str]) -> Optional[str]:
    if value is None or not value.strip():
        return None
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise HTTPException(status_code=400, detail="Invalid intersection ID")
    return value


def safe_upload_path(path_value: str) -> Path:
    path = Path(path_value).resolve()
    upload_root = UPLOAD_DIR.resolve()
    if path != upload_root and upload_root not in path.parents:
        raise HTTPException(status_code=400, detail="Job path is outside uploads")
    return path


def get_intersection_readiness(intersection_id: str, approach_id: Optional[str] = None,
                               calibration_tag: Optional[str] = None, video: Optional[str] = None) -> dict:
    escaped = sql_escape(intersection_id)
    approach_filter = f"AND approach_id = '{sql_escape(approach_id)}'" if approach_id else ""
    response = clickhouse_query(
        f"""
        SELECT intersection_id, approach_id, ortho_path
        FROM {CH_DB}.intersections
        WHERE intersection_id = '{escaped}'
        {approach_filter}
        ORDER BY created_at DESC LIMIT 1
        FORMAT JSON
        """,
        timeout=15,
    )
    if not response.ok:
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
    rows = response.json().get("data", [])
    if not rows:
        return {
            "intersection_id": intersection_id,
            "registered": False,
            "orthophoto": False,
            "calibration": False,
            "geometry": False,
            "ready": False,
        }

    record = rows[0]
    approach_id = str(record["approach_id"])
    profile_tag = choose_calibration_tag(video or '', approach_id, intersection_id,
        {'selected_tag': checked_calibration_tag(calibration_tag)} if calibration_tag else None)
    tag = sql_escape(profile_tag)
    approach = sql_escape(approach_id)
    status_response = clickhouse_query(
        f"""
        SELECT
            (SELECT count() FROM {CH_DB}.homography_metadata
             WHERE intersection_id = '{escaped}' AND approach_id = '{approach}'
               AND tag = '{tag}') AS calibration_count,
            (SELECT count() FROM {CH_DB}.geometry_metadata
             WHERE intersection_id = '{escaped}' AND approach_id = '{approach}') AS geometry_count
        FORMAT JSON
        """,
        timeout=15,
    )
    if not status_response.ok:
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {status_response.text}")
    status = status_response.json().get("data", [{}])[0]
    orthophoto = Path(str(record.get("ortho_path") or "")).is_file()
    calibration = False
    calibration_issue = None
    if orthophoto and int(status.get("calibration_count", 0)) > 0:
        profile = clickhouse_query(f"""SELECT h_values FROM {CH_DB}.homography_metadata
            WHERE intersection_id='{escaped}' AND approach_id='{approach}' AND tag='{tag}'
            ORDER BY created_at DESC LIMIT 1 FORMAT JSON""", timeout=15)
        if not profile.ok:
            raise HTTPException(502, "Could not check calibration matrix")
        try:
            values = profile.json().get("data", [])[0]["h_values"]
            with rasterio.open(record["ortho_path"]) as dataset:
                map_grid = ortho_grid(dataset)
                require_binding(os.getenv("CALIBRATION_DIR", "/mnt/calibration"),
                                intersection_id, approach_id,
                                profile_tag,
                                values, map_grid)
            calibration = True
        except (RuntimeError, ValueError, IndexError, KeyError, rasterio.errors.RasterioError) as exc:
            calibration_issue = str(exc)
    geometry = int(status.get("geometry_count", 0)) > 0
    geometry_issue = None
    if calibration and geometry:
        saved_geometry = clickhouse_query(f"""SELECT stopbar_points_m, divider_points_m, crs
            FROM {CH_DB}.geometry_metadata WHERE intersection_id='{escaped}'
              AND approach_id='{approach}' ORDER BY created_at DESC LIMIT 1 FORMAT JSON""", timeout=15)
        if not saved_geometry.ok:
            raise HTTPException(502, "Could not check saved geometry")
        try:
            validate_saved_geometry(saved_geometry.json().get("data", [])[0], map_grid)
        except (RuntimeError, ValueError, TypeError, IndexError, KeyError) as exc:
            geometry = False
            geometry_issue = str(exc) or "Saved geometry is unavailable; review Geometry."
    return {
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "registered": True,
        "orthophoto": orthophoto,
        "calibration": calibration,
        "geometry": geometry,
        "geometry_required": True,
        "calibration_issue": calibration_issue,
        "geometry_issue": geometry_issue,
        "ready": orthophoto and calibration and geometry,
    }


@router.get("/api/analysis/readiness/{intersection_id}")
async def analysis_readiness(intersection_id: str, approach_id: Optional[str] = None,
                             calibration_tag: Optional[str] = None, video: Optional[str] = None):
    validated = safe_intersection_id(intersection_id)
    if not validated:
        raise HTTPException(status_code=400, detail="Intersection ID is required")
    return await run_in_threadpool(get_intersection_readiness, validated, approach_id, calibration_tag, video)


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    intersection_id: Optional[str] = Form(None),
    approach_id: str = Form(...),
    accel_g: float = Form(DEFAULT_ACCEL_G), speed_drop: float = Form(0.6),
    calibration_tag: Optional[str] = Form(None),
):
    settings = checked_settings(accel_g, speed_drop)
    calibration_tag = checked_calibration_tag(calibration_tag)
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(
            status_code=400,
            detail="Supported types are MP4, AVI, MOV, MKV",
        )

    filename = safe_filename(file.filename)
    intersection_id = safe_intersection_id(intersection_id)
    if not intersection_id:
        raise HTTPException(status_code=400, detail="Intersection ID is required")
    approach_id = approach_id.strip()
    if not approach_id:
        raise HTTPException(status_code=400, detail="Select a camera / approach")
    readiness = await run_in_threadpool(get_intersection_readiness, intersection_id, approach_id, calibration_tag, filename)
    if not readiness["registered"]:
        raise HTTPException(status_code=409, detail="Intersection is not registered")
    if not readiness["orthophoto"]:
        raise HTTPException(status_code=409, detail="Intersection GeoTIFF is unavailable")
    if not readiness["calibration"]:
        raise HTTPException(status_code=409, detail=readiness.get("calibration_issue") or "Intersection has no active passing calibration")
    if not readiness.get("geometry"):
        raise HTTPException(status_code=409, detail=readiness.get("geometry_issue") or "Save stop line and divider geometry before processing this video")

    job_id = str(uuid.uuid4())
    save_directory = UPLOAD_DIR / f"intersection_{intersection_id}" / job_id
    save_directory.mkdir(parents=True, exist_ok=False)
    save_path = save_directory / filename

    digest = hashlib.sha256()
    total_bytes = 0
    try:
        async with aiofiles.open(save_path, "wb") as output:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {MAX_VIDEO_UPLOAD_BYTES // (1024 ** 3)} GB upload limit",
                    )
                digest.update(chunk)
                await output.write(chunk)
    except HTTPException:
        save_path.unlink(missing_ok=True)
        save_directory.rmdir()
        raise
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        try:
            save_directory.rmdir()
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"Could not save video: {exc}")

    content_sha256 = digest.hexdigest()
    duplicate = find_duplicate_job(content_sha256, intersection_id, approach_id)
    if duplicate:
        save_path.unlink(missing_ok=True)
        save_directory.rmdir()
        raise HTTPException(
            status_code=409,
            detail=f"This video is already job {duplicate['id']} ({duplicate['status']})",
        )

    try:
        job = create_job(
            job_id, filename, str(save_path), intersection_id,
            content_sha256=content_sha256, file_size=total_bytes,
            approach_id=approach_id, braking_settings=settings,
            calibration={'selected_tag': calibration_tag} if calibration_tag else None,
        )
    except DuplicateJob as exc:
        # A concurrent admission can win after the advisory duplicate lookup.
        # Only this request's unreferenced private copy is disposable.
        save_path.unlink(missing_ok=True)
        save_directory.rmdir()
        raise HTTPException(409, str(exc))
    try:
        await run_in_threadpool(publish_job, get_job(job_id))
    except Exception as exc:
        failed = update_job(job_id, "failed", "Could not queue video", error=str(exc),
                            expected_attempt=job.get("attempt", 1), expected_statuses=("queued",))
        if failed or not observed_worker_job(job_id, job.get("attempt", 1)):
            raise HTTPException(status_code=503, detail=f"Could not queue video: {exc}")

    return {
        "status": "success",
        "message": "Video uploaded and queued for processing",
        "job_id": job_id,
        "filename": filename,
        "path": str(save_path),
        "queue": IN_QUEUE,
        "readiness": readiness,
    }


@router.get("/jobs")
async def list_jobs():
    return await run_in_threadpool(lambda: [[job["id"], with_recording_clock(with_job_progress(job))] for job in stored_jobs()])


@router.get("/status/{job_id}")
async def get_job_status(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return await run_in_threadpool(lambda: with_recording_clock(with_job_progress(job)))


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] not in {"queued", "processing", "cancelling"}:
        raise HTTPException(
            status_code=409,
            detail=f"A {job['status']} job cannot be cancelled",
        )
    attempt = job.get("attempt", 1)
    if not update_job(
        job_id,
        "cancelling",
        "Cancellation requested; waiting for the worker to stop safely",
        expected_attempt=attempt, expected_statuses=("queued", "processing", "cancelling"),
    ):
        raise HTTPException(409, "Job changed before cancellation could be requested")
    marker = cancel_marker(job_id, attempt)
    try:
        marker.touch(exist_ok=True)
    except OSError as exc:
        if not marker.exists():
            update_job(job_id, job["status"], job["message"], expected_attempt=attempt,
                       expected_statuses=("cancelling",))
            raise HTTPException(503, f"Could not signal cancellation: {exc}")
    return get_job(job_id)


@router.post("/jobs/{job_id}/retry")
async def retry_failed_job(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] not in {"failed", "rejected", "cancelled"}:
        raise HTTPException(
            status_code=409,
            detail=f"A {job['status']} job cannot be retried",
        )
    source = safe_upload_path(job["path"])
    if not source.is_file():
        raise HTTPException(status_code=409, detail="The uploaded video is missing")
    retried = None
    try:
        retried = retry_job(job_id)
        if retried is None:
            raise HTTPException(409, "Job changed before retry could be queued")
        # Partial observations are not proof that tracking completed. Reuse
        # the existing full-regeneration path when no completed mapping exists.
        retried["force_tracking"] = not bool(retried.get("braking_only")) and not bool(
            (retried.get("calibration") or {}).get("fingerprint"))
        await run_in_threadpool(publish_job, retried)
    except DuplicateJob as exc:
        raise HTTPException(409, str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        attempt = retried["attempt"] if retried else job.get("attempt", 1)
        failed = update_job(job_id, "failed", "Could not retry job", error=str(exc),
                            expected_attempt=attempt, expected_statuses=("queued",))
        accepted = observed_worker_job(job_id, attempt) if retried and not failed else None
        if accepted:
            return accepted
        raise HTTPException(status_code=503, detail=f"Could not retry job: {exc}")
    return get_job(job_id)


@router.delete("/jobs/{job_id}")
async def remove_job(
    job_id: str,
    delete_file: bool = Query(False),
):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] not in TERMINAL_STATUSES:
        raise HTTPException(
            status_code=409,
            detail="Only completed, failed, rejected, or cancelled jobs can be removed",
        )
    source = safe_upload_path(job["path"]) if delete_file else None
    # Retain stop intent: the broker may redeliver the cancelled generation
    # after its history entry is removed. Job UUIDs are not reused.
    try:
        removed = delete_job(job_id, expected_attempt=job.get("attempt", 1), source_path=source)
    except OSError as exc:
        raise HTTPException(503, f"Could not remove source video; job history retained: {exc}")
    if not removed:
        raise HTTPException(409, "Job changed before it could be removed")
    return {"status": "success", "file_deleted": delete_file}
