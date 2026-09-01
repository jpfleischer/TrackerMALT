import datetime as dt
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import aiofiles
import pika
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi import Form as FastAPIForm

from services.clickhouse import clickhouse_query, sql_escape, CH_DB
from services.rabbitmq import get_rabbitmq_channel, IN_QUEUE, LOG_QUEUE

import os

router = APIRouter(tags=["jobs"])

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/mnt/video_pipeline/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

JOBS: dict = {}
JOBS_LOCK = threading.Lock()


def update_job_from_log(message: str) -> None:
    with JOBS_LOCK:
        jobs = list(JOBS.items())

    for job_id, job in jobs:
        filename = job.get("filename", "")

        if filename not in message:
            continue

        updated = None

        if "Processing video" in message:
            updated = ("processing", "Video is being processed")
        elif "Dropping" in message and "day/night" in message:
            updated = ("rejected", "Video rejected by the daytime filter")
        elif "start time unknown" in message:
            updated = ("rejected", "Video rejected: start time unknown")
        elif "Skipping" in message and "already in ClickHouse" in message:
            updated = ("done", "Video already processed; data is available")
        elif "Missing file inside container" in message:
            updated = ("failed", "Video file was not found by the tracker")
        elif "[ULTRA][ERROR]" in message:
            updated = ("failed", message)
        elif "[ULTRA] Done" in message:
            updated = ("done", "Processing complete; results are available")

        if updated is None:
            continue

        status, status_message = updated

        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["status"] = status
                JOBS[job_id]["message"] = status_message

                if status in {"done", "failed", "rejected"}:
                    JOBS[job_id]["completed_at"] = (
                        dt.datetime.utcnow().isoformat()
                    )


def log_queue_listener(jobs: dict, jobs_lock: threading.Lock) -> None:
    global JOBS, JOBS_LOCK
    JOBS = jobs
    JOBS_LOCK = jobs_lock

    while True:
        connection = None

        try:
            connection, channel = get_rabbitmq_channel()

            def callback(ch_, method, props, body):
                message = body.decode("utf-8", errors="replace")
                update_job_from_log(message)
                ch_.basic_ack(delivery_tag=method.delivery_tag)

            channel.basic_qos(prefetch_count=20)
            channel.basic_consume(
                queue=LOG_QUEUE,
                on_message_callback=callback,
            )

            channel.start_consuming()

        except Exception as exc:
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


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    intersection_id: Optional[str] = None,
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required")

    ext = Path(file.filename).suffix.lower()

    if ext not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(
            status_code=400,
            detail="Supported types are MP4, AVI, MOV, MKV",
        )

    filename = safe_filename(file.filename)

    save_directory = UPLOAD_DIR

    if intersection_id:
        intersection_id = intersection_id.strip()
        save_directory = UPLOAD_DIR / f"intersection_{intersection_id}"
        save_directory.mkdir(parents=True, exist_ok=True)

    save_path = save_directory / filename

    try:
        async with aiofiles.open(save_path, "wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                await output.write(chunk)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save video: {exc}",
        )

    job_id = str(uuid.uuid4())

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "filename": filename,
            "path": str(save_path),
            "intersection_id": intersection_id,
            "submitted_at": dt.datetime.utcnow().isoformat(),
            "message": "Video queued for processing",
        }

    connection = None
    channel = None

    try:
        connection, channel = get_rabbitmq_channel()
        channel.basic_publish(
            exchange="",
            routing_key=IN_QUEUE,
            body=str(save_path).encode("utf-8"),
        )

    except Exception as exc:
        try:
            save_path.unlink()
        except OSError:
            pass

        with JOBS_LOCK:
            JOBS.pop(job_id, None)

        raise HTTPException(
            status_code=503,
            detail=f"Could not queue video: {exc}",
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

    return {
        "status": "success",
        "message": "Video uploaded and queued for processing",
        "job_id": job_id,
        "filename": filename,
        "path": str(save_path),
        "queue": IN_QUEUE,
    }


@router.get("/jobs")
async def list_jobs():
    with JOBS_LOCK:
        return list(JOBS.items())


@router.get("/status/{job_id}")
async def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return job