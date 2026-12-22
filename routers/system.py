import datetime as dt
import shutil
import time
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from services.rabbitmq import get_rabbitmq_channel, IN_QUEUE, LOG_QUEUE, RBBT_IP
from services.clickhouse import CH_DB, CH_HOST, CH_PORT, clickhouse_query

router = APIRouter(tags=["system"])

UPLOAD_DIR = Path("/mnt/video_pipeline/uploads")
RESULTS_DIR = Path("/mnt/video_pipeline/tracking_ultra")
ORTHO_DIR = Path("/mnt/orthos")
CALIBRATION_DIR = Path("/mnt/calibration")
PROCESS_STARTED = time.monotonic()


def queue_status(channel, queue_name: str) -> dict:
    result = channel.queue_declare(queue=queue_name, passive=True)
    return {
        "name": queue_name,
        "messages": result.method.message_count,
        "consumers": result.method.consumer_count,
    }


def count_files(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file())


def storage_status() -> dict:
    storage_root = Path("/mnt/video_pipeline")
    total, used, free = shutil.disk_usage(storage_root)
    used_percent = round((used / total) * 100, 1) if total else 0
    level = "critical" if used_percent >= 95 else "warning" if used_percent >= 85 else "healthy"
    return {
        "status": level,
        "path": str(storage_root),
        "total_bytes": total,
        "used_bytes": used,
        "free_bytes": free,
        "used_percent": used_percent,
        "uploaded_files": count_files(UPLOAD_DIR),
        "result_files": count_files(RESULTS_DIR),
        "orthophoto_files": sum(
            1 for path in ORTHO_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
        ) if ORTHO_DIR.is_dir() else 0,
        "calibration_records": count_files(CALIBRATION_DIR / "metadata"),
    }


def clickhouse_status() -> dict:
    started = time.monotonic()
    sql = f"""
        SELECT
            count() AS trajectory_rows,
            uniqExact(video) AS videos,
            uniqExact(intersection_id) AS intersections,
            toString(max(timestamp)) AS latest_timestamp
        FROM {CH_DB}.raw
        FORMAT JSON
    """
    response = clickhouse_query(sql, timeout=10)
    response.raise_for_status()
    row = response.json()["data"][0]
    return {
        "status": "connected",
        "host": CH_HOST,
        "port": CH_PORT,
        "database": CH_DB,
        "response_ms": round((time.monotonic() - started) * 1000),
        "trajectory_rows": int(row["trajectory_rows"]),
        "videos": int(row["videos"]),
        "intersections": int(row["intersections"]),
        "latest_timestamp": row["latest_timestamp"] or None,
    }


def configuration_status() -> dict:
    response = clickhouse_query(
        f"""
        SELECT
            (SELECT uniqExact(intersection_id) FROM {CH_DB}.intersections)
                AS registered_intersections,
            (SELECT uniqExact(intersection_id) FROM {CH_DB}.homography_metadata
             WHERE tag = 'cam_to_map') AS calibrated_intersections,
            (SELECT uniqExact(intersection_id) FROM {CH_DB}.geometry_metadata)
                AS geometry_intersections
        FORMAT JSON
        """,
        timeout=10,
    )
    response.raise_for_status()
    row = response.json()["data"][0]
    return {key: int(value) for key, value in row.items()}


@router.get("/health")
def health():
    connection = None
    channel = None
    checks = {"rabbitmq": "unavailable", "clickhouse": "unavailable"}
    errors = {}
    try:
        connection, channel = get_rabbitmq_channel()
        checks["rabbitmq"] = "connected"
    except Exception as exc:
        errors["rabbitmq"] = str(exc)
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

    try:
        clickhouse_query("SELECT 1", timeout=5).raise_for_status()
        checks["clickhouse"] = "connected"
    except Exception as exc:
        errors["clickhouse"] = str(exc)

    healthy = all(value == "connected" for value in checks.values())
    content = {"status": "healthy" if healthy else "unhealthy", **checks}
    if errors:
        content["errors"] = errors
    if not healthy:
        return JSONResponse(
            status_code=503,
            content=content,
        )
    return content


@router.get("/api/system/status")
def system_status():
    request_started = time.monotonic()
    services = {
        "api": {"status": "available"},
        "rabbitmq": {
            "status": "unavailable",
            "host": RBBT_IP,
            "error": None,
        },
        "worker": {"status": "unavailable"},
        "clickhouse": {
            "status": "unavailable",
            "host": CH_HOST,
            "port": CH_PORT,
            "database": CH_DB,
            "error": None,
        },
    }
    queues = {}
    connection = None
    channel = None

    try:
        connection, channel = get_rabbitmq_channel()
        queues["input"] = queue_status(channel, IN_QUEUE)
        queues["logs"] = queue_status(channel, LOG_QUEUE)
        services["rabbitmq"].update({"status": "connected", "error": None})
        services["worker"] = {
            "status": (
                "connected"
                if queues["input"]["consumers"] > 0
                else "unavailable"
            ),
            "consumers": queues["input"]["consumers"],
        }
    except Exception as exc:
        services["rabbitmq"]["error"] = str(exc)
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

    try:
        services["clickhouse"] = clickhouse_status()
    except Exception as exc:
        services["clickhouse"]["error"] = str(exc)

    try:
        configuration = configuration_status()
    except Exception as exc:
        configuration = {"status": "unavailable", "error": str(exc)}

    try:
        storage = storage_status()
    except Exception as exc:
        storage = {"status": "unavailable", "error": str(exc)}

    from services.jobs_store import status_counts, list_jobs

    job_counts = status_counts()
    services["worker"]["active_jobs"] = [
        {key: job.get(key) for key in ("id", "filename", "worker_id", "status")}
        for job in list_jobs() if job["status"] in {"processing", "cancelling"}
    ]

    overall = "healthy"
    if any(
        services[name]["status"] == "unavailable"
        for name in ("rabbitmq", "worker", "clickhouse")
    ):
        overall = "degraded"
    if storage.get("status") in {"warning", "critical"}:
        overall = "degraded"

    return {
        "status": overall,
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "services": services,
        "queues": queues,
        "jobs": job_counts,
        "storage": storage,
        "configuration": configuration,
        "api_uptime_seconds": round(time.monotonic() - PROCESS_STARTED),
        "response_ms": round((time.monotonic() - request_started) * 1000),
    }
