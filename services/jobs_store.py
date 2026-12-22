from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import os
import json
import sqlite3
from pathlib import Path
from typing import Iterator, Optional


DB_PATH = Path(
    os.getenv("JOBS_DB_PATH", "/mnt/video_pipeline/state/jobs.sqlite3")
)
TERMINAL_STATUSES = {"done", "failed", "rejected", "cancelled"}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=10000")
        # SQLite's transaction context commits/rolls back but does not close.
        with connection:
            yield connection
    finally:
        connection.close()


def initialize() -> None:
    with connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                intersection_id TEXT,
                status TEXT NOT NULL,
                message TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                attempt INTEGER NOT NULL DEFAULT 1,
                output_path TEXT,
                error TEXT,
                content_sha256 TEXT,
                file_size INTEGER
            )
            """
        )
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
        }
        if "content_sha256" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN content_sha256 TEXT")
        if "file_size" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN file_size INTEGER")
        if "approach_id" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN approach_id TEXT")
        if "worker_id" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN worker_id TEXT")
        if "braking_settings" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN braking_settings TEXT")
        if "braking_only" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN braking_only INTEGER DEFAULT 0")
        if "calibration" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN calibration TEXT")
        if "processing" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN processing TEXT")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs(status)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS jobs_submitted_idx ON jobs(submitted_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS jobs_hash_idx ON jobs(content_sha256)"
        )


def row_to_dict(row: sqlite3.Row) -> dict:
    result = dict(row)
    result["braking_settings"] = json.loads(result.get("braking_settings") or "null")
    result["calibration"] = json.loads(result.get("calibration") or "null")
    result["processing"] = json.loads(result.get("processing") or "null")
    return result


class DuplicateJob(RuntimeError):
    def __init__(self, job):
        self.job = job
        super().__init__(f"This video is already job {job['id']} ({job['status']})")


def _find_duplicate(connection, content_sha256, intersection_id, approach_id, exclude_id=None):
    if not content_sha256:
        return None
    row = connection.execute(
        """SELECT * FROM jobs
           WHERE content_sha256 = ? AND intersection_id = ?
             AND (approach_id = ? OR approach_id IS NULL)
             AND status IN ('queued', 'processing', 'cancelling', 'done')
             AND (? IS NULL OR id != ?)
           ORDER BY submitted_at DESC LIMIT 1""",
        (content_sha256, intersection_id, approach_id, exclude_id, exclude_id),
    ).fetchone()
    return row_to_dict(row) if row is not None else None


def create_job(
    job_id: str,
    filename: str,
    path: str,
    intersection_id: Optional[str],
    content_sha256: Optional[str] = None,
    file_size: Optional[int] = None,
    approach_id: Optional[str] = None,
    braking_settings=None,
    calibration=None,
) -> dict:
    now = utc_now()
    with connect() as connection:
        # Admission and reservation share one write transaction across API processes.
        connection.execute("BEGIN IMMEDIATE")
        duplicate = _find_duplicate(connection, content_sha256, intersection_id, approach_id)
        if duplicate:
            raise DuplicateJob(duplicate)
        connection.execute(
            """
            INSERT INTO jobs (
                id, filename, path, intersection_id, status, message,
                submitted_at, updated_at, content_sha256, file_size, approach_id,
                braking_settings, calibration
            ) VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                filename,
                path,
                intersection_id,
                "Video queued for processing",
                now,
                now,
                content_sha256,
                file_size,
                approach_id,
                json.dumps(braking_settings) if braking_settings is not None else None,
                json.dumps(calibration) if calibration is not None else None,
            ),
        )
    return get_job(job_id)


def find_duplicate_job(
    content_sha256: str,
    intersection_id: str,
    approach_id: Optional[str] = None,
) -> Optional[dict]:
    with connect() as connection:
        return _find_duplicate(connection, content_sha256, intersection_id, approach_id)


def get_job(job_id: str) -> Optional[dict]:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
    return row_to_dict(row) if row else None


def list_jobs() -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM jobs ORDER BY submitted_at DESC"
        ).fetchall()
    return [row_to_dict(row) for row in rows]


def update_job(job_id: str, status: str, message: str, *, expected_attempt=None,
               expected_statuses=None, **values) -> bool:
    allowed = {"output_path", "error", "started_at", "completed_at", "attempt", "worker_id", "braking_settings", "braking_only", "calibration", "processing"}
    assignments = ["status = ?", "message = ?", "updated_at = ?"]
    parameters = [status, message, utc_now()]
    for key, value in values.items():
        if key not in allowed:
            continue
        assignments.append(f"{key} = ?")
        if key in {"braking_settings", "calibration", "processing"}:
            value = json.dumps(value)
        parameters.append(value)
    parameters.append(job_id)
    condition = "id = ?"
    if expected_attempt is not None:
        condition += " AND attempt = ?"
        parameters.append(expected_attempt)
    if expected_statuses is not None:
        condition += " AND status IN (" + ",".join("?" for _ in expected_statuses) + ")"
        parameters.extend(expected_statuses)
    with connect() as connection:
        result = connection.execute(
            f"UPDATE jobs SET {', '.join(assignments)} WHERE {condition}",
            parameters,
        )
    return result.rowcount > 0


def apply_event(event: dict) -> bool:
    job_id = str(event.get("job_id", "")).strip()
    status = str(event.get("status", "")).strip()
    # Untagged structured messages are compatible only with an active first
    # attempt. They cannot identify any retry or recalculation generation.
    attempt = event.get("attempt", 1)
    if (not job_id or status not in TERMINAL_STATUSES | {"processing"} or
            type(attempt) is not int or not 1 <= attempt <= 2**63 - 1):
        return False
    message = str(event.get("message") or status.replace("_", " ").title())
    values = {}
    if event.get("worker_id"):
        values["worker_id"] = str(event["worker_id"])
    if status == "processing":
        values["started_at"] = event.get("started_at") or utc_now()
    if status in TERMINAL_STATUSES:
        values["completed_at"] = event.get("completed_at") or utc_now()
    if event.get("output_path"):
        values["output_path"] = str(event["output_path"])
    if event.get("error"):
        values["error"] = str(event["error"])
    if isinstance(event.get("calibration"), dict):
        values["calibration"] = event["calibration"]
    if isinstance(event.get("processing"), dict):
        values["processing"] = event["processing"]
    active = ("queued", "processing") if status == "processing" else ("queued", "processing", "cancelling")
    return update_job(job_id, status, message, expected_attempt=attempt,
                      expected_statuses=active, **values)


def retry_job(job_id: str) -> Optional[dict]:
    now = utc_now()
    with connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        job = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if job is None or job["status"] not in {"failed", "rejected", "cancelled"}:
            return None
        duplicate = _find_duplicate(connection, job["content_sha256"], job["intersection_id"],
                                    job["approach_id"], exclude_id=job_id)
        if duplicate:
            raise DuplicateJob(duplicate)
        result = connection.execute(
            """
            UPDATE jobs
            SET status = 'queued', message = ?, updated_at = ?,
                started_at = NULL, completed_at = NULL,
                error = NULL, worker_id = NULL, attempt = attempt + 1
            WHERE id = ? AND status IN ('failed', 'rejected', 'cancelled')
            """,
            ("Retry queued for processing", now, job_id),
        )
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone() if result.rowcount else None
    return row_to_dict(row) if row is not None else None


def delete_job(job_id: str, *, expected_attempt: int, source_path=None) -> bool:
    with connect() as connection:
        result = connection.execute(
            """DELETE FROM jobs WHERE id = ? AND attempt = ?
               AND status IN ('done', 'failed', 'rejected', 'cancelled')""",
            (job_id, expected_attempt),
        )
        if not result.rowcount:
            return False
        # Keep the write lock through unlink: a retry cannot queue in between.
        # An unlink failure rolls back the history deletion.
        if source_path is not None:
            Path(source_path).unlink(missing_ok=True)
    return result.rowcount > 0


def status_counts() -> dict:
    counts = {
        key: 0
        for key in (
            "queued", "processing", "cancelling", "done", "failed",
            "rejected", "cancelled"
        )
    }
    with connect() as connection:
        rows = connection.execute(
            "SELECT status, count(*) AS count FROM jobs GROUP BY status"
        ).fetchall()
    for row in rows:
        counts[row["status"]] = row["count"]
    counts["total"] = sum(row["count"] for row in rows)
    return counts


initialize()
