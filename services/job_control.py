"""A stop request belongs to one queued job generation, including redeliveries."""
from contextlib import closing
from pathlib import Path
import sqlite3
import re


def cancellation_path(directory, job_id, attempt):
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", job_id):
        raise ValueError("Invalid job identifier for cancellation")
    if type(attempt) is not int or not 1 <= attempt <= 2**63 - 1:
        raise ValueError("Job attempt must be a positive SQLite integer")
    return Path(directory) / f"{job_id}.attempt-{attempt}.cancel"


def job_attempt_is_active(database_path, job_id, attempt):
    """Read current admission state without creating or changing the job database."""
    cancellation_path(Path("."), job_id, attempt)  # shared identifier/generation validation
    uri = Path(database_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as connection:
        return connection.execute(
            "SELECT 1 FROM jobs WHERE id = ? AND attempt = ? "
            "AND status IN ('queued', 'processing', 'cancelling')",
            (job_id, attempt),
        ).fetchone() is not None
