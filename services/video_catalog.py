"""Shared video inventory for intersection summaries and Tracks Viewer."""
from fastapi import HTTPException
from services.clickhouse import CH_DB, clickhouse_query, sql_escape
from services.jobs_store import list_jobs


def video_catalog(intersection_id: str, approach_id: str | None = None) -> list[dict]:
    escaped = sql_escape(intersection_id)
    def rows(sql):
        response = clickhouse_query(sql + " FORMAT JSON", timeout=35)
        if not response.ok:
            raise HTTPException(status_code=502, detail=response.text)
        return response.json()["data"]

    assignments = rows(f"""SELECT video, argMax(approach_id, assigned_at) approach_id
        FROM {CH_DB}.video_approaches WHERE intersection_id = '{escaped}' GROUP BY video""")
    result = {r["video"]: dict(r) for r in assignments}
    for row in rows(f"""SELECT video, any(events.approach_id) approach_id FROM {CH_DB}.braking_events AS events
        WHERE intersection_id = '{escaped}' GROUP BY video HAVING uniqExact(events.approach_id) = 1"""):
        result.setdefault(row["video"], dict(row))
    for job in list_jobs():
        if str(job.get("intersection_id")) != str(intersection_id):
            continue
        digest = job.get("content_sha256")
        key = f"{digest[:16]}__{job['filename']}" if digest else job["filename"]
        record = result.setdefault(key, {"video": key, "approach_id": job.get("approach_id")})
        record.setdefault("status", job["status"])
    for row in rows(f"""SELECT video, count() trajectory_rows,
        countIf(map_m_x != 0 OR map_m_y != 0) mapped_rows,
        min(timestamp) first_timestamp, max(timestamp) last_timestamp,
        max(toUnixTimestamp64Milli(timestamp) - toInt64(round(secs * 1000))) recording_start_ms
        FROM {CH_DB}.raw WHERE intersection_id = '{escaped}' GROUP BY video"""):
        result.setdefault(row["video"], {"video": row["video"], "approach_id": None}).update(row)
    for record in result.values():
        record.setdefault("trajectory_rows", 0)
        record.setdefault("mapped_rows", 0)
        record.setdefault("first_timestamp", None)
        record.setdefault("last_timestamp", None)
        record.setdefault("recording_start_ms", None)
    return sorted((r for r in result.values() if not approach_id or r.get("approach_id") == approach_id),
                  key=lambda r: r["video"])
