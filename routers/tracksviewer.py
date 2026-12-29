from services.event_publication import event_write_lock
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import requests
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse, JSONResponse
import io
from openpyxl import Workbook
from services.event_freshness import mark_calibration_staleness
from services.seekable_video import seekable_video

from services.clickhouse import (
    clickhouse_query,
    sql_escape,
)

router = APIRouter(
    prefix="/api/tracksviewer",
    tags=["tracksviewer"],
)

ORTHO_DIR = Path(os.getenv("ORTHO_DIR", "/mnt/orthos"))
VIDEO_OUTPUT_DIR = Path(os.getenv("OUT_DIR", "/mnt/video_pipeline/tracking_ultra"))
UPLOAD_KEY_PREFIX = re.compile(r"^[0-9a-fA-F]{16}__")
MAX_TRACK_ROWS = int(os.getenv("TRACKSVIEWER_MAX_ROWS", "300000"))
MAX_WINDOW_SECONDS = int(os.getenv("TRACKSVIEWER_MAX_WINDOW_SECONDS", "3600"))
EVENT_PAGE_SIZE = int(os.getenv("TRACKSVIEWER_EVENT_PAGE_SIZE", "500"))
MAX_EXPORT_ROWS = int(os.getenv("TRACKSVIEWER_MAX_EXPORT_ROWS", "1000000"))


def ch_query(sql: str) -> requests.Response:
    try:
        return clickhouse_query(sql, timeout=35)
    except requests.RequestException as exc:
        raise HTTPException(status_code=504, detail="ClickHouse query timed out or is unavailable") from exc


def video_approach_filter(intersection_id: str, approach_id: Optional[str]) -> str:
    if not approach_id:
        return ""
    return f"""AND video IN (
        SELECT video FROM trajectories.video_approaches
        WHERE intersection_id = '{sql_escape(intersection_id)}'
        GROUP BY video
        HAVING argMax(approach_id, assigned_at) = '{sql_escape(approach_id)}'
        UNION DISTINCT
        SELECT video FROM trajectories.braking_events
        WHERE intersection_id = '{sql_escape(intersection_id)}'
          AND approach_id = '{sql_escape(approach_id)}'
          AND video NOT IN (SELECT video FROM trajectories.video_approaches
                            WHERE intersection_id = '{sql_escape(intersection_id)}')
    )"""


def normalize_time_window(
    start_datetime: Optional[str],
    end_datetime: Optional[str],
) -> tuple[str, str]:
    if not start_datetime or not end_datetime:
        raise HTTPException(status_code=422, detail="Start time and window are required")
    try:
        start = datetime.fromisoformat(start_datetime)
        end = datetime.fromisoformat(end_datetime)
        # Browser inputs without an offset already use the UTC recording clock.
        # Normalize explicit offsets before stripping them for ClickHouse, and
        # before comparing durations with timezone-free browser inputs.
        start, end = (value.astimezone(timezone.utc).replace(tzinfo=None)
                      if value.tzinfo is not None else value for value in (start, end))
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail="Invalid date/time value") from exc
    seconds = (end - start).total_seconds()
    if seconds <= 0:
        raise HTTPException(status_code=422, detail="The end time must be after the start time")
    if seconds > MAX_WINDOW_SECONDS:
        raise HTTPException(status_code=422, detail=f"Time window cannot exceed {MAX_WINDOW_SECONDS} seconds")
    # Browsers are allowed to omit the seconds component when it is zero.
    # ClickHouse's DateTime64 parser is stricter, so always send a complete
    # timestamp with millisecond precision to the query.
    return (
        start.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        end.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
    )


@router.get("/intersections")
def list_intersections():
    sql = """
    SELECT DISTINCT intersection_id
    FROM trajectories.raw
    WHERE map_m_x != 0 AND map_m_y != 0
    ORDER BY intersection_id
    FORMAT JSONEachRow
    """

    response = ch_query(sql)

    if not response.ok:
        raise HTTPException(
            status_code=500,
            detail=f"ClickHouse error: {response.text}",
        )

    results = []

    for line in response.text.splitlines():
        if line.strip():
            results.append(json.loads(line))

    return results


@router.get("/videos")
def list_videos(
    intersection_id: str = Query(...),
    approach_id: Optional[str] = Query(None),
):
    from services.video_catalog import video_catalog
    return video_catalog(intersection_id, approach_id)

@router.get("/approaches")
def list_approaches(intersection_id: str = Query(...)):
    sql = f"""
    SELECT DISTINCT approach_id
    FROM (
        SELECT intersection_id, approach_id FROM trajectories.video_approaches
        UNION ALL SELECT intersection_id, approach_id FROM trajectories.intersections
        UNION ALL SELECT intersection_id, approach_id FROM trajectories.braking_events
    )
    WHERE intersection_id = '{sql_escape(intersection_id)}'
    ORDER BY approach_id
    FORMAT JSONEachRow
    """
    response = ch_query(sql)
    if not response.ok:
        raise HTTPException(status_code=500, detail=f"ClickHouse error: {response.text}")
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


@router.get("/events")
def list_braking_events(
    intersection_id: str = Query(...),
    approach_id: Optional[str] = Query(None),
    video: Optional[str] = Query(None),
    limit: int = Query(EVENT_PAGE_SIZE, ge=1, le=2000),
    offset: int = Query(0, ge=0),
):
    conditions = [f"e.intersection_id = '{sql_escape(intersection_id)}'"]
    if approach_id:
        conditions.append(f"e.approach_id = '{sql_escape(approach_id)}'")
    if video:
        conditions.append(f"e.video = '{sql_escape(video)}'")
    sql = f"""
    SELECT e.intersection_id, e.approach_id, e.video, e.track_id, e.class,
           e.t_start, e.t_end, e.v_start, e.v_end, e.dv, e.a_min, e.avg_decel,
           e.severity, e.created_at, e.event_ts,
           JSONExtractString(e.trajectory_snapshot, 'source') AS detection_source,
           (g.geometry_updated_at > e.created_at) AS needs_recalculation
    FROM trajectories.braking_events e
    LEFT JOIN (SELECT intersection_id, approach_id, max(created_at) geometry_updated_at
               FROM trajectories.geometry_metadata GROUP BY intersection_id, approach_id) g
      ON e.intersection_id=g.intersection_id AND e.approach_id=g.approach_id
    WHERE {' AND '.join(conditions)}
    ORDER BY coalesce(e.event_ts, toDateTime64(e.created_at, 3)), e.created_at,
             e.approach_id, e.video, e.track_id, e.t_start, e.t_end, e.severity
    LIMIT {int(limit) + 1} OFFSET {int(offset)}
    FORMAT JSONEachRow
    """
    response = ch_query(sql)
    if not response.ok:
        raise HTTPException(status_code=500, detail=f"ClickHouse error: {response.text}")
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    page = events[:limit]
    mark_calibration_staleness(page, intersection_id)
    return {"events": page, "has_more": len(events) > limit, "offset": offset}


@router.delete("/events")
def delete_braking_event(
    intersection_id: str = Query(...), approach_id: str = Query(...),
    video: str = Query(...), track_id: int = Query(...),
    t_start: float = Query(...), t_end: float = Query(...),
    created_at: str = Query(...),
):
    sql = f"""
    ALTER TABLE trajectories.braking_events DELETE WHERE
      intersection_id = '{sql_escape(intersection_id)}'
      AND approach_id = '{sql_escape(approach_id)}'
      AND video = '{sql_escape(video)}'
      AND track_id = {int(track_id)}
      AND abs(t_start - {float(t_start)}) < 0.000001
      AND abs(t_end - {float(t_end)}) < 0.000001
      AND created_at = '{sql_escape(created_at)}'
    SETTINGS mutations_sync = 1
    """
    with event_write_lock():
        response = ch_query(sql)
        if not response.ok:
            raise HTTPException(status_code=500, detail=f"ClickHouse error: {response.text}")
    return {"status": "deleted"}


@router.get("/events/trajectory")
def get_braking_event_trajectory(
    intersection_id: str = Query(...), approach_id: str = Query(...),
    video: str = Query(...), track_id: int = Query(..., ge=0),
    t_start: float = Query(...), t_end: float = Query(...),
    created_at: str = Query(...),
):
    """Return the saved detection inputs from this exact published event row."""
    import math
    if not math.isfinite(t_start) or not math.isfinite(t_end):
        raise HTTPException(status_code=422, detail="Invalid event time")
    sql = f"""
    SELECT trajectory_snapshot FROM trajectories.braking_events
    WHERE intersection_id = '{sql_escape(intersection_id)}'
      AND approach_id = '{sql_escape(approach_id)}'
      AND video = '{sql_escape(video)}'
      AND track_id = {int(track_id)}
      AND abs(t_start - {float(t_start)}) < 0.000001
      AND abs(t_end - {float(t_end)}) < 0.000001
      AND created_at = '{sql_escape(created_at)}'
    LIMIT 1 FORMAT JSONEachRow
    """
    response = ch_query(sql)
    if not response.ok:
        raise HTTPException(status_code=500, detail=f"ClickHouse error: {response.text}")
    if not response.text.strip():
        raise HTTPException(status_code=404, detail="Braking event no longer exists")
    snapshot = json.loads(response.text.splitlines()[0])["trajectory_snapshot"]
    return {"available": bool(snapshot), "trajectory": json.loads(snapshot) if snapshot else None}


@router.get("/events/export")
def export_braking_events(
    intersection_id: str = Query(...),
    approach_id: Optional[str] = Query(None),
    video: Optional[str] = Query(None),
):
    page = list_braking_events(
        intersection_id, approach_id, video, limit=50000, offset=0
    )
    events = page["events"]
    if page["has_more"]:
        raise HTTPException(status_code=413, detail="Too many braking events to export at once")
    if not events:
        raise HTTPException(status_code=404, detail="No braking events to export")
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Braking Events"
    headers = list(events[0].keys())
    sheet.append(headers)
    sheet.freeze_panes = "A2"
    for event in events:
        sheet.append([event.get(header) for header in headers])
    for column in sheet.columns:
        width = min(50, max(len(str(cell.value or "")) for cell in column) + 2)
        sheet.column_dimensions[column[0].column_letter].width = width
    output = io.BytesIO()
    workbook.save(output)
    output.seek(0)
    scope = Path(video).stem if video else (approach_id or "all")
    filename = f"braking_events_{intersection_id}_{scope}.xlsx"
    return StreamingResponse(output, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/video/{video_name}")
def get_processed_video(video_name: str, seekable: bool = False):
    safe_name = Path(video_name).name
    if safe_name != video_name:
        raise HTTPException(status_code=400, detail="Invalid video name")
    original_name = UPLOAD_KEY_PREFIX.sub("", safe_name)
    candidates = []
    from services.jobs_store import list_jobs
    for job in list_jobs():
        key = f"{job['content_sha256'][:16]}__{job['filename']}" if job.get("content_sha256") else job["filename"]
        if key != safe_name:
            continue
        stem = Path(job["filename"]).stem
        job_candidates = [VIDEO_OUTPUT_DIR / job["id"] / stem / f"{stem}_track_smooth.mp4"]
        if job.get("output_path"):
            job_candidates.insert(0, Path(job["output_path"]))
        for candidate in job_candidates:
            candidate = candidate.resolve()
            if VIDEO_OUTPUT_DIR.resolve() in candidate.parents:
                candidates.append(candidate)
    # A hash identifies the uploaded content; a bare legacy filename does not.
    names = (safe_name,) if UPLOAD_KEY_PREFIX.match(safe_name) else (original_name,)
    for name in names:
        stem = Path(name).stem
        candidate = (VIDEO_OUTPUT_DIR / stem / f"{stem}_track_smooth.mp4").resolve()
        if VIDEO_OUTPUT_DIR.resolve() in candidate.parents and candidate not in candidates:
            candidates.append(candidate)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise HTTPException(status_code=404, detail="Processed video is not available")
    if seekable:
        path = seekable_video(path)
    return FileResponse(path, media_type="video/mp4")


@router.get("/query")
def query_tracks(
    intersection_id: str = Query(...),
    approach_id: Optional[str] = Query(None),
    video: Optional[str] = Query(None),
    start_datetime: Optional[str] = Query(None),
    end_datetime: Optional[str] = Query(None),
    vehicle_class: Optional[str] = Query(None),
):
    start_datetime, end_datetime = normalize_time_window(
        start_datetime, end_datetime
    )
    conditions = [
        "(map_m_x != 0 OR map_m_y != 0)",
    ]
    camera_filter = video_approach_filter(intersection_id, approach_id)
    if camera_filter:
        conditions.append(camera_filter.removeprefix("AND "))

    if intersection_id:
        conditions.append(
            f"intersection_id = '{sql_escape(intersection_id)}'"
        )

    if video:
        conditions.append(
            f"video = '{sql_escape(video)}'"
        )

    if start_datetime:
        conditions.append(
            f"timestamp >= '{sql_escape(start_datetime)}'"
        )

    if end_datetime:
        conditions.append(f"timestamp < '{sql_escape(end_datetime)}'")

    if vehicle_class:
        conditions.append(
            f"class = '{sql_escape(vehicle_class)}'"
        )

    where = "WHERE " + " AND ".join(conditions)

    sql = f"""
    SELECT
        track_id,
        class,
        video,
        toUnixTimestamp64Milli(timestamp) AS t_ms,
        map_m_x,
        map_m_y,
        map_px_x,
        map_px_y,
        cam_x,
        cam_y
    FROM trajectories.raw
    {where}
    ORDER BY video, track_id, timestamp
    LIMIT {MAX_TRACK_ROWS + 1}
    SETTINGS max_execution_time = 30
    FORMAT JSONCompactEachRow
    """

    response = ch_query(sql)

    if not response.ok:
        raise HTTPException(
            status_code=500,
            detail=f"ClickHouse error: {response.text}",
        )

    lines = [line for line in response.text.splitlines() if line.strip()]
    if len(lines) > MAX_TRACK_ROWS:
        raise HTTPException(status_code=413, detail=f"Query exceeds {MAX_TRACK_ROWS:,} samples; use a shorter window or a video filter")

    tracks = {}
    t0_ms = None

    for line in lines:
        track_id, cls, video_name, timestamp, x, y, px_x, px_y, cam_x, cam_y = json.loads(line)
        t_ms = float(timestamp)

        if t0_ms is None or t_ms < t0_ms:
            t0_ms = t_ms

        key = f"{video_name}::{track_id}"

        if key not in tracks:
            tracks[key] = {
                "track_id": track_id,
                "class": cls,
                "video": video_name,
                "points": [],
            }

        tracks[key]["points"].append(
            {
                "t": t_ms,
                "x": x,
                "y": y,
                "px_x": px_x,
                "px_y": px_y,
                "cam_x": cam_x,
                "cam_y": cam_y,
            }
        )

    track_list = list(tracks.values())

    # These values are already JSON primitives; avoid FastAPI walking every
    # nested point again before the same JSONResponse serialization.
    return JSONResponse({
        "t0_ms": t0_ms,
        "track_count": len(track_list),
        "tracks": track_list,
    })


@router.get("/frame")
def query_frame(
    intersection_id: str = Query(...),
    t_ms: float = Query(...),
    video: Optional[str] = Query(None),
):
    conditions = [
        f"intersection_id = '{sql_escape(intersection_id)}'",
        "(raw.map_m_x != 0 OR raw.map_m_y != 0)",
    ]

    if video:
        conditions.append(
            f"video = '{sql_escape(video)}'"
        )

    where = "WHERE " + " AND ".join(conditions)

    sql = f"""
    SELECT
        track_id,
        video,
        argMax(class, timestamp) AS class,
        max(toUnixTimestamp64Milli(timestamp)) AS t_ms,
        argMax(map_m_x, timestamp) AS map_m_x,
        argMax(map_m_y, timestamp) AS map_m_y,
        argMax(map_px_x, timestamp) AS map_px_x,
        argMax(map_px_y, timestamp) AS map_px_y
    FROM trajectories.raw AS raw
    {where}
    AND toUnixTimestamp64Milli(timestamp) <= {int(t_ms)}
    GROUP BY video, track_id
    ORDER BY video, track_id
    FORMAT JSONEachRow
    """

    response = ch_query(sql)

    if not response.ok:
        raise HTTPException(
            status_code=500,
            detail=f"ClickHouse error: {response.text}",
        )

    latest = {}

    for line in response.text.splitlines():
        if not line.strip():
            continue

        row = json.loads(line)
        key = f'{row["video"]}::{row["track_id"]}'
        latest[key] = row

    return {
        "t_ms": t_ms,
        "vehicles": list(latest.values()),
    }


@router.get("/orthophoto/{intersection_id}")
def get_orthophoto_info(
    intersection_id: str,
    approach_id: str = Query(...),
):
    sql = f"""
    SELECT ortho_path
    FROM trajectories.intersections
    WHERE intersection_id = '{sql_escape(intersection_id)}'
      AND approach_id = '{sql_escape(approach_id)}'
    ORDER BY created_at DESC
    LIMIT 1
    FORMAT JSONEachRow
    """
    response = ch_query(sql)
    if not response.ok or not response.text.strip():
        raise HTTPException(status_code=404, detail=f"No registered orthophoto found for intersection {intersection_id}")
    path = Path(json.loads(response.text.splitlines()[0])["ortho_path"]).resolve()
    if ORTHO_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Registered orthophoto file is unavailable")
    relative = path.relative_to(ORTHO_DIR).as_posix()
    stat = path.stat()
    revision = f"{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}-{stat.st_ctime_ns}"

    return {
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "filename": path.name,
        "revision": revision,
        "path": str(path),
        "preview_url": f"/api/intersections/{quote(intersection_id, safe='')}/preview?approach_id={quote(approach_id, safe='')}",
        "metadata_url": f"/api/geotiff/metadata/{relative}",
    }


@router.get("/export")
def export_tracks(
    intersection_id: Optional[str] = Query(None),
    video: Optional[str] = Query(None),
    start_datetime: Optional[str] = Query(None),
    end_datetime: Optional[str] = Query(None),
    vehicle_class: Optional[str] = Query(None),
    track_id: Optional[int] = Query(None),
    full_video: bool = False,
):
    if full_video:
        if not intersection_id or not video:
            raise HTTPException(status_code=422, detail="Select an intersection and video for full-video export")
        start_datetime = end_datetime = None
        vehicle_class = track_id = None
    elif track_id is None or start_datetime or end_datetime:
        start_datetime, end_datetime = normalize_time_window(
            start_datetime, end_datetime
        )
    conditions = [
        "(map_m_x != 0 OR map_m_y != 0)",
    ]

    if intersection_id:
        conditions.append(
            f"intersection_id = '{sql_escape(intersection_id)}'"
        )

    if video:
        conditions.append(
            f"video = '{sql_escape(video)}'"
        )

    if start_datetime:
        conditions.append(
            f"timestamp >= '{sql_escape(start_datetime)}'"
        )

    if end_datetime:
        conditions.append(f"timestamp < '{sql_escape(end_datetime)}'")

    if vehicle_class:
        conditions.append(
            f"class = '{sql_escape(vehicle_class)}'"
        )
    if track_id is not None:
        conditions.append(f"track_id = {int(track_id)}")

    where = "WHERE " + " AND ".join(conditions)

    sql = f"""
    SELECT *
    FROM trajectories.raw
    {where}
    ORDER BY video, track_id, timestamp
    SETTINGS max_execution_time = 30, max_result_rows = {MAX_EXPORT_ROWS}, result_overflow_mode = 'throw'
    FORMAT CSVWithNames
    """

    response = ch_query(sql)

    if not response.ok:
        raise HTTPException(
            status_code=500,
            detail=f"ClickHouse error: {response.text}",
        )

    filename = (
        f"tracks_{intersection_id or 'all'}"
        f"_{video or 'all'}.csv"
    )

    # The query response is already buffered. Avoid one ASGI chunk per CSV row.
    return Response(
        content=response.content,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{filename}"'
            )
        },
    )
