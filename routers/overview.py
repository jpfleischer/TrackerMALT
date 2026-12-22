import re

from fastapi import APIRouter, HTTPException

from services.clickhouse import CH_DB, clickhouse_query, sql_escape


router = APIRouter(prefix="/api/overview", tags=["overview"])

_UPLOAD_KEY_PREFIX = re.compile(r"^[0-9a-fA-F]{16}__")


def display_video_name(video: object) -> str:
    """Return the original upload name while keeping storage keys internal."""
    return _UPLOAD_KEY_PREFIX.sub("", str(video))


def query_rows(sql: str) -> list[dict]:
    response = clickhouse_query(sql, timeout=30)
    if not response.ok:
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
    return response.json().get("data", [])


@router.get("/intersections")
def list_overview_intersections():
    sources = (
        "intersections",
        "intersection_images",
        "homography_metadata",
        "geometry_metadata",
        "raw",
    )
    intersection_ids: set[str] = set()
    for table in sources:
        rows = query_rows(
            f"SELECT DISTINCT intersection_id FROM {CH_DB}.{table} FORMAT JSON"
        )
        intersection_ids.update(str(row["intersection_id"]) for row in rows)
    names = {
        str(row["intersection_id"]): str(row["name"])
        for row in query_rows(f"""
            SELECT intersection_id, argMax(name, created_at) AS name
            FROM {CH_DB}.intersections
            GROUP BY intersection_id
            FORMAT JSON
        """)
    }
    return [
        {"intersection_id": value, "name": names.get(value, "")}
        for value in sorted(intersection_ids)
    ]


@router.get("/intersections/{intersection_id}")
def get_intersection_overview(intersection_id: str):
    escaped = sql_escape(intersection_id.strip())
    if not escaped:
        raise HTTPException(status_code=400, detail="Intersection ID is required")

    orthos = query_rows(f"""
        SELECT intersection_id, approach_id, name, ortho_filename,
               ortho_width, ortho_height, ortho_crs, created_at
        FROM {CH_DB}.intersections
        WHERE intersection_id = '{escaped}'
        ORDER BY approach_id, created_at DESC
        LIMIT 1 BY intersection_id, approach_id
        FORMAT JSON
    """)
    calibrations = query_rows(f"""
        SELECT approach_id, count() AS record_count, max(created_at) AS latest_at
        FROM {CH_DB}.homography_metadata
        WHERE intersection_id = '{escaped}'
        GROUP BY approach_id
        FORMAT JSON
    """)
    camera_images = query_rows(f"""
        SELECT intersection_id, approach_id, image_filename,
               image_width, image_height, created_at
        FROM {CH_DB}.intersection_images
        WHERE intersection_id = '{escaped}'
        ORDER BY approach_id, created_at DESC
        LIMIT 1 BY intersection_id, approach_id
        FORMAT JSON
    """)
    geometry = query_rows(f"""
        SELECT approach_id, count() AS record_count, max(created_at) AS latest_at
        FROM {CH_DB}.geometry_metadata
        WHERE intersection_id = '{escaped}'
        GROUP BY approach_id
        FORMAT JSON
    """)
    video_rows = query_rows(f"""
        SELECT groupUniqArray(video) AS videos
        FROM {CH_DB}.raw
        WHERE intersection_id = '{escaped}'
        FORMAT JSON
    """)
    raw_videos = [
        str(video) for video in (video_rows[0].get("videos", []) if video_rows else [])
    ]
    video_assignments = query_rows(f"""
        SELECT video, argMax(approach_id, assigned_at) AS approach_id
        FROM {CH_DB}.video_approaches
        WHERE intersection_id = '{escaped}'
        GROUP BY video
        ORDER BY video
        FORMAT JSON
    """)
    assigned_videos = {str(record["video"]): str(record["approach_id"])
                       for record in video_assignments}
    all_videos = sorted({
        display_video_name(video)
        for video in set(raw_videos) | set(assigned_videos)
    })

    by_approach: dict[str, dict] = {}

    def approach(value: object) -> dict:
        key = str(value or "Unassigned")
        return by_approach.setdefault(key, {
            "approach_id": key,
            "orthophoto": None,
            "camera_image": None,
            "calibration": {"exists": False, "record_count": 0, "latest_at": None},
            "geometry": {"exists": False, "record_count": 0, "latest_at": None},
            "videos": [],
        })

    for record in orthos:
        item = approach(record["approach_id"])
        item["orthophoto"] = {
            **record,
            "preview_url": (
                f"/api/intersections/{intersection_id}/preview"
                f"?approach_id={record['approach_id']}"
            ),
            "download_url": (
                f"/api/intersections/{intersection_id}/ortho"
                f"?approach_id={record['approach_id']}"
            ),
        }
    for record in camera_images:
        item = approach(record["approach_id"])
        item["camera_image"] = {
            **record,
            "image_url": (
                f"/api/intersections/{intersection_id}/camera"
                f"?approach_id={record['approach_id']}"
            ),
            "download_url": (
                f"/api/intersections/{intersection_id}/camera"
                f"?approach_id={record['approach_id']}&download=true"
            ),
        }
    for record in calibrations:
        item = approach(record["approach_id"])
        item["calibration"] = {
            "exists": True,
            "record_count": int(record["record_count"]),
            "latest_at": record["latest_at"],
        }
    for record in geometry:
        item = approach(record["approach_id"])
        item["geometry"] = {
            "exists": True,
            "record_count": int(record["record_count"]),
            "latest_at": record["latest_at"],
        }
    for video, approach_id in assigned_videos.items():
        videos = approach(approach_id)["videos"]
        display_name = display_video_name(video)
        if display_name not in videos:
            videos.append(display_name)
    for video in raw_videos:
        if video not in assigned_videos:
            display_name = display_video_name(video)
            already_listed = any(
                display_name in item["videos"] for item in by_approach.values()
            )
            if not already_listed:
                approach("Unassigned")["videos"].append(display_name)
    for item in by_approach.values():
        item["videos"].sort()
    from services.video_catalog import video_catalog
    catalog = video_catalog(intersection_id)
    for item in by_approach.values():
        item["videos"] = []
        item["video_details"] = []
    for record in catalog:
        item = approach(record.get("approach_id"))
        item.setdefault("video_details", []).append(record)
        item["videos"].append(display_video_name(record["video"]))
    all_videos = [display_video_name(record["video"]) for record in catalog]
    approaches = sorted(by_approach.values(), key=lambda item: item["approach_id"])
    if not approaches and not all_videos:
        raise HTTPException(status_code=404, detail="Intersection was not found")
    return {
        "intersection_id": intersection_id,
        "name": next((record["name"] for record in orthos if record.get("name")), ""),
        "approaches": approaches,
        "videos": all_videos,
        "approach_count": len(approaches),
        "video_count": len(all_videos),
    }
