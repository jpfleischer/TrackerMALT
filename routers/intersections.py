import json
import mimetypes
import re
import uuid
from pathlib import Path

import aiofiles
import cv2
import numpy as np
import rasterio
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool

from services.clickhouse import CH_DB, clickhouse_query, sql_escape

router = APIRouter(prefix="/api/intersections", tags=["intersections"])

ORTHO_DIR = Path("/mnt/orthos")
CAMERA_DIR = Path("/mnt/calibration/intersection_images")
ORTHO_DIR.mkdir(parents=True, exist_ok=True)
CAMERA_DIR.mkdir(parents=True, exist_ok=True)


def validate_identifier(value: str, label: str) -> str:
    value = value.strip()
    if not value or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return value


def query_json(sql: str) -> list[dict]:
    response = clickhouse_query(sql, timeout=15)
    if not response.ok:
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
    return response.json().get("data", [])


@router.on_event("startup")
async def ensure_intersection_image_schema():
    response = clickhouse_query(f"""
        CREATE TABLE IF NOT EXISTS {CH_DB}.intersection_images
        (
            intersection_id String,
            approach_id String,
            image_filename String,
            image_path String,
            image_width UInt32,
            image_height UInt32,
            created_at DateTime DEFAULT now()
        )
        ENGINE = MergeTree
        ORDER BY (intersection_id, approach_id, created_at)
    """)
    if not response.ok:
        raise RuntimeError(f"Could not create intersection image table: {response.text}")


def get_camera_record(intersection_id: str, approach_id: str) -> dict:
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    approach_id = validate_identifier(approach_id, "approach ID")
    rows = query_json(f"""
        SELECT intersection_id, approach_id, image_filename, image_path,
               image_width, image_height, created_at
        FROM {CH_DB}.intersection_images
        WHERE intersection_id = '{sql_escape(intersection_id)}'
          AND approach_id = '{sql_escape(approach_id)}'
        ORDER BY created_at DESC
        LIMIT 1
        FORMAT JSON
    """)
    if not rows:
        raise HTTPException(status_code=404, detail="No camera image is registered for this intersection and approach")
    return rows[0]


@router.get("")
def list_intersections():
    return query_json(
        f"""
        SELECT intersection_id, name, approach_id, ortho_filename,
               ortho_path, ortho_width, ortho_height, ortho_crs, created_at
        FROM {CH_DB}.intersections
        ORDER BY intersection_id, approach_id, created_at DESC
        LIMIT 1 BY intersection_id, approach_id
        FORMAT JSON
        """
    )


@router.get("/options")
def list_intersection_options():
    """Return every known intersection/approach pair, with or without saved assets."""
    return query_json(
        f"""
        SELECT intersection_id, approach_id
        FROM
        (
            SELECT intersection_id, approach_id FROM {CH_DB}.intersections
            UNION ALL
            SELECT intersection_id, approach_id FROM {CH_DB}.intersection_images
            UNION ALL
            SELECT intersection_id, approach_id FROM {CH_DB}.homography_metadata
            UNION ALL
            SELECT intersection_id, approach_id FROM {CH_DB}.geometry_metadata
            UNION ALL
            SELECT intersection_id, approach_id FROM {CH_DB}.video_approaches
            UNION ALL
            SELECT intersection_id, approach_id FROM {CH_DB}.braking_events
        )
        WHERE intersection_id != '' AND approach_id != ''
        GROUP BY intersection_id, approach_id
        ORDER BY intersection_id, approach_id
        FORMAT JSON
        """
    )


@router.get("/{intersection_id}")
async def get_intersection(
    intersection_id: str,
    approach_id: str | None = Query(None),
):
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    approach_filter = ""
    if approach_id is not None:
        approach_id = validate_identifier(approach_id, "approach ID")
        approach_filter = (
            f" AND approach_id = '{sql_escape(approach_id)}'"
        )
    rows = await run_in_threadpool(query_json,
        f"""
        SELECT intersection_id, name, approach_id, ortho_filename,
               ortho_path, ortho_width, ortho_height, ortho_crs, created_at
        FROM {CH_DB}.intersections
        WHERE intersection_id = '{sql_escape(intersection_id)}'
        {approach_filter}
        ORDER BY created_at DESC LIMIT 1
        FORMAT JSON
        """
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Intersection not found")
    return rows[0]


@router.post("")
async def create_intersection(
    intersection_id: str = Form(...),
    name: str = Form(...),
    approach_id: str = Form("toward_cam_main"),
    ortho_file: UploadFile = File(...),
):
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    approach_id = validate_identifier(approach_id, "approach ID")
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    filename = Path(ortho_file.filename or "").name
    if Path(filename).suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="Orthophoto must be TIFF")

    directory = (
        ORTHO_DIR / f"intersection_{intersection_id}" / f"approach_{approach_id}" / uuid.uuid4().hex
    )
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename
    try:
        async with aiofiles.open(destination, "wb") as output:
            while chunk := await ortho_file.read(1024 * 1024):
                await output.write(chunk)
        with rasterio.open(destination) as source:
            width = int(source.width)
            height = int(source.height)
            crs = str(source.crs or "")
    except Exception as exc:
        destination.unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
        raise HTTPException(status_code=400, detail=f"Invalid orthophoto: {exc}")

    record = {
        "intersection_id": intersection_id,
        "name": name,
        "approach_id": approach_id,
        "ortho_filename": filename,
        "ortho_path": str(destination),
        "ortho_width": width,
        "ortho_height": height,
        "ortho_crs": crs,
    }
    response = await run_in_threadpool(clickhouse_query,
        f"INSERT INTO {CH_DB}.intersections FORMAT JSONEachRow\n{json.dumps(record)}",
        timeout=30,
    )
    if not response.ok:
        # A database error is not proof the insert had no effect. Keep this
        # validated version so a committed record cannot point at a missing file.
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
    return record


@router.put("/{intersection_id}/name")
def rename_intersection(intersection_id: str, name: str = Form(...)):
    """Rename every registered approach belonging to an intersection."""
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    existing = query_json(f"""
        SELECT count() AS count
        FROM {CH_DB}.intersections
        WHERE intersection_id = '{sql_escape(intersection_id)}'
        FORMAT JSON
    """)
    if not existing or int(existing[0]["count"]) == 0:
        raise HTTPException(status_code=404, detail="Intersection not found")
    response = clickhouse_query(f"""
        ALTER TABLE {CH_DB}.intersections
        UPDATE name = '{sql_escape(name)}'
        WHERE intersection_id = '{sql_escape(intersection_id)}'
        SETTINGS mutations_sync = 1
    """, timeout=60)
    if not response.ok:
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
    return {"intersection_id": intersection_id, "name": name}


@router.post("/{intersection_id}/camera")
async def register_camera_image(
    intersection_id: str,
    approach_id: str = Form(...),
    camera_file: UploadFile = File(...),
):
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    approach_id = validate_identifier(approach_id, "approach ID")
    filename = Path(camera_file.filename or "").name
    if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
        raise HTTPException(status_code=400, detail="Camera image must be JPG, PNG, or BMP")

    directory = CAMERA_DIR / f"intersection_{intersection_id}" / f"approach_{approach_id}" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename
    try:
        async with aiofiles.open(destination, "wb") as output:
            while chunk := await camera_file.read(1024 * 1024):
                await output.write(chunk)
        image = cv2.imdecode(np.fromfile(str(destination), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Image could not be decoded")
        height, width = image.shape[:2]
    except Exception as exc:
        destination.unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
        raise HTTPException(status_code=400, detail=f"Invalid camera image: {exc}")

    record = {
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "image_filename": filename,
        "image_path": str(destination),
        "image_width": int(width),
        "image_height": int(height),
    }
    response = await run_in_threadpool(clickhouse_query,
        f"INSERT INTO {CH_DB}.intersection_images FORMAT JSONEachRow\n{json.dumps(record)}",
        timeout=30,
    )
    if not response.ok:
        # A database error is not proof the insert had no effect. Keep this
        # validated version so a committed record cannot point at a missing file.
        raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
    return record


@router.get("/{intersection_id}/camera-info")
def camera_image_info(
    intersection_id: str,
    approach_id: str = Query(...),
):
    record = get_camera_record(intersection_id, approach_id)
    return {key: value for key, value in record.items() if key != "image_path"}


@router.get("/{intersection_id}/camera")
def camera_image(
    intersection_id: str,
    approach_id: str = Query(...),
    download: bool = Query(False),
):
    record = get_camera_record(intersection_id, approach_id)
    path = Path(record["image_path"]).resolve()
    root = CAMERA_DIR.resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Registered camera image file was not found")
    return FileResponse(
        path,
        filename=record["image_filename"] if download else None,
        media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/{intersection_id}/ortho")
async def download_intersection_ortho(
    intersection_id: str,
    approach_id: str | None = Query(None),
):
    record = await get_intersection(intersection_id, approach_id)
    path = Path(record["ortho_path"]).resolve()
    root = ORTHO_DIR.resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Orthophoto file not found")
    return FileResponse(
        path,
        filename=record["ortho_filename"],
        headers={"Cache-Control": "no-store"},
    )


@router.get("/{intersection_id}/preview")
async def preview_intersection_ortho(
    intersection_id: str,
    approach_id: str = Query(...),
):
    record = await get_intersection(intersection_id, approach_id)
    path = Path(record["ortho_path"]).resolve()
    root = ORTHO_DIR.resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Orthophoto file not found")
    from routers.geotiff import preview_response_for_path
    return await run_in_threadpool(preview_response_for_path, path, f"{intersection_id}-{approach_id}")
