import io
import json
import os
import re
import uuid
from pathlib import Path

import aiofiles
import cv2
import numpy as np
import rasterio
import requests
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from services.clickhouse import (
    CH_DB,
    CH_HOST,
    CH_PASSWORD,
    CH_PORT,
    CH_USER,
)

router = APIRouter(
    prefix="/api/geometry",
    tags=["geometry"],
)

GEOMETRY_DIR = Path(
    os.getenv("GEOMETRY_DIR", "/mnt/calibration")
)

GEOMETRY_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

US_SURVEY_FOOT_TO_METER = 0.3048006096012192


class GeometrySaveRequest(BaseModel):
    source_id: str
    intersection_id: str
    approach_id: str
    stopbar_points_px: list[list[float]]
    divider_points_px: list[list[float]]
    note: str = ""


def validate_identifier(
    value: str,
    field_name: str,
) -> str:
    value = value.strip()

    if not value:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} is required",
        )

    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+",
        value,
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}",
        )

    return value


def validate_two_points(
    points: list[list[float]],
    field_name: str,
) -> list[list[float]]:
    if len(points) != 2:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must contain exactly two points",
        )

    validated = []

    for point in points:
        if len(point) != 2:
            raise HTTPException(
                status_code=400,
                detail=f"{field_name} points must be [x, y]",
            )

        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail=f"{field_name} contains invalid coordinates",
            )

        if not np.isfinite(x) or not np.isfinite(y):
            raise HTTPException(
                status_code=400,
                detail=f"{field_name} contains non-finite coordinates",
            )

        validated.append([x, y])

    return validated


def validate_source_id(source_id: str) -> str:
    source_id = source_id.strip()

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        source_id,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid source ID",
        )

    return source_id


def get_source_path(source_id: str) -> Path:
    source_id = validate_source_id(source_id)

    matches = list(
        GEOMETRY_DIR.glob(f"{source_id}.tif")
    ) + list(
        GEOMETRY_DIR.glob(f"{source_id}.tiff")
    )

    if not matches:
        raise HTTPException(
            status_code=404,
            detail="Geometry source GeoTIFF was not found",
        )

    return matches[0]


async def save_uploaded_file(
    upload: UploadFile,
    path: Path,
) -> None:
    async with aiofiles.open(path, "wb") as output:
        while True:
            chunk = await upload.read(1024 * 1024)

            if not chunk:
                break

            await output.write(chunk)


def pixel_to_map_coordinates(
    dataset,
    points_px: list[list[float]],
) -> list[list[float]]:
    points_map = []

    for x, y in points_px:
        map_x, map_y = rasterio.transform.xy(
            dataset.transform,
            y,
            x,
            offset="center",
        )

        map_x = float(map_x)
        map_y = float(map_y)

        linear_units = ""

        try:
            linear_units = (
                dataset.crs.linear_units
                if dataset.crs
                else ""
            )
        except Exception:
            linear_units = ""

        if linear_units:
            units_lower = linear_units.lower()

            if (
                "foot" in units_lower
                or "feet" in units_lower
                or "ft" == units_lower
            ):
                map_x *= US_SURVEY_FOOT_TO_METER
                map_y *= US_SURVEY_FOOT_TO_METER

        points_map.append([map_x, map_y])

    return points_map


def insert_geometry(record: dict) -> requests.Response:
    sql = """
    INSERT INTO trajectories.geometry_metadata
    FORMAT JSONEachRow
    """

    return requests.post(
        f"http://{CH_HOST}:{CH_PORT}/",
        params={"database": CH_DB},
        data=(
            sql
            + json.dumps(record)
        ).encode("utf-8"),
        auth=(CH_USER, CH_PASSWORD),
        timeout=60,
    )


def ensure_geometry_schema() -> None:
    sql = """
    CREATE TABLE IF NOT EXISTS trajectories.geometry_metadata
    (
        intersection_id String,
        approach_id String,
        stopbar_points_px Array(Float64),
        divider_points_px Array(Float64),
        stopbar_points_m Array(Float64),
        divider_points_m Array(Float64),
        crs String,
        note String,
        created_at DateTime DEFAULT now()
    )
    ENGINE = MergeTree
    ORDER BY (
        intersection_id,
        approach_id,
        created_at
    )
    """

    response = requests.post(
        f"http://{CH_HOST}:{CH_PORT}/",
        params={"database": CH_DB},
        data=sql.encode("utf-8"),
        auth=(CH_USER, CH_PASSWORD),
        timeout=60,
    )

    response.raise_for_status()


@router.on_event("startup")
async def geometry_startup():
    try:
        ensure_geometry_schema()
    except Exception:
        pass


@router.post("/preview")
async def preview_geometry_orthophoto(
    source_file: UploadFile = File(...),
):
    if not source_file.filename:
        raise HTTPException(
            status_code=400,
            detail="An orthophoto is required",
        )

    extension = Path(
        source_file.filename
    ).suffix.lower()

    if extension not in {".tif", ".tiff"}:
        raise HTTPException(
            status_code=400,
            detail="The geometry image must be a GeoTIFF",
        )

    source_id = uuid.uuid4().hex
    source_path = GEOMETRY_DIR / (
        f"{source_id}{extension}"
    )

    try:
        await save_uploaded_file(
            source_file,
            source_path,
        )

        with rasterio.open(source_path) as dataset:
            full_width = int(dataset.width)
            full_height = int(dataset.height)
            crs = str(dataset.crs or "")

            max_width = 1400
            max_height = 800

            scale = min(
                1.0,
                max_width / full_width,
                max_height / full_height,
            )

            display_width = max(
                1,
                int(full_width * scale),
            )

            display_height = max(
                1,
                int(full_height * scale),
            )

            if dataset.count >= 3:
                bands = dataset.read(
                    [1, 2, 3],
                    out_shape=(
                        3,
                        display_height,
                        display_width,
                    ),
                    resampling=(
                        rasterio.enums.Resampling.average
                    ),
                )

                rgb = np.moveaxis(
                    bands,
                    0,
                    2,
                )

            else:
                band = dataset.read(
                    1,
                    out_shape=(
                        display_height,
                        display_width,
                    ),
                    resampling=(
                        rasterio.enums.Resampling.average
                    ),
                )

                rgb = np.stack(
                    [band, band, band],
                    axis=2,
                )

            rgb = np.nan_to_num(
                rgb.astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            preview = np.zeros(
                rgb.shape,
                dtype=np.uint8,
            )

            for channel in range(3):
                values = rgb[:, :, channel]
                low, high = np.percentile(
                    values,
                    [1, 99],
                )

                if high <= low:
                    high = low + 1.0

                normalized = (
                    (values - low)
                    / (high - low)
                    * 255.0
                )

                preview[:, :, channel] = np.clip(
                    normalized,
                    0,
                    255,
                ).astype(np.uint8)

            success, encoded = cv2.imencode(
                ".png",
                cv2.cvtColor(
                    preview,
                    cv2.COLOR_RGB2BGR,
                ),
                [
                    cv2.IMWRITE_PNG_COMPRESSION,
                    3,
                ],
            )

            if not success:
                raise RuntimeError(
                    "Could not encode orthophoto preview"
                )

        return StreamingResponse(
            io.BytesIO(encoded.tobytes()),
            media_type="image/png",
            headers={
                "X-Source-ID": source_id,
                "X-Full-Width": str(full_width),
                "X-Full-Height": str(full_height),
                "X-Display-Width": str(display_width),
                "X-Display-Height": str(display_height),
                "X-Scale-X": str(
                    display_width / full_width
                ),
                "X-Scale-Y": str(
                    display_height / full_height
                ),
                "X-CRS": crs,
                "Cache-Control": "no-store",
                "Access-Control-Expose-Headers": (
                    "X-Source-ID,"
                    "X-Full-Width,"
                    "X-Full-Height,"
                    "X-Display-Width,"
                    "X-Display-Height,"
                    "X-Scale-X,"
                    "X-Scale-Y,"
                    "X-CRS"
                ),
            },
        )

    except Exception as exc:
        try:
            source_path.unlink()
        except OSError:
            pass

        raise HTTPException(
            status_code=400,
            detail=f"Could not load orthophoto: {exc}",
        )


@router.post("")
async def save_geometry(
    request: GeometrySaveRequest,
):
    intersection_id = validate_identifier(
        request.intersection_id,
        "intersection ID",
    )

    approach_id = validate_identifier(
        request.approach_id,
        "approach ID",
    )

    source_path = get_source_path(
        request.source_id
    )

    stopbar_points_px = validate_two_points(
        request.stopbar_points_px,
        "stopbar_points_px",
    )

    divider_points_px = validate_two_points(
        request.divider_points_px,
        "divider_points_px",
    )

    try:
        with rasterio.open(source_path) as dataset:
            for point in (
                stopbar_points_px
                + divider_points_px
            ):
                x, y = point

                if (
                    x < 0
                    or y < 0
                    or x >= dataset.width
                    or y >= dataset.height
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Geometry point is outside the "
                            "orthophoto dimensions"
                        ),
                    )

            stopbar_points_m = pixel_to_map_coordinates(
                dataset,
                stopbar_points_px,
            )

            divider_points_m = pixel_to_map_coordinates(
                dataset,
                divider_points_px,
            )

            crs = str(dataset.crs or "")

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not transform geometry: {exc}",
        )

    record = {
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "stopbar_points_px": [
            value
            for point in stopbar_points_px
            for value in point
        ],
        "divider_points_px": [
            value
            for point in divider_points_px
            for value in point
        ],
        "stopbar_points_m": [
            value
            for point in stopbar_points_m
            for value in point
        ],
        "divider_points_m": [
            value
            for point in divider_points_m
            for value in point
        ],
        "crs": crs,
        "note": request.note,
    }

    try:
        response = insert_geometry(record)
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"ClickHouse request failed: {exc}",
        )

    if not response.ok:
        raise HTTPException(
            status_code=500,
            detail=f"ClickHouse error: {response.text}",
        )

    return {
        "status": "success",
        "message": "Intersection geometry saved to ClickHouse",
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "crs": crs,
        "stopbar_points_px": stopbar_points_px,
        "divider_points_px": divider_points_px,
        "stopbar_points_m": stopbar_points_m,
        "divider_points_m": divider_points_m,
    }


@router.get("/{intersection_id}/{approach_id}")
async def load_geometry(
    intersection_id: str,
    approach_id: str,
):
    intersection_id = validate_identifier(
        intersection_id,
        "intersection ID",
    )

    approach_id = validate_identifier(
        approach_id,
        "approach ID",
    )

    intersection_sql = intersection_id.replace(
        "'",
        "\\'",
    )

    approach_sql = approach_id.replace(
        "'",
        "\\'",
    )

    sql = f"""
    SELECT
        intersection_id,
        approach_id,
        stopbar_points_px,
        divider_points_px,
        stopbar_points_m,
        divider_points_m,
        crs,
        note,
        created_at
    FROM trajectories.geometry_metadata
    WHERE intersection_id = '{intersection_sql}'
      AND approach_id = '{approach_sql}'
    ORDER BY created_at DESC
    LIMIT 1
    FORMAT JSONEachRow
    """

    try:
        response = requests.post(
            f"http://{CH_HOST}:{CH_PORT}/",
            params={"database": CH_DB},
            data=sql.encode("utf-8"),
            auth=(CH_USER, CH_PASSWORD),
            timeout=60,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"ClickHouse request failed: {exc}",
        )

    if not response.ok:
        raise HTTPException(
            status_code=500,
            detail=f"ClickHouse error: {response.text}",
        )

    if not response.text.strip():
        raise HTTPException(
            status_code=404,
            detail="Geometry not found",
        )

    row = json.loads(
        response.text.splitlines()[0]
    )

    def pair_points(values):
        return [
            values[index:index + 2]
            for index in range(0, len(values), 2)
        ]

    row["stopbar_points_px"] = pair_points(
        row["stopbar_points_px"]
    )

    row["divider_points_px"] = pair_points(
        row["divider_points_px"]
    )

    row["stopbar_points_m"] = pair_points(
        row["stopbar_points_m"]
    )

    row["divider_points_m"] = pair_points(
        row["divider_points_m"]
    )

    return row