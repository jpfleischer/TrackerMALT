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
import urllib3
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from services.clickhouse import (
    CH_DB,
    CH_HOST,
    CH_PASSWORD,
    CH_PORT,
    CH_USER,
)

urllib3.disable_warnings(
    urllib3.exceptions.InsecureRequestWarning
)

router = APIRouter(
    prefix="/api/calibration",
    tags=["calibration"],
)

CALIBRATION_DIR = Path(
    os.getenv("CALIBRATION_DIR", "/mnt/calibration")
)

CALIBRATION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PAIR_WIDTH = 1280
PAIR_HEIGHT = 720
MIN_POINT_PAIRS = 4


class HomographyRequest(BaseModel):
    camera_points: list[list[float]] = Field(..., min_length=4)
    ortho_points: list[list[float]] = Field(..., min_length=4)


class SaveHomographyRequest(BaseModel):
    intersection_id: str
    approach_id: str
    tag: str = "cam_to_map"
    note: str = ""
    h_values: list[float] = Field(..., min_length=9, max_length=9)
    camera_points: list[list[float]] = Field(default_factory=list)
    ortho_points: list[list[float]] = Field(default_factory=list)


def validate_identifier(value: str, field_name: str) -> str:
    value = value.strip()

    if not value:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} is required",
        )

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}",
        )

    return value


def validate_image_filename(filename: str) -> str:
    filename = Path(filename).name

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required",
        )

    extension = Path(filename).suffix.lower()

    allowed = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
    }

    if extension not in allowed:
        raise HTTPException(
            status_code=400,
            detail=(
                "Supported files are JPG, JPEG, PNG, BMP, TIF, and TIFF"
            ),
        )

    return filename


def source_path(source_id: str) -> Path:
    validate_identifier(source_id, "source ID")

    matches = list(
        CALIBRATION_DIR.glob(f"{source_id}.*")
    )

    if not matches:
        raise HTTPException(
            status_code=404,
            detail="Calibration source file was not found",
        )

    return matches[0]


async def save_upload(
    upload: UploadFile,
    destination: Path,
) -> None:
    async with aiofiles.open(destination, "wb") as output:
        while True:
            chunk = await upload.read(1024 * 1024)

            if not chunk:
                break

            await output.write(chunk)


def normalize_to_8bit_rgb(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.stack(
            [array, array, array],
            axis=2,
        )

    if array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)

    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(
            "Image must contain one or at least three channels"
        )

    array = array[:, :, :3]

    if array.dtype == np.uint8:
        return array

    values = array.astype(np.float32, copy=False)
    output = np.zeros(values.shape, dtype=np.uint8)

    for channel in range(3):
        band = np.nan_to_num(
            values[:, :, channel],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        low, high = np.percentile(
            band,
            [1, 99],
        )

        if high <= low:
            high = low + 1.0

        normalized = (
            (band - low)
            / (high - low)
            * 255.0
        )

        output[:, :, channel] = np.clip(
            normalized,
            0,
            255,
        ).astype(np.uint8)

    return output


def encode_preview(
    rgb: np.ndarray,
    max_width: int,
    max_height: int,
) -> tuple[bytes, int, int, float, float]:
    height, width = rgb.shape[:2]

    scale = min(
        1.0,
        max_width / width,
        max_height / height,
    )

    display_width = max(
        1,
        int(round(width * scale)),
    )

    display_height = max(
        1,
        int(round(height * scale)),
    )

    if (
        display_width != width
        or display_height != height
    ):
        rgb = cv2.resize(
            rgb,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA,
        )

    success, encoded = cv2.imencode(
        ".png",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [
            cv2.IMWRITE_PNG_COMPRESSION,
            3,
        ],
    )

    if not success:
        raise ValueError("Could not encode image preview")

    scale_x = display_width / width
    scale_y = display_height / height

    return (
        encoded.tobytes(),
        display_width,
        display_height,
        scale_x,
        scale_y,
    )


def preview_headers(
    source_id: str,
    full_width: int,
    full_height: int,
    display_width: int,
    display_height: int,
    scale_x: float,
    scale_y: float,
    crs: str = "",
) -> dict:
    return {
        "X-Source-ID": source_id,
        "X-Full-Width": str(full_width),
        "X-Full-Height": str(full_height),
        "X-Display-Width": str(display_width),
        "X-Display-Height": str(display_height),
        "X-Scale-X": str(scale_x),
        "X-Scale-Y": str(scale_y),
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
    }


@router.post("/preview/camera")
async def preview_camera_image(
    source_file: UploadFile = File(...),
):
    if not source_file.filename:
        raise HTTPException(
            status_code=400,
            detail="Camera image is required",
        )

    filename = validate_image_filename(
        source_file.filename
    )

    if Path(filename).suffix.lower() in {
        ".tif",
        ".tiff",
    }:
        raise HTTPException(
            status_code=400,
            detail="Camera preview requires a JPG, PNG, or BMP image",
        )

    source_id = uuid.uuid4().hex
    extension = Path(filename).suffix.lower()
    destination = CALIBRATION_DIR / f"{source_id}{extension}"

    try:
        await save_upload(
            source_file,
            destination,
        )

        raw = np.fromfile(
            str(destination),
            dtype=np.uint8,
        )

        image_bgr = cv2.imdecode(
            raw,
            cv2.IMREAD_COLOR,
        )

        if image_bgr is None:
            raise ValueError(
                "OpenCV could not read the camera image"
            )

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB,
        )

        full_height, full_width = image_rgb.shape[:2]

        (
            encoded,
            display_width,
            display_height,
            scale_x,
            scale_y,
        ) = encode_preview(
            image_rgb,
            PAIR_WIDTH,
            PAIR_HEIGHT,
        )

        return StreamingResponse(
            io.BytesIO(encoded),
            media_type="image/png",
            headers=preview_headers(
                source_id=source_id,
                full_width=full_width,
                full_height=full_height,
                display_width=display_width,
                display_height=display_height,
                scale_x=scale_x,
                scale_y=scale_y,
            ),
        )

    except HTTPException:
        raise

    except Exception as exc:
        try:
            destination.unlink()
        except OSError:
            pass

        raise HTTPException(
            status_code=400,
            detail=f"Could not load camera image: {exc}",
        )


@router.post("/preview/ortho")
async def preview_orthophoto(
    source_file: UploadFile = File(...),
):
    if not source_file.filename:
        raise HTTPException(
            status_code=400,
            detail="Orthophoto is required",
        )

    filename = validate_image_filename(
        source_file.filename
    )

    if Path(filename).suffix.lower() not in {
        ".tif",
        ".tiff",
    }:
        raise HTTPException(
            status_code=400,
            detail="Orthophoto must be a .tif or .tiff file",
        )

    source_id = uuid.uuid4().hex
    extension = Path(filename).suffix.lower()
    destination = CALIBRATION_DIR / f"{source_id}{extension}"

    try:
        await save_upload(
            source_file,
            destination,
        )

        with rasterio.open(destination) as source:
            full_width = int(source.width)
            full_height = int(source.height)
            crs = str(source.crs or "")

            scale = min(
                1.0,
                PAIR_WIDTH / full_width,
                PAIR_HEIGHT / full_height,
            )

            display_width = max(
                1,
                int(round(full_width * scale)),
            )

            display_height = max(
                1,
                int(round(full_height * scale)),
            )

            if source.count >= 3:
                bands = source.read(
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

                image_rgb = np.moveaxis(
                    bands,
                    0,
                    2,
                )

            else:
                band = source.read(
                    1,
                    out_shape=(
                        display_height,
                        display_width,
                    ),
                    resampling=(
                        rasterio.enums.Resampling.average
                    ),
                )

                image_rgb = np.stack(
                    [band, band, band],
                    axis=2,
                )

            image_rgb = normalize_to_8bit_rgb(
                image_rgb
            )

        (
            encoded,
            display_width,
            display_height,
            scale_x,
            scale_y,
        ) = encode_preview(
            image_rgb,
            PAIR_WIDTH,
            PAIR_HEIGHT,
        )

        return StreamingResponse(
            io.BytesIO(encoded),
            media_type="image/png",
            headers=preview_headers(
                source_id=source_id,
                full_width=full_width,
                full_height=full_height,
                display_width=display_width,
                display_height=display_height,
                scale_x=scale_x,
                scale_y=scale_y,
                crs=crs,
            ),
        )

    except HTTPException:
        raise

    except Exception as exc:
        try:
            destination.unlink()
        except OSError:
            pass

        raise HTTPException(
            status_code=400,
            detail=f"Could not load orthophoto: {exc}",
        )


def validate_points(
    points: list[list[float]],
    name: str,
) -> np.ndarray:
    if len(points) < MIN_POINT_PAIRS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"At least {MIN_POINT_PAIRS} "
                f"{name} are required"
            ),
        )

    try:
        array = np.asarray(
            points,
            dtype=np.float64,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {name}: {exc}",
        )

    if array.ndim != 2 or array.shape[1] != 2:
        raise HTTPException(
            status_code=400,
            detail=f"{name} must be an array of [x, y] pairs",
        )

    if not np.all(np.isfinite(array)):
        raise HTTPException(
            status_code=400,
            detail=f"{name} contains non-finite values",
        )

    return array


def project_points(
    homography: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    projected = cv2.perspectiveTransform(
        points.reshape(-1, 1, 2).astype(np.float64),
        homography,
    )

    return projected.reshape(-1, 2)


@router.post("/compute")
async def compute_homography(
    request: HomographyRequest,
):
    camera_points = validate_points(
        request.camera_points,
        "camera_points",
    )

    ortho_points = validate_points(
        request.ortho_points,
        "ortho_points",
    )

    if len(camera_points) != len(ortho_points):
        raise HTTPException(
            status_code=400,
            detail=(
                "camera_points and ortho_points must "
                "contain the same number of points"
            ),
        )

    if len(camera_points) < MIN_POINT_PAIRS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"At least {MIN_POINT_PAIRS} "
                "corresponding point pairs are required"
            ),
        )

    method_name = "USAC_MAGSAC"
    method = getattr(
        cv2,
        "USAC_MAGSAC",
        cv2.RANSAC,
    )

    try:
        homography, mask = cv2.findHomography(
            camera_points,
            ortho_points,
            method=method,
            ransacReprojThreshold=3.0,
            maxIters=10000,
            confidence=0.999,
        )

    except cv2.error:
        method_name = "RANSAC"

        homography, mask = cv2.findHomography(
            camera_points,
            ortho_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=10000,
            confidence=0.999,
        )

    if homography is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not calculate a homography. "
                "Choose non-collinear corresponding points."
            ),
        )

    homography = homography / homography[2, 2]

    projected = project_points(
        homography,
        camera_points,
    )

    errors = np.linalg.norm(
        projected - ortho_points,
        axis=1,
    )

    inlier_mask = (
        mask.ravel().astype(bool)
        if mask is not None
        else np.ones(
            len(errors),
            dtype=bool,
        )
    )

    inlier_errors = errors[inlier_mask]

    return {
        "h_values": homography.reshape(-1).tolist(),
        "method": method_name,
        "inlier_count": int(inlier_mask.sum()),
        "total_points": int(len(errors)),
        "inlier_percent": float(
            100.0 * inlier_mask.mean()
        ),
        "mean_reprojection_error": float(
            np.mean(errors)
        ),
        "median_reprojection_error": float(
            np.median(errors)
        ),
        "p95_reprojection_error": float(
            np.percentile(errors, 95)
        ),
        "max_reprojection_error": float(
            np.max(errors)
        ),
        "mean_inlier_error": float(
            np.mean(inlier_errors)
        ) if len(inlier_errors) else None,
        "projected_points": projected.tolist(),
        "inlier_mask": inlier_mask.tolist(),
    }


def insert_clickhouse_json(
    table: str,
    record: dict,
) -> requests.Response:
    response = requests.post(
        f"http://{CH_HOST}:{CH_PORT}/",
        params={"database": CH_DB},
        data=(
            f"INSERT INTO {table} "
            "FORMAT JSONEachRow\n"
            + json.dumps(record)
        ).encode("utf-8"),
        auth=(CH_USER, CH_PASSWORD),
        timeout=60,
    )

    return response


@router.post("/save")
async def save_homography(
    request: SaveHomographyRequest,
):
    intersection_id = validate_identifier(
        request.intersection_id,
        "intersection ID",
    )

    approach_id = validate_identifier(
        request.approach_id,
        "approach ID",
    )

    tag = validate_identifier(
        request.tag,
        "tag",
    )

    h_values = np.asarray(
        request.h_values,
        dtype=np.float64,
    )

    if h_values.shape != (9,):
        raise HTTPException(
            status_code=400,
            detail="h_values must contain exactly 9 values",
        )

    if not np.all(np.isfinite(h_values)):
        raise HTTPException(
            status_code=400,
            detail="h_values contains non-finite values",
        )

    record = {
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "tag": tag,
        "h_values": h_values.tolist(),
        "note": request.note,
    }

    try:
        response = insert_clickhouse_json(
            "trajectories.homography_metadata",
            record,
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

    return {
        "status": "success",
        "message": "Homography saved to ClickHouse",
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "tag": tag,
        "h_values": h_values.tolist(),
    }


@router.get("/{intersection_id}/{approach_id}")
async def get_latest_homography(
    intersection_id: str,
    approach_id: str,
    tag: str = "cam_to_map",
):
    intersection_id = validate_identifier(
        intersection_id,
        "intersection ID",
    )

    approach_id = validate_identifier(
        approach_id,
        "approach ID",
    )

    tag = validate_identifier(tag, "tag")

    intersection_sql = intersection_id.replace(
        "'",
        "\\'",
    )

    approach_sql = approach_id.replace(
        "'",
        "\\'",
    )

    tag_sql = tag.replace(
        "'",
        "\\'",
    )

    sql = f"""
    SELECT
        intersection_id,
        approach_id,
        tag,
        h_values,
        note,
        created_at
    FROM trajectories.homography_metadata
    WHERE intersection_id = '{intersection_sql}'
      AND approach_id = '{approach_sql}'
      AND tag = '{tag_sql}'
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
            detail="Homography not found",
        )

    return json.loads(
        response.text.splitlines()[0]
    )