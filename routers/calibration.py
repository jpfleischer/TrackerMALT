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
from fastapi.responses import StreamingResponse, FileResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from services.clickhouse import (
    CH_DB,
    CH_HOST,
    CH_PASSWORD,
    CH_PORT,
    CH_USER,
)
from services.calibration_overlay import load_ortho_bgr, overlay_warp_on_ortho
from services.calibration_grid import ortho_grid, matching_grid, save_binding, require_binding
from services.clickhouse import clickhouse_query, sql_escape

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
    camera_points: list[list[float]] = Field(..., min_length=3)
    ortho_points: list[list[float]] = Field(..., min_length=3)
    camera_size: list[int] = Field(default_factory=lambda: [PAIR_WIDTH, PAIR_HEIGHT])
    ortho_size: list[int] = Field(default_factory=list)
    method: str = "robust"


class SaveHomographyRequest(BaseModel):
    intersection_id: str
    approach_id: str
    tag: str = "cam_to_map"
    note: str = ""
    h_values: list[float] = Field(..., min_length=9, max_length=9)
    camera_points: list[list[float]] = Field(..., min_length=6)
    ortho_points: list[list[float]] = Field(..., min_length=6)
    camera_size: list[int] = Field(default_factory=lambda: [PAIR_WIDTH, PAIR_HEIGHT])
    ortho_size: list[int] = Field(default_factory=list)
    camera_filename: str = ""
    camera_source_id: str = ""
    ortho_filename: str = ""
    ortho_crs: str = ""
    ortho_grid: dict = Field(default_factory=dict)


class CalibrationOverlayRequest(BaseModel):
    intersection_id: str
    approach_id: str
    h_values: list[float] = Field(..., min_length=9, max_length=9)
    camera_source_id: str
    ortho_grid: dict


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
    grid: dict | None = None,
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
        "X-Ortho-Grid": json.dumps(grid or {}),
        "Cache-Control": "no-store",
        "Access-Control-Expose-Headers": (
            "X-Source-ID,"
            "X-Full-Width,"
            "X-Full-Height,"
            "X-Display-Width,"
            "X-Display-Height,"
            "X-Scale-X,"
            "X-Scale-Y,"
            "X-CRS,X-Ortho-Grid"
        ),
    }

@router.post("/preview/video")
async def preview_video_first_frame(
    source_file: UploadFile = File(...),
):
    if not source_file.filename:
        raise HTTPException(
            status_code=400,
            detail="A video file is required",
        )

    filename = Path(source_file.filename).name
    extension = Path(filename).suffix.lower()

    allowed_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
    }

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                "Supported video files are "
                "MP4, AVI, MOV, and MKV"
            ),
        )

    source_id = uuid.uuid4().hex
    video_path = CALIBRATION_DIR / (
        f"{source_id}{extension}"
    )

    capture = None

    try:
        await save_upload(
            source_file,
            video_path,
        )

        capture = cv2.VideoCapture(
            str(video_path)
        )

        if not capture.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not open the uploaded video",
            )

        success, frame_bgr = capture.read()

        if not success or frame_bgr is None:
            raise HTTPException(
                status_code=400,
                detail="Could not read the first video frame",
            )

        original_height, original_width = (
            frame_bgr.shape[:2]
        )

        # RoadPairer calibration space.
        # This keeps the homography compatible with
        # the TrackerMALT camera-coordinate space.
        pair_width = PAIR_WIDTH
        pair_height = PAIR_HEIGHT

        if (
            original_width != pair_width
            or original_height != pair_height
        ):
            frame_bgr = cv2.resize(
                frame_bgr,
                (pair_width, pair_height),
                interpolation=cv2.INTER_AREA,
            )

        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        success, encoded = cv2.imencode(
            ".png",
            cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR,
            ),
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                3,
            ],
        )

        if not success:
            raise RuntimeError(
                "Could not encode the first video frame"
            )

        # Fit the 1280x720 pairer image into the browser panel.
        display_width = pair_width
        display_height = pair_height

        max_width = PAIR_WIDTH
        max_height = PAIR_HEIGHT

        display_scale = min(
            1.0,
            max_width / pair_width,
            max_height / pair_height,
        )

        display_width = max(
            1,
            int(pair_width * display_scale),
        )

        display_height = max(
            1,
            int(pair_height * display_scale),
        )

        if (
            display_width != pair_width
            or display_height != pair_height
        ):
            preview_bgr = cv2.resize(
                frame_bgr,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA,
            )

            success, encoded = cv2.imencode(
                ".png",
                preview_bgr,
                [
                    cv2.IMWRITE_PNG_COMPRESSION,
                    3,
                ],
            )

            if not success:
                raise RuntimeError(
                    "Could not encode resized video preview"
                )

        scale_x = display_width / pair_width
        scale_y = display_height / pair_height

        return StreamingResponse(
            io.BytesIO(encoded.tobytes()),
            media_type="image/png",
            headers={
                "X-Source-ID": source_id,
                "X-Original-Width": str(original_width),
                "X-Original-Height": str(original_height),
                "X-Full-Width": str(pair_width),
                "X-Full-Height": str(pair_height),
                "X-Display-Width": str(display_width),
                "X-Display-Height": str(display_height),
                "X-Scale-X": str(scale_x),
                "X-Scale-Y": str(scale_y),
                "X-Frame-Index": "0",
                "Cache-Control": "no-store",
                "Access-Control-Expose-Headers": (
                    "X-Source-ID,"
                    "X-Original-Width,"
                    "X-Original-Height,"
                    "X-Full-Width,"
                    "X-Full-Height,"
                    "X-Display-Width,"
                    "X-Display-Height,"
                    "X-Scale-X,"
                    "X-Scale-Y,"
                    "X-Frame-Index"
                ),
            },
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not extract the first video frame: "
                f"{exc}"
            ),
        )

    finally:
        if capture is not None:
            capture.release()

        try:
            video_path.unlink()
        except OSError:
            pass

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

        original_height, original_width = image_rgb.shape[:2]
        image_rgb = cv2.resize(
            image_rgb,
            (PAIR_WIDTH, PAIR_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        encoded, display_width, display_height, scale_x, scale_y = encode_preview(
            image_rgb, PAIR_WIDTH, PAIR_HEIGHT
        )
        preview_directory = CALIBRATION_DIR / "camera_previews"
        preview_directory.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(preview_directory / f"{source_id}.png", "wb") as output:
            await output.write(encoded)
        destination.unlink(missing_ok=True)

        return StreamingResponse(
            io.BytesIO(encoded),
            media_type="image/png",
            headers=preview_headers(
                source_id=source_id,
                full_width=PAIR_WIDTH,
                full_height=PAIR_HEIGHT,
                display_width=display_width,
                display_height=display_height,
                scale_x=scale_x,
                scale_y=scale_y,
                crs=f"normalized-from:{original_width}x{original_height}",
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
            grid = ortho_grid(source) if source.crs and source.crs.is_projected else {}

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
            _,
            _,
        ) = encode_preview(
            image_rgb,
            PAIR_WIDTH,
            PAIR_HEIGHT,
        )
        # image_rgb was already downsampled; report the scale from the
        # original GeoTIFF so browser clicks become full-resolution points.
        scale_x = display_width / full_width
        scale_y = display_height / full_height
        destination.unlink(missing_ok=True)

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
                grid=grid,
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


def registered_ortho_grid(intersection_id: str, approach_id: str) -> dict:
    response = clickhouse_query(f"""SELECT ortho_path FROM {CH_DB}.intersections
        WHERE intersection_id='{sql_escape(intersection_id)}'
          AND approach_id='{sql_escape(approach_id)}'
        ORDER BY created_at DESC LIMIT 1 FORMAT JSONEachRow""")
    if not response.ok:
        raise HTTPException(502, "Could not check the registered calibration map")
    rows = [json.loads(line) for line in response.text.splitlines() if line]
    if not rows:
        raise HTTPException(409, "Register an orthophoto for this approach before using calibration")
    try:
        with rasterio.open(rows[0]["ortho_path"]) as dataset:
            return ortho_grid(dataset)
    except (ValueError, rasterio.errors.RasterioError) as exc:
        raise HTTPException(409, "Calibration requires an available projected map with linear units") from exc


def project_points(
    homography: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    projected = cv2.perspectiveTransform(
        points.reshape(-1, 1, 2).astype(np.float64),
        homography,
    )

    return projected.reshape(-1, 2)


@router.post("/overlay")
async def calibration_overlay(request: CalibrationOverlayRequest):
    intersection_id = validate_identifier(request.intersection_id, "intersection ID")
    approach_id = validate_identifier(request.approach_id, "approach ID")
    # Parameters are validated above; use ClickHouse-safe escaped values in these
    # tightly scoped metadata lookups.
    safe_intersection = intersection_id.replace("'", "\\'")
    safe_approach = approach_id.replace("'", "\\'")

    def lookup(table: str, column: str) -> Path:
        response = requests.post(
            f"http://{CH_HOST}:{CH_PORT}/",
            params={"database": CH_DB},
            data=f"""SELECT {column} FROM {CH_DB}.{table}
            WHERE intersection_id = '{safe_intersection}' AND approach_id = '{safe_approach}'
            ORDER BY created_at DESC LIMIT 1 FORMAT TSVRaw""".encode("utf-8"),
            auth=(CH_USER, CH_PASSWORD), timeout=60,
        )
        if not response.ok:
            raise HTTPException(status_code=502, detail=f"ClickHouse error: {response.text}")
        value = response.text.strip()
        if not value:
            raise HTTPException(status_code=404, detail=f"No registered {table} image was found")
        path = Path(value).resolve()
        allowed = Path("/mnt/orthos").resolve() if table == "intersections" else CALIBRATION_DIR.resolve()
        if allowed not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="Registered image file is unavailable")
        return path

    camera_path = saved_camera_preview(request.camera_source_id)
    ortho_path = await run_in_threadpool(lookup, "intersections", "ortho_path")
    with rasterio.open(ortho_path) as dataset:
        if not matching_grid(request.ortho_grid, ortho_grid(dataset)):
            raise HTTPException(409, "The loaded map and registered map differ. Reload Calibration before building the overlay.")
    camera = cv2.imdecode(np.fromfile(str(camera_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if camera is None:
        raise HTTPException(status_code=400, detail="Registered camera image could not be decoded")
    camera = cv2.resize(camera, (PAIR_WIDTH, PAIR_HEIGHT), interpolation=cv2.INTER_AREA)
    ortho = load_ortho_bgr(ortho_path)
    homography = np.asarray(request.h_values, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(homography)):
        raise HTTPException(status_code=400, detail="Homography contains invalid values")
    height, width = ortho.shape[:2]
    warped = cv2.warpPerspective(camera, homography, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((PAIR_HEIGHT, PAIR_WIDTH), 255, dtype=np.uint8), homography,
                               (width, height), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    result = overlay_warp_on_ortho(
        ortho_bgr=ortho, bev_bgr=warped, mask_u8=mask,
        alpha_strength=0.70, background_darken=0.65,
        draw_outline=True, outline_thickness=3,
    )
    success, encoded = cv2.imencode(".png", result, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise HTTPException(status_code=500, detail="Calibration overlay could not be encoded")
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png",
                             headers={"Cache-Control": "no-store"})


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

    requested_minimum = 3 if request.method.strip().lower() == "piecewise_affine" else MIN_POINT_PAIRS
    if len(camera_points) < requested_minimum:
        raise HTTPException(
            status_code=400,
            detail=(
                f"At least {requested_minimum} "
                "corresponding point pairs are required"
            ),
        )

    solve_method = request.method.strip().lower()
    if solve_method not in {"robust", "least_squares", "piecewise_affine"}:
        raise HTTPException(status_code=400, detail="Unknown calibration method")

    if solve_method == "piecewise_affine":
        if len(camera_points) < 3:
            raise HTTPException(status_code=400, detail="Piecewise affine requires 3 point pairs")
        if cv2.contourArea(cv2.convexHull(camera_points.astype(np.float32))) < 1.0:
            raise HTTPException(status_code=400, detail="Piecewise affine points must not be collinear")
        errors = np.zeros(len(camera_points), dtype=np.float64)
        return {
            "h_values": None,
            "method": "Piecewise Affine (exact landmarks)",
            "inlier_count": len(camera_points),
            "total_points": len(camera_points),
            "inlier_percent": 100.0,
            "mean_reprojection_error": 0.0,
            "rmse_reprojection_error": 0.0,
            "median_reprojection_error": 0.0,
            "p95_reprojection_error": 0.0,
            "max_reprojection_error": 0.0,
            "mean_inlier_error": 0.0,
            "projected_points": ortho_points.tolist(),
            "inlier_mask": [True] * len(camera_points),
            "camera_coverage": {},
            "ortho_coverage": {},
            "matrix_condition": None,
            "quality": "preview",
            "quality_issues": ["Piecewise affine is a local warp and cannot be saved as the worker's 3x3 homography"],
        }

    # Same fallback order and old-signature compatibility as the desktop pairer.
    methods = [("Least Squares", 0)] if solve_method == "least_squares" else [
        (name, getattr(cv2, name)) for name in ("USAC_MAGSAC", "USAC_ACCURATE", "RANSAC")
        if hasattr(cv2, name)
    ]
    homography = mask = None
    for method_name, method in methods:
        try:
            try:
                homography, mask = cv2.findHomography(
                    camera_points, ortho_points, method=method,
                    ransacReprojThreshold=15.0, maxIters=10000, confidence=0.999,
                )
            except TypeError:
                homography, mask = cv2.findHomography(camera_points, ortho_points, method, 15.0)
        except (cv2.error, TypeError):
            continue
        if homography is not None and (solve_method == "least_squares" or mask is not None):
            break
        homography = None

    if homography is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not calculate a homography. "
                "Choose non-collinear corresponding points."
            ),
        )

    # Match the desktop pairer: refit the accepted road landmarks after
    # robust outlier selection. Keep the original mask for quality reporting.
    if solve_method == "robust" and mask is not None and int(mask.sum()) >= 4:
        accepted = mask.ravel().astype(bool)
        refit, _ = cv2.findHomography(camera_points[accepted], ortho_points[accepted], 0)
        if refit is not None and np.isfinite(refit).all():
            homography = refit
    if (homography.shape != (3, 3) or not np.isfinite(homography).all()
            or np.linalg.slogdet(homography)[0] == 0):
        raise HTTPException(400, "Calibration produced a singular or invalid transform; choose well-spread road landmarks")
    scale = homography[2, 2] or np.max(np.abs(homography))
    homography = homography / scale
    denominators = camera_points @ homography[2, :2] + homography[2, 2]
    magnitude = np.abs(camera_points) @ np.abs(homography[2, :2]) + abs(homography[2, 2])
    if (np.any(np.abs(denominators) <= 32 * np.finfo(float).eps * magnitude)
            or (np.any(denominators < 0) and np.any(denominators > 0))):
        raise HTTPException(400, "Calibration crosses a projection horizon between road landmarks; review the point pairs")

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

    def point_coverage(points: np.ndarray, size: list[int]) -> dict:
        if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
            return {"x_percent": None, "y_percent": None}
        return {
            "x_percent": float(100.0 * np.ptp(points[:, 0]) / size[0]),
            "y_percent": float(100.0 * np.ptp(points[:, 1]) / size[1]),
        }

    camera_coverage = point_coverage(camera_points, request.camera_size)
    ortho_coverage = point_coverage(ortho_points, request.ortho_size)
    quality_issues = []
    if len(errors) < 6:
        quality_issues.append("Use at least 6 point pairs")
    if float(inlier_mask.mean()) < 0.75:
        quality_issues.append("Fewer than 75% of point pairs are inliers")
    if float(np.percentile(errors, 95)) > 8.0:
        quality_issues.append("95th-percentile reprojection error exceeds 8 pixels")
    for label, coverage in (("camera", camera_coverage), ("orthophoto", ortho_coverage)):
        if coverage["x_percent"] is not None and (
            coverage["x_percent"] < 15 or coverage["y_percent"] < 15
        ):
            quality_issues.append(
                f"{label.title()} points cover less than 15% in one dimension"
            )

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
        "rmse_reprojection_error": float(np.sqrt(np.mean(errors ** 2))),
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
        "camera_coverage": camera_coverage,
        "ortho_coverage": ortho_coverage,
        "matrix_condition": float(np.linalg.cond(homography)),
        "quality": "pass" if not quality_issues else "review",
        "quality_issues": quality_issues,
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

    if len(request.camera_points) != len(request.ortho_points):
        raise HTTPException(status_code=400, detail="Point pair counts do not match")
    if request.camera_size != [PAIR_WIDTH, PAIR_HEIGHT]:
        raise HTTPException(status_code=400, detail="Saved calibration must use the normalized 1280×720 camera image")
    if len(request.ortho_size) != 2 or min(request.ortho_size) <= 0:
        raise HTTPException(status_code=400, detail="Full-resolution orthophoto dimensions are required")
    for name, points, size in (("camera", request.camera_points, request.camera_size),
                               ("orthophoto", request.ortho_points, request.ortho_size)):
        coordinates = validate_points(points, name)
        if np.any(coordinates < 0) or np.any(coordinates >= np.asarray(size)):
            raise HTTPException(status_code=400, detail=f"{name.title()} control points must lie inside the selected image")

    computed = await compute_homography(
        HomographyRequest(
            camera_points=request.camera_points,
            ortho_points=request.ortho_points,
            camera_size=request.camera_size,
            ortho_size=request.ortho_size,
        )
    )
    if computed["quality"] != "pass":
        raise HTTPException(
            status_code=400,
            detail="Calibration needs correction before saving: " + "; ".join(computed["quality_issues"]),
        )
    h_values = np.asarray(computed["h_values"], dtype=np.float64)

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

    grid = await run_in_threadpool(registered_ortho_grid, intersection_id, approach_id)
    if request.ortho_size != grid["size"] or not matching_grid(request.ortho_grid, grid):
        raise HTTPException(409, "The calibration preview and registered map differ. Reload the registered map and recalibrate.")

    if request.camera_source_id:
        saved_camera_preview(request.camera_source_id)

    record = {
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "tag": tag,
        "h_values": h_values.tolist(),
        "note": request.note,
    }

    # Prepare the matrix-keyed binding before making this matrix active.
    # A failed disk write must not publish a calibration that cannot be loaded.
    await run_in_threadpool(save_binding, CALIBRATION_DIR, intersection_id, approach_id, tag, h_values, grid)
    try:
        response = await run_in_threadpool(
            insert_clickhouse_json, "trajectories.homography_metadata",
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


    audit_id = uuid.uuid4().hex
    audit_directory = CALIBRATION_DIR / "metadata" / intersection_id
    audit_directory.mkdir(parents=True, exist_ok=True)
    audit_record = {
        "audit_id": audit_id,
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "tag": tag,
        "note": request.note,
        "h_values": h_values.tolist(),
        "camera_points": request.camera_points,
        "ortho_points": request.ortho_points,
        "camera_size": request.camera_size,
        "ortho_size": request.ortho_size,
        "camera_filename": request.camera_filename,
        "camera_source_id": request.camera_source_id,
        "ortho_filename": request.ortho_filename,
        "ortho_crs": request.ortho_crs,
        "ortho_grid": grid,
        "quality": computed,
    }
    audit_path = audit_directory / f"{audit_id}.json"
    async with aiofiles.open(audit_path, "w") as audit_file:
        await audit_file.write(json.dumps(audit_record, indent=2))

    return {
        "status": "success",
        "message": "Homography saved to ClickHouse",
        "intersection_id": intersection_id,
        "approach_id": approach_id,
        "tag": tag,
        "h_values": h_values.tolist(),
        "audit_id": audit_id,
        "quality": computed,
    }


@router.get("/records/{intersection_id}")
async def list_calibrations(intersection_id: str):
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    intersection_sql = intersection_id.replace("'", "\\'")
    sql = f"""
    SELECT intersection_id, approach_id, tag, h_values, note, created_at
    FROM trajectories.homography_metadata
    WHERE intersection_id = '{intersection_sql}'
    ORDER BY created_at DESC
    FORMAT JSON
    """
    try:
        response = await run_in_threadpool(requests.post,
            f"http://{CH_HOST}:{CH_PORT}/",
            params={"database": CH_DB},
            data=sql.encode("utf-8"),
            auth=(CH_USER, CH_PASSWORD),
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"ClickHouse request failed: {exc}")
    records = response.json().get("data", [])
    audit_directory = CALIBRATION_DIR / "metadata" / intersection_id
    audits = []
    if audit_directory.is_dir():
        for path in sorted(audit_directory.glob("*.json"), reverse=True):
            try:
                audits.append(json.loads(path.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
    return {"records": records, "audits": audits}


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
        response = await run_in_threadpool(requests.post,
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

    record = json.loads(response.text.splitlines()[0])
    grid = await run_in_threadpool(registered_ortho_grid, intersection_id, approach_id)
    try:
        await run_in_threadpool(require_binding, CALIBRATION_DIR, intersection_id, approach_id, tag, record["h_values"], grid)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc
    return {**record, "ortho_grid": grid}


def saved_camera_preview(source_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", source_id):
        raise HTTPException(400, "Invalid saved camera image reference")
    path = CALIBRATION_DIR / "camera_previews" / f"{source_id}.png"
    if not path.is_file():
        raise HTTPException(404, "Saved camera image is unavailable. Reload the image in Calibration and save again.")
    return path


@router.get("/{intersection_id}/{approach_id}/camera")
async def get_saved_camera_image(intersection_id: str, approach_id: str, tag: str = "cam_to_map"):
    intersection_id = validate_identifier(intersection_id, "intersection ID")
    approach_id = validate_identifier(approach_id, "approach ID")
    tag = validate_identifier(tag, "tag")
    record = await get_latest_homography(intersection_id, approach_id, tag)
    directory = CALIBRATION_DIR / "metadata" / intersection_id
    paths = sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for audit_path in paths:
        try:
            audit = json.loads(audit_path.read_text())
            if (audit.get("approach_id") != approach_id or audit.get("tag") != tag
                    or audit.get("h_values") != record["h_values"]):
                continue
        except (OSError, ValueError):
            continue
        if audit.get("camera_source_id"):
            return FileResponse(saved_camera_preview(audit["camera_source_id"]), media_type="image/png", headers={"Cache-Control":"no-store"})
        # Older audits identify the registered image by name and calibration time.
        filename = audit.get("camera_filename")
        if not filename:
            continue
        from routers.intersections import query_json, CAMERA_DIR
        rows = query_json(f"""SELECT image_path FROM {CH_DB}.intersection_images
            WHERE intersection_id = '{sql_escape(intersection_id)}'
              AND approach_id = '{sql_escape(approach_id)}'
              AND image_filename = '{sql_escape(filename)}'
              AND created_at <= toDateTime('{sql_escape(record['created_at'])}')
            ORDER BY created_at DESC LIMIT 1 FORMAT JSON""")
        if rows:
            path = Path(rows[0]["image_path"]).resolve()
            if CAMERA_DIR.resolve() in path.parents and path.is_file():
                return FileResponse(path, headers={"Cache-Control":"no-store"})
    raise HTTPException(404, "No image was saved with this camera calibration. Load its image in Calibration and save the calibration.")
