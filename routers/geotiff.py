import io
import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urljoin

import aiofiles
import cv2
import numpy as np
import rasterio
import requests
import urllib3
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse, Response

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

router = APIRouter(
    prefix="/api/geotiff",
    tags=["geotiff"],
)

ORTHO_DIR = Path(
    os.getenv("ORTHO_DIR", "/mnt/orthos")
)

CROP_DIR = Path(
    os.getenv("CROP_DIR", "/mnt/crops")
)

ORTHO_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_IMAGESERVER = (
    "https://mcgis4.monroecounty-fl.gov/"
    "public/rest/services/Images/Orthos2025/ImageServer"
)

REQUEST_TIMEOUT = 1800
JSON_TIMEOUT = 120
MAX_WIDTH = 15000
MAX_HEIGHT = 4100
HTTP_SESSION = requests.Session()


def safe_filename(filename: str) -> str:
    filename = Path(filename).name
    filename = re.sub(
        r"[^A-Za-z0-9_.-]",
        "_",
        filename,
    )

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename",
        )

    return filename


def validate_tiff_filename(filename: str) -> str:
    filename = safe_filename(filename)

    if Path(filename).suffix.lower() not in {
        ".tif",
        ".tiff",
    }:
        raise HTTPException(
            status_code=400,
            detail="Filename must end with .tif or .tiff",
        )

    return filename


def is_tiff_signature(data: bytes) -> bool:
    return data.startswith(
        (
            b"II*\x00",
            b"MM\x00*",
        )
    )


def validate_bbox(bbox: str) -> tuple[float, float, float, float]:
    values = [
        value.strip()
        for value in bbox.split(",")
        if value.strip()
    ]

    if len(values) != 4:
        raise HTTPException(
            status_code=400,
            detail=(
                "Bounding box must use the format "
                "minLon,minLat,maxLon,maxLat"
            ),
        )

    try:
        min_lon, min_lat, max_lon, max_lat = (
            float(value)
            for value in values
        )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Bounding box values must be numeric",
        )

    if min_lon >= max_lon:
        raise HTTPException(
            status_code=400,
            detail="minLon must be smaller than maxLon",
        )

    if min_lat >= max_lat:
        raise HTTPException(
            status_code=400,
            detail="minLat must be smaller than maxLat",
        )

    return min_lon, min_lat, max_lon, max_lat


def validate_source_id(source_id: str) -> str:
    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        source_id,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid source ID",
        )

    return source_id


def source_path_for_id(source_id: str) -> Path:
    source_id = validate_source_id(source_id)

    matches = [
        *CROP_DIR.glob(f"{source_id}.tif"),
        *CROP_DIR.glob(f"{source_id}.tiff"),
    ]

    if not matches:
        raise HTTPException(
            status_code=404,
            detail="Uploaded source GeoTIFF was not found",
        )

    return matches[0]


def read_response_error(response: requests.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:1000]

    if "error" in data:
        error = data["error"] or {}
        details = error.get("details") or []

        message = (
            f"ImageServer error "
            f"{error.get('code', 'unknown')}: "
            f"{error.get('message', 'Unknown error')}"
        )

        if details:
            message += " " + " ".join(
                str(item)
                for item in details
            )

        return message

    return str(data)[:1000]


def write_stream_to_file(
    response: requests.Response,
    destination: Path,
    first_chunk: bytes | None = None,
) -> int:
    total_bytes = 0

    with destination.open("wb") as output:
        if first_chunk:
            output.write(first_chunk)
            total_bytes += len(first_chunk)

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):
            if chunk:
                output.write(chunk)
                total_bytes += len(chunk)

    return total_bytes


def read_tiff_metadata(path: Path) -> dict:
    with path.open("rb") as input_file:
        signature = input_file.read(4)

    if not is_tiff_signature(signature):
        with path.open("rb") as input_file:
            preview = input_file.read(500)

        raise HTTPException(
            status_code=502,
            detail=(
                "The downloaded file is not a valid TIFF. "
                f"Response begins with: {preview!r}"
            ),
        )

    try:
        with rasterio.open(path) as dataset:
            return {
                "width": int(dataset.width),
                "height": int(dataset.height),
                "bands": int(dataset.count),
                "crs": str(dataset.crs or ""),
                "dtypes": list(dataset.dtypes),
            }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not open GeoTIFF: {exc}",
        )


def request_image(
    url: str,
    params: dict,
) -> requests.Response:
    try:
        return HTTP_SESSION.get(
            url,
            params=params,
            stream=True,
            timeout=(30, REQUEST_TIMEOUT),
            verify=True,
        )
    except requests.exceptions.SSLError:
        return HTTP_SESSION.get(
            url,
            params=params,
            stream=True,
            timeout=(30, REQUEST_TIMEOUT),
            verify=False,
        )


def request_json(
    url: str,
    params: dict,
) -> requests.Response:
    try:
        return HTTP_SESSION.get(
            url,
            params=params,
            timeout=(30, JSON_TIMEOUT),
            verify=True,
        )
    except requests.exceptions.SSLError:
        return HTTP_SESSION.get(
            url,
            params=params,
            timeout=(30, JSON_TIMEOUT),
            verify=False,
        )


@router.post("/download")
def download_geotiff(
    imageserver_url: str = Form(DEFAULT_IMAGESERVER),
    bbox: str = Form(
        "-81.753611,24.568889,-81.749722,24.570556"
    ),
    output_sr: int = Form(32617),
    width: int = Form(3500),
    height: int = Form(3500),
    output_filename: str = Form(
        "ortho_monroe_2025.tif"
    ),
):
    imageserver_url = imageserver_url.strip().rstrip("/")
    output_filename = validate_tiff_filename(
        output_filename
    )

    if not imageserver_url.startswith(
        ("http://", "https://")
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid ImageServer URL",
        )

    if width < 1 or width > MAX_WIDTH:
        raise HTTPException(
            status_code=400,
            detail=f"Width must be between 1 and {MAX_WIDTH}",
        )

    if height < 1 or height > MAX_HEIGHT:
        raise HTTPException(
            status_code=400,
            detail=f"Height must be between 1 and {MAX_HEIGHT}",
        )

    min_lon, min_lat, max_lon, max_lat = (
        validate_bbox(bbox)
    )

    export_url = f"{imageserver_url}/exportImage"

    export_params = {
        "f": "image",
        "bbox": (
            f"{min_lon},{min_lat},"
            f"{max_lon},{max_lat}"
        ),
        "bboxSR": "4326",
        "imageSR": str(output_sr),
        "size": f"{width},{height}",
        "format": "tiff",
        "pixelType": "U8",
        "noData": "0",
    }

    output_path = ORTHO_DIR / output_filename
    cache_path = output_path.with_suffix(
        output_path.suffix + ".request.json"
    )
    request_identity = {
        "imageserver_url": imageserver_url,
        "bbox": [min_lon, min_lat, max_lon, max_lat],
        "output_sr": output_sr,
        "width": width,
        "height": height,
    }

    if output_path.is_file() and cache_path.is_file():
        try:
            cached_identity = json.loads(cache_path.read_text())
            if cached_identity == request_identity:
                metadata = read_tiff_metadata(output_path)
                return FileResponse(
                    path=str(output_path),
                    filename=output_filename,
                    media_type="image/tiff",
                    headers={
                        "X-GeoTIFF-Width": str(metadata["width"]),
                        "X-GeoTIFF-Height": str(metadata["height"]),
                        "X-GeoTIFF-CRS": metadata["crs"],
                        "X-GeoTIFF-Cache": "hit",
                    },
                )
        except (OSError, ValueError, HTTPException):
            pass

    temporary_path = ORTHO_DIR / (
        f".{output_filename}."
        f"{uuid.uuid4().hex}.part"
    )

    response = None
    tiff_response = None

    try:
        response = request_image(
            export_url,
            export_params,
        )

        first_chunk = next(
            response.iter_content(
                chunk_size=1024 * 1024
            ),
            b"",
        )

        direct_tiff = (
            response.ok
            and is_tiff_signature(first_chunk)
        )

        if direct_tiff:
            total_bytes = write_stream_to_file(
                response,
                temporary_path,
                first_chunk,
            )

            if total_bytes == 0:
                raise HTTPException(
                    status_code=502,
                    detail="ImageServer returned an empty TIFF",
                )

        else:
            response.close()
            response = None

            json_params = dict(export_params)
            json_params["f"] = "json"

            json_response = request_json(
                export_url,
                json_params,
            )

            if not json_response.ok:
                raise HTTPException(
                    status_code=502,
                    detail=read_response_error(
                        json_response
                    ),
                )

            try:
                server_data = json_response.json()
            except ValueError:
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "ImageServer did not return JSON: "
                        f"{json_response.text[:1000]}"
                    ),
                )

            if "error" in server_data:
                raise HTTPException(
                    status_code=502,
                    detail=read_response_error(
                        json_response
                    ),
                )

            href = server_data.get("href")

            if not href:
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "ImageServer JSON response did not "
                        f"include an href: {server_data}"
                    ),
                )

            tiff_url = urljoin(
                f"{imageserver_url}/",
                href,
            )

            tiff_response = request_image(
                tiff_url,
                {},
            )

            if not tiff_response.ok:
                raise HTTPException(
                    status_code=502,
                    detail=read_response_error(
                        tiff_response
                    ),
                )

            first_tiff_chunk = next(
                tiff_response.iter_content(
                    chunk_size=1024 * 1024
                ),
                b"",
            )

            if not is_tiff_signature(
                first_tiff_chunk
            ):
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "ImageServer href did not return "
                        "a valid TIFF"
                    ),
                )

            total_bytes = write_stream_to_file(
                tiff_response,
                temporary_path,
                first_tiff_chunk,
            )

            if total_bytes == 0:
                raise HTTPException(
                    status_code=502,
                    detail="ImageServer returned an empty TIFF",
                )

        metadata = read_tiff_metadata(
            temporary_path
        )

        os.replace(
            temporary_path,
            output_path,
        )
        try:
            cache_path.write_text(
                json.dumps(request_identity, sort_keys=True)
            )
        except OSError:
            # A cache manifest is an optimization; the GeoTIFF itself is valid.
            pass

        return FileResponse(
            path=str(output_path),
            filename=output_filename,
            media_type="image/tiff",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{output_filename}"'
                ),
                "X-GeoTIFF-Width": str(
                    metadata["width"]
                ),
                "X-GeoTIFF-Height": str(
                    metadata["height"]
                ),
                "X-GeoTIFF-CRS": metadata["crs"],
                "X-GeoTIFF-Cache": "miss",
            },
        )

    except HTTPException:
        raise

    except requests.exceptions.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"ImageServer request failed: {exc}",
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"GeoTIFF download failed: {exc}",
        )

    finally:
        if response is not None:
            response.close()

        if tiff_response is not None:
            tiff_response.close()

        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass


@router.post("/preview")
async def geotiff_preview(
    source_file: UploadFile = File(...),
):
    if not source_file.filename:
        raise HTTPException(
            status_code=400,
            detail="A GeoTIFF file is required",
        )

    extension = Path(
        source_file.filename
    ).suffix.lower()

    if extension not in {".tif", ".tiff"}:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file must be .tif or .tiff",
        )

    source_id = uuid.uuid4().hex
    source_path = CROP_DIR / (
        f"{source_id}{extension}"
    )

    try:
        async with aiofiles.open(
            source_path,
            "wb",
        ) as output:
            while True:
                chunk = await source_file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                await output.write(chunk)

        with rasterio.open(source_path) as source:
            full_width = int(source.width)
            full_height = int(source.height)

            target_width = min(
                full_width,
                1500,
            )

            target_height = min(
                full_height,
                900,
            )

            scale = min(
                1.0,
                target_width / full_width,
                target_height / full_height,
            )

            display_width = max(
                1,
                int(full_width * scale),
            )

            display_height = max(
                1,
                int(full_height * scale),
            )

            if source.count >= 3:
                bands = source.read(
                    [1, 2, 3],
                    out_shape=(
                        3,
                        display_height,
                        display_width,
                    ),
                    resampling=rasterio.enums.Resampling.average,
                )
            else:
                band = source.read(
                    1,
                    out_shape=(
                        display_height,
                        display_width,
                    ),
                    resampling=rasterio.enums.Resampling.average,
                )

                bands = np.stack(
                    [band, band, band],
                    axis=0,
                )

            rgb = np.moveaxis(
                bands,
                0,
                2,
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
                    "Could not encode preview"
                )

            scale_x = display_width / full_width
            scale_y = display_height / full_height

            crs = str(source.crs or "")

        return StreamingResponse(
            io.BytesIO(encoded.tobytes()),
            media_type="image/png",
            headers={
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
            },
        )

    except Exception as exc:
        try:
            source_path.unlink()
        except OSError:
            pass

        raise HTTPException(
            status_code=400,
            detail=f"Could not load GeoTIFF: {exc}",
        )


@router.post("/preview-upload")
async def geotiff_raw_upload_preview(
    request: Request,
    filename: str = Query(...),
):
    """Accept browser uploads without multipart framing.

    Some forwarded development connections corrupt large multipart bodies.
    Reading the TIFF as an octet stream avoids that boundary parsing while
    preserving the existing preview and retained-source behavior.
    """
    safe_filename = Path(filename).name
    if Path(safe_filename).suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="The uploaded file must be .tif or .tiff")

    temporary = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
    upload = UploadFile(file=temporary, filename=safe_filename)
    try:
        async for chunk in request.stream():
            temporary.write(chunk)
        temporary.seek(0)
        return await geotiff_preview(upload)
    finally:
        await upload.close()


def preview_response_for_path(
    source_path: Path,
    source_id: str,
) -> Response:
    with rasterio.open(source_path) as source:
        full_width = int(source.width)
        full_height = int(source.height)
        scale = min(1.0, 1500 / full_width, 900 / full_height)
        display_width = max(1, int(full_width * scale))
        display_height = max(1, int(full_height * scale))

        indexes = [1, 2, 3] if source.count >= 3 else [1]
        bands = source.read(
            indexes,
            out_shape=(len(indexes), display_height, display_width),
            resampling=rasterio.enums.Resampling.average,
        )
        if len(indexes) == 1:
            bands = np.repeat(bands, 3, axis=0)

        rgb = np.moveaxis(bands, 0, 2).astype(np.float32)
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
        low, high = np.percentile(rgb, [1, 99], axis=(0, 1))
        span = np.maximum(high - low, 1.0)
        preview = np.clip(
            (rgb - low.reshape(1, 1, 3))
            / span.reshape(1, 1, 3)
            * 255.0,
            0,
            255,
        ).astype(np.uint8)

        success, encoded = cv2.imencode(
            ".png",
            cv2.cvtColor(preview, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 3],
        )
        if not success:
            raise RuntimeError("Could not encode preview")
        crs = str(source.crs or "")

    # PNG is already encoded in memory. BytesIO iteration would split it at
    # every newline, causing thousands of tiny asynchronous response chunks.
    return Response(
        encoded.tobytes(),
        media_type="image/png",
        headers={
            "X-Source-ID": source_id,
            "X-Full-Width": str(full_width),
            "X-Full-Height": str(full_height),
            "X-Display-Width": str(display_width),
            "X-Display-Height": str(display_height),
            "X-Scale-X": str(display_width / full_width),
            "X-Scale-Y": str(display_height / full_height),
            "X-CRS": crs,
            "Cache-Control": "no-store",
            "Access-Control-Expose-Headers": (
                "X-Source-ID,X-Full-Width,X-Full-Height,"
                "X-Display-Width,X-Display-Height,X-Scale-X,X-Scale-Y,X-CRS"
            ),
        },
    )


@router.post("/preview-existing")
def preview_existing_geotiff(
    relative_path: str = Form(...),
):
    requested_path = (ORTHO_DIR / relative_path).resolve()
    try:
        requested_path.relative_to(ORTHO_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid GeoTIFF path")
    if not requested_path.is_file():
        raise HTTPException(status_code=404, detail="GeoTIFF file not found")
    if requested_path.suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="Only GeoTIFF files can be cropped")

    source_id = uuid.uuid4().hex
    source_path = CROP_DIR / f"{source_id}{requested_path.suffix.lower()}"
    try:
        try:
            os.link(requested_path, source_path)
        except OSError:
            source_path.symlink_to(requested_path)
        return preview_response_for_path(source_path, source_id)
    except Exception as exc:
        source_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"Could not load server GeoTIFF: {exc}",
        )


@router.post("/crop")
async def crop_geotiff(
    source_id: str = Form(...),
    intersection_id: str = Form(...),
    x_min: int = Form(...),
    y_min: int = Form(...),
    x_max: int = Form(...),
    y_max: int = Form(...),
    output_filename: str = Form("cropped.tif"),
):
    validate_source_id(source_id)

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        intersection_id,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid intersection ID",
        )

    if x_max <= x_min or y_max <= y_min:
        raise HTTPException(
            status_code=400,
            detail="Invalid crop rectangle",
        )

    output_filename = validate_tiff_filename(
        output_filename
    )

    source_path = source_path_for_id(source_id)

    output_directory = (
        ORTHO_DIR
        / f"intersection_{intersection_id}"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_directory / output_filename
    temporary_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")

    try:
        with rasterio.open(source_path) as source:
            if (
                x_min < 0
                or y_min < 0
                or x_max > source.width
                or y_max > source.height
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Crop rectangle exceeds source dimensions: "
                        f"{source.width} x {source.height}"
                    ),
                )

            window = rasterio.windows.Window(
                col_off=x_min,
                row_off=y_min,
                width=x_max - x_min,
                height=y_max - y_min,
            )

            data = source.read(window=window)
            transform = source.window_transform(window)

            metadata = source.meta.copy()
            metadata.update(
                {
                    "width": x_max - x_min,
                    "height": y_max - y_min,
                    "transform": transform,
                }
            )

            with rasterio.open(
                temporary_path,
                "w",
                **metadata,
            ) as destination:
                destination.write(data)

        os.replace(temporary_path, output_path)
        result = {
            "status": "success",
            "message": "GeoTIFF crop saved successfully",
            "source_id": source_id,
            "intersection_id": intersection_id,
            "filename": output_filename,
            "path": str(output_path),
            "download_url": (
                "/api/geotiff/download/"
                f"intersection_{intersection_id}/"
                f"{output_filename}"
            ),
            "width": x_max - x_min,
            "height": y_max - y_min,
            "crs": str(source.crs or ""),
        }

        return result

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not crop GeoTIFF: {exc}",
        )
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


@router.get("/files")
async def list_geotiff_files():
    files = []

    for path in sorted(
        ORTHO_DIR.rglob("*")
    ):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".tif",
            ".tiff",
        }:
            continue

        relative_path = path.relative_to(
            ORTHO_DIR
        ).as_posix()

        files.append(
            {
                "filename": path.name,
                "relative_path": relative_path,
                "download_url": (
                    "/api/geotiff/download/"
                    f"{relative_path}"
                ),
                "metadata_url": (
                    "/api/geotiff/metadata/"
                    f"{relative_path}"
                ),
                "size_bytes": path.stat().st_size,
                "modified_at": int(path.stat().st_mtime),
            }
        )

    return sorted(
        files,
        key=lambda item: item["modified_at"],
        reverse=True,
    )


@router.get("/download/{file_path:path}")
async def download_geotiff_file(
    file_path: str,
):
    requested_path = (
        ORTHO_DIR / file_path
    ).resolve()

    try:
        requested_path.relative_to(
            ORTHO_DIR.resolve()
        )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid GeoTIFF path",
        )

    if not requested_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="GeoTIFF file not found",
        )

    if requested_path.suffix.lower() not in {
        ".tif",
        ".tiff",
    }:
        raise HTTPException(
            status_code=400,
            detail="Only GeoTIFF files can be downloaded",
        )

    return FileResponse(
        path=str(requested_path),
        filename=requested_path.name,
        media_type="image/tiff",
        headers={
            "Content-Disposition": (
                f'attachment; filename="'
                f'{requested_path.name}"'
            ),
        },
    )


@router.get("/metadata/{file_path:path}")
async def get_geotiff_metadata(
    file_path: str,
):
    requested_path = (
        ORTHO_DIR / file_path
    ).resolve()

    try:
        requested_path.relative_to(
            ORTHO_DIR.resolve()
        )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid GeoTIFF path",
        )

    if not requested_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="GeoTIFF file not found",
        )

    try:
        with rasterio.open(requested_path) as dataset:
            return {
                "filename": requested_path.name,
                "relative_path": str(
                    requested_path.relative_to(
                        ORTHO_DIR.resolve()
                    )
                ),
                "width": int(dataset.width),
                "height": int(dataset.height),
                "bands": int(dataset.count),
                "dtypes": list(dataset.dtypes),
                "crs": str(dataset.crs or ""),
                "bounds": {
                    "left": dataset.bounds.left,
                    "bottom": dataset.bounds.bottom,
                    "right": dataset.bounds.right,
                    "top": dataset.bounds.top,
                },
                "transform": list(dataset.transform),
                "transform_m": (
                    [float(value) * float(dataset.crs.linear_units_factor[1])
                     for value in list(dataset.transform)[:6]]
                    if dataset.crs and dataset.crs.is_projected else None
                ),
            }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not read GeoTIFF metadata: "
                f"{exc}"
            ),
        )
