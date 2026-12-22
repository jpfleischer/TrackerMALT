"""Bind a camera-to-map matrix to the GeoTIFF pixel grid it was calibrated on."""
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np
from rasterio.crs import CRS


def ortho_grid(dataset):
    if not dataset.crs or not dataset.crs.is_projected:
        raise ValueError("Calibration requires a projected GeoTIFF with linear units")
    return {"size": [dataset.width, dataset.height],
            "transform": list(dataset.transform)[:6], "crs": str(dataset.crs),
            "unit_scale": float(dataset.crs.linear_units_factor[1])}


def matching_grid(a, b):
    try:
        return (a["size"] == b["size"] and
                CRS.from_user_input(a["crs"]) == CRS.from_user_input(b["crs"]) and
                len(a["transform"]) == len(b["transform"]) == 6 and
                all(math.isclose(x, y, rel_tol=0, abs_tol=1e-9)
                    for x, y in zip(a["transform"], b["transform"])) and
                math.isclose(a["unit_scale"], b["unit_scale"], rel_tol=1e-12))
    except (KeyError, TypeError, ValueError):
        return False


def binding_path(root, intersection, approach, tag, H):
    # Logical keys become a hash, so identifiers cannot escape the storage root.
    matrix = np.asarray(H, dtype=float).reshape(9).copy()
    matrix[matrix == 0] = 0.  # ClickHouse can serialize negative zero as zero.
    key = [str(intersection), str(approach), str(tag), matrix.tolist()]
    digest = hashlib.sha256(json.dumps(key, allow_nan=False).encode()).hexdigest()
    return Path(root) / "grid_bindings" / (digest + ".json")


def save_binding(root, intersection, approach, tag, H, grid, *, origin="calibration save"):
    path = binding_path(root, intersection, approach, tag, H)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps({"intersection_id": str(intersection),
            "approach_id": str(approach), "tag": tag, "grid": grid, "origin": origin}))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def require_binding(root, intersection, approach, tag, H, grid):
    try:
        matrix = np.asarray(H, dtype=float).reshape(3, 3)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("Calibration must contain a finite, invertible 3x3 matrix") from exc
    if not np.isfinite(matrix).all() or np.linalg.slogdet(matrix)[0] == 0:
        raise RuntimeError("Calibration must contain a finite, invertible 3x3 matrix")
    try:
        saved = json.loads(binding_path(root, intersection, approach, tag, H).read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("Calibration has no saved map grid; review and save calibration before processing.") from exc
    if not matching_grid(saved.get("grid", {}), grid):
        raise RuntimeError("The registered map grid changed since calibration. Recalibrate this approach before processing; existing results were preserved.")
