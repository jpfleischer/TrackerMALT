#!/usr/bin/env python3
"""
homography_store.py — store/load 3x3 homography matrices in ClickHouse.

Lives under roadpairer/, so it's decoupled from braking/.
"""

from __future__ import annotations

import json
import hashlib
import math
from typing import Optional

import numpy as np

from clickhouse_client import ClickHouseHTTP


def project_camera_point(H, *, cam_x, cam_y, frame_width, frame_height,
                         transform, unit_scale=1.0):
    """Project a footpoint onto the ground plane, including outside a map crop.

    A raster crop changes pixel coordinates, not the extent of the calibrated
    ground plane. Braking's geometry and motion checks select relevant points.
    """
    if min(frame_width, frame_height) <= 0:
        raise ValueError("Valid source frame dimensions are required")
    x, y = cam_x * 1280.0 / frame_width, cam_y * 720.0 / frame_height
    denominator = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if denominator == 0:
        return None
    px = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / denominator
    py = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / denominator
    mx, my = transform * (px, py)
    values = (float(px), float(py), float(mx * unit_scale), float(my * unit_scale))
    return values if all(math.isfinite(value) for value in values) else None


def ensure_homography_schema(ch: ClickHouseHTTP) -> None:
    """
    Create a small table for homographies if it doesn't exist.

    Columns:
      - intersection_id, approach_id, tag: logical key
      - h_values: Array(Float64), length 9 (row-major 3x3)
      - note: free-form description
      - created_at: provides version history
    """
    db = ch.db
    sql = f"""
    CREATE TABLE IF NOT EXISTS {db}.homography_metadata
    (
        intersection_id String,
        approach_id     String,
        tag             String,
        h_values        Array(Float64),
        note            String,
        created_at      DateTime DEFAULT now()
    )
    ENGINE = MergeTree
    ORDER BY (intersection_id, approach_id, tag, created_at)
    """
    ch._post_sql(sql, use_db=False)


def save_homography_to_clickhouse(
    ch: ClickHouseHTTP,
    intersection_id: str,
    approach_id: str,
    tag: str,
    H: np.ndarray,
    note: str = "",
) -> None:
    """
    Save a 3x3 homography as one row in homography_metadata.

    - If a row already exists for (intersection_id, approach_id, tag),
      it is deleted before inserting the new one (logical overwrite).
    """
    ensure_homography_schema(ch)

    H = np.asarray(H, dtype=float)
    if H.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography, got {H.shape}")

    flat = H.reshape(-1)
    vals = ",".join(str(float(x)) for x in flat)

    # naive escaping: keep consistent with existing code
    isect_sql = intersection_id.replace("'", "\\'")
    appr_sql = approach_id.replace("'", "\\'")
    tag_sql  = tag.replace("'", "\\'")
    note_sql = note.replace("'", "\\'")

    db = ch.db

    # 1) Delete any existing row for this logical key
    delete_sql = f"""
    ALTER TABLE {db}.homography_metadata
    DELETE WHERE
        intersection_id = '{isect_sql}' AND
        approach_id     = '{appr_sql}' AND
        tag             = '{tag_sql}'
    """
    ch._post_sql(delete_sql, use_db=False)

    # 2) Insert the new homography row
    insert_sql = f"""
    INSERT INTO {db}.homography_metadata
        (intersection_id, approach_id, tag, h_values, note)
    VALUES
        ('{isect_sql}', '{appr_sql}', '{tag_sql}', [{vals}], '{note_sql}')
    """
    ch._post_sql(insert_sql, use_db=False)


def load_latest_homography_from_clickhouse(
    ch: ClickHouseHTTP,
    intersection_id: str,
    approach_id: str,
    tag: str = "cam_to_map",
) -> Optional[np.ndarray]:
    """
    Load the most recent 3x3 H for a given (intersection, approach, tag).

    Returns:
      - 3x3 np.ndarray if found
      - None if not found
    """
    ensure_homography_schema(ch)

    isect_sql = intersection_id.replace("'", "\\'")
    appr_sql = approach_id.replace("'", "\\'")
    tag_sql = tag.replace("'", "\\'")

    db = ch.db
    sql = f"""
    SELECT h_values
    FROM {db}.homography_metadata
    WHERE intersection_id = '{isect_sql}'
      AND approach_id     = '{appr_sql}'
      AND tag             = '{tag_sql}'
    ORDER BY created_at DESC
    LIMIT 1
    FORMAT JSONEachRow
    """
    resp = ch._post_sql(sql, use_db=False)
    text = resp.text.strip()
    if not text:
        return None

    row = json.loads(text.splitlines()[0])
    arr = np.array(row["h_values"], dtype=float)
    if arr.size != 9:
        raise ValueError(f"Expected 9 elements for 3x3 H, got {arr.size}")
    return arr.reshape(3, 3)


def mapping_version(*, H, tag, approach_id, frame_width, frame_height,
                    ortho_width, ortho_height, transform, unit_scale, crs):
    """Version the actual mapping inputs, including crop/scale and camera space."""
    inputs = {"h_values": np.asarray(H, dtype=float).reshape(-1).tolist(),
              "projection": "unclipped_ground_plane_v1",
              "tag": tag, "approach_id": approach_id,
              "frame_size": [frame_width, frame_height],
              "ortho_size": [ortho_width, ortho_height],
              "transform": list(transform)[:6], "unit_scale": unit_scale, "crs": crs}
    inputs["fingerprint"] = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return inputs


def synchronize_trajectories(ch, *, previous_version, version, video, intersection_id, H, transform):
    """Remap legacy or stale observations; leave a matching mapping untouched."""
    if previous_version and previous_version.get("fingerprint") == version["fingerprint"]:
        return False
    return repair_unmapped_trajectories(
        ch, video=video, intersection_id=intersection_id, H=H,
        frame_width=version["frame_size"][0], frame_height=version["frame_size"][1],
        ortho_width=version["ortho_size"][0], ortho_height=version["ortho_size"][1],
        transform=transform, unit_scale=version["unit_scale"], overwrite=True,
    )


def repair_unmapped_trajectories(ch, *, video, intersection_id, H, frame_width,
                                frame_height, ortho_width, ortho_height, transform,
                                unit_scale=1.0, overwrite=False):
    """Recover or deliberately recalibrate map coordinates from camera footpoints.

    Preserve mapped trajectories unless overwrite=True. Scope the mutation to
    one video's intersection; camera coordinates, identities, and timing stay intact.
    """
    params = {"video": video, "intersection_id": int(intersection_id)}
    where = "video = {video:String} AND intersection_id = {intersection_id:UInt8}"
    response = ch._post_sql(
        f"SELECT count(), countIf(map_m_x != 0 OR map_m_y != 0) FROM {ch.db}.raw WHERE {where}",
        use_db=False, params=params,
    )
    count, mapped = map(int, response.text.strip().split())
    if not count or (mapped and not overwrite):
        return False
    H = np.asarray(H, dtype=float)
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.slogdet(H)[0] == 0:
        raise ValueError("A valid calibration is required to repair trajectories")
    if min(frame_width, frame_height, ortho_width, ortho_height) <= 0:
        raise ValueError("Valid video and orthophoto dimensions are required")
    x, y = f"(cam_x * {1280.0 / frame_width!r})", f"(cam_y * {720.0 / frame_height!r})"
    row = lambda i: f"({float(H[i, 0])!r} * {x} + {float(H[i, 1])!r} * {y} + {float(H[i, 2])!r})"
    denominator = f"nullIf({row(2)}, 0)"
    px, py = f"({row(0)} / {denominator})", f"({row(1)} / {denominator})"
    mx = f"(({transform.a!r} * {px} + {transform.b!r} * {py} + {transform.c!r}) * {unit_scale!r})"
    my = f"(({transform.d!r} * {px} + {transform.e!r} * {py} + {transform.f!r}) * {unit_scale!r})"
    valid = f"isFinite({px}) AND isFinite({py}) AND isFinite({mx}) AND isFinite({my})"
    assignments = ", ".join(f"{column} = if({valid}, round({value}, 3), 0)"
                            for column, value in [("map_px_x", px), ("map_px_y", py), ("map_m_x", mx), ("map_m_y", my)])
    ch._post_sql(f"ALTER TABLE {ch.db}.raw UPDATE {assignments} WHERE {where} SETTINGS mutations_sync = 1",
                 use_db=False, params=params, timeout=180)
    return True
