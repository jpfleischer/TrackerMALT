from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional

from .chio import ClickHouseHTTP, ch_query_json_each_row
from services.geometry_validation import divider_side_sign, geometry_input_snapshot


@dataclass
class Geometry:
    intersection_id: str
    approach_id: str
    stopbar_center: Tuple[float, float]   # meters
    braking_window_m: float               # meters
    divider_p1: Tuple[float, float]       # meters
    divider_p2: Tuple[float, float]       # meters
    crs: Optional[str] = None


def side_of_divider(p: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    x, y = p
    x1, y1 = p1
    x2, y2 = p2
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def fetch_geometry(
    ch: ClickHouseHTTP,
    intersection_id: str,
    approach_id: str,
    default_window_m: float = 80.0,
) -> Geometry:
    isect_sql = intersection_id.replace("'", "\\'")
    appr_sql = approach_id.replace("'", "\\'")
    db = ch.db

    # The website stores normalized meter coordinates directly. Prefer this
    # current schema over the legacy stopbar_metadata representation.
    sql = f"""
    SELECT
        intersection_id,
        approach_id,
        stopbar_points_m,
        divider_points_m,
        crs
    FROM {db}.geometry_metadata
    WHERE intersection_id = '{isect_sql}'
      AND approach_id = '{appr_sql}'
    ORDER BY created_at DESC
    LIMIT 1
    FORMAT JSONEachRow
    """

    rows = ch_query_json_each_row(ch, sql)
    if not rows:
        raise RuntimeError(f"No geometry for intersection={intersection_id!r}, approach={approach_id!r}")
    return geometry_from_row(rows[0], default_window_m)


def geometry_from_row(row, default_window_m=80.0) -> Geometry:
    """Use the same meter coordinates for calculation and input comparison."""
    inputs = geometry_input_snapshot(row["stopbar_points_m"], row["divider_points_m"], row.get("crs"))
    return Geometry(
        intersection_id=str(row["intersection_id"]), approach_id=str(row["approach_id"]),
        stopbar_center=tuple(inputs["stopbar_center"]), braking_window_m=default_window_m,
        divider_p1=tuple(inputs["divider_p1"]), divider_p2=tuple(inputs["divider_p2"]), crs=inputs["crs"],
    )


def geometry_snapshot(geom: Geometry) -> dict:
    # Configuration-only window size is recorded in braking provenance; these
    # are the persistent geometry inputs that a later save can change.
    return {"stopbar_center": list(geom.stopbar_center),
            "divider_p1": list(geom.divider_p1),
            "divider_p2": list(geom.divider_p2), "crs": geom.crs}


def approach_side_sign(geom: Geometry) -> float:
    """Select the side containing the stop bar, independent of drawing order."""
    return divider_side_sign(geom.stopbar_center, geom.divider_p1, geom.divider_p2)
