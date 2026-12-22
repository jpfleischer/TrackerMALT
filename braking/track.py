from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import json
import math
import numpy as np

from .chio import ClickHouseHTTP


@dataclass
class Sample:
    secs: float
    x_m: float
    y_m: float
    cls: str
    frame: Optional[int] = None
    cam_x: Optional[float] = None
    cam_y: Optional[float] = None
    ts: Optional[np.datetime64] = None


def _safe_float(v) -> Optional[float]:
    try:
        if v is None:
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def fetch_tracks(
    ch: ClickHouseHTTP,
    video_filter: Optional[str] = None,
    intersection_id: Optional[int] = None,
) -> Dict[Tuple[str, int], List[Sample]]:
    # Base WHERE: must have valid map coords
    where_clauses = ["(map_m_x != 0 OR map_m_y != 0)"]

    if video_filter:
        safe_video = video_filter.replace("'", "\\'")
        where_clauses.append(f"video = '{safe_video}'")

    if intersection_id is not None:
        # intersection_id is UInt8 in the table, so safe to cast to int
        safe_isect = int(intersection_id)
        where_clauses.append(f"intersection_id = {safe_isect}")

    where_sql = "WHERE " + " AND ".join(where_clauses)

    db = ch.db
    sql = f"""
    SELECT
        video,
        frame,
        secs,
        timestamp,
        track_id,
        class,
        cam_x,
        cam_y,
        map_m_x,
        map_m_y
    FROM {db}.raw
    {where_sql}
    ORDER BY video, track_id, frame
    FORMAT JSONCompactEachRow
    """
    response = ch._post_sql(sql, use_db=True)
    tracks: Dict[Tuple[str, int], List[Sample]] = defaultdict(list)
    # Compact rows avoid repeated column names and an intermediate list of
    # dictionaries. Keep the SELECT order explicit and preserve every sample.
    for line in response.iter_lines(chunk_size=65536):
        if not line.strip():
            continue
        video, frame, secs, timestamp, track_id, cls, cam_x, cam_y, x_m, y_m = json.loads(line)
        ts = None
        if timestamp is not None:
            try:
                ts = np.datetime64(str(timestamp).replace(" ", "T"))
            except Exception:
                ts = None
        key = (str(video), int(track_id))
        tracks[key].append(Sample(
            secs=float(secs), x_m=float(x_m), y_m=float(y_m), cls=str(cls),
            frame=int(frame) if frame is not None else None,
            cam_x=_safe_float(cam_x), cam_y=_safe_float(cam_y), ts=ts,
        ))

    return tracks
