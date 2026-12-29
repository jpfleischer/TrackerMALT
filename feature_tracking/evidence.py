"""Job-scoped, calibrated position evidence; original tracking rows stay intact."""

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .metric import project

SCHEMA = 1
ALGORITHM = "cotracker3_calibrated_feature_transfer_v1"


def write_evidence(path, spans, *, video, intersection_id, fps, calibration):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for windows in spans.values():
        for window in windows:
            positions = np.asarray(
                [p if p is not None else [np.nan, np.nan] for p in window["positions"]]
            )
            road = project(positions, calibration)
            window["positions"] = [
                [*p, *q] if np.isfinite(q).all() else None
                for p, q in zip(positions.tolist(), road.tolist())
            ]
    data = {
        "schema": SCHEMA,
        "algorithm": ALGORITHM,
        "video": video,
        "intersection_id": str(intersection_id),
        "fps": fps,
        "calibration": calibration["fingerprint"],
        "frame_size": calibration["frame_size"],
        "spans": spans,
    }
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    # Publish only after all measurements for the recording have completed.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".feature-", delete=False
    ) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "algorithm": ALGORITHM,
        "calibration": calibration["fingerprint"],
        "windows": sum(map(len, spans.values())),
        "positions": sum(w["coverage"] for windows in spans.values() for w in windows),
    }


def load_evidence(reference, *, video, intersection_id, fps, calibration):
    """A calibration change invalidates metric agreement; legacy raw replay remains usable."""
    if reference.get("calibration") != calibration["fingerprint"]:
        return None
    encoded = Path(reference["path"]).read_bytes()
    if hashlib.sha256(encoded).hexdigest() != reference["sha256"]:
        raise ValueError("Feature measurement evidence has changed since tracking")
    data = json.loads(encoded)
    expected = (
        SCHEMA,
        ALGORITHM,
        video,
        str(intersection_id),
        fps,
        calibration["fingerprint"],
        calibration["frame_size"],
    )
    actual = tuple(
        data[k]
        for k in (
            "schema",
            "algorithm",
            "video",
            "intersection_id",
            "fps",
            "calibration",
            "frame_size",
        )
    )
    if actual != expected:
        raise ValueError(
            "Feature measurement evidence does not match this recording and calibration"
        )
    spans = {}
    for tid, windows in data["spans"].items():
        last = -1
        for window in windows:
            start, end = window["first"], window["last"]
            n = end - start + 1
            if (
                start <= last
                or n < 1
                or len(window["positions"]) != n
                or len(window["raw_points"]) != n
            ):
                raise ValueError("Invalid feature measurement window")
            last = end
            for point in window["positions"]:
                if point is not None and (
                    len(point) != 4 or not all(math.isfinite(v) for v in point)
                ):
                    raise ValueError("Invalid calibrated feature position")
            for point in window["raw_points"]:
                if len(point) != 2 or not all(math.isfinite(v) for v in point):
                    raise ValueError("Invalid original tracking position")
        spans[int(tid)] = windows
    return spans


def measurement_runs(samples, windows):
    """Split at measurement changes and missing feature observations.

    A corrected position is used only for the exact original detection that
    supplied it. Raw positions outside the supported windows retain the existing
    detector's time-gap behavior. No synthetic displacement crosses a seam.
    """
    if not windows:
        return [(samples, False)]
    runs = []
    current = []
    current_mode = None
    prior_frame = None
    window_index = 0
    for sample in samples:
        frame = sample.frame
        while (
            window_index < len(windows)
            and frame is not None
            and frame > windows[window_index]["last"]
        ):
            window_index += 1
        window = windows[window_index] if window_index < len(windows) else None
        mode = None
        position = sample
        if (
            window is not None
            and frame is not None
            and window["first"] <= frame <= window["last"]
        ):
            offset = frame - window["first"]
            raw = window["raw_points"][offset]
            if (
                sample.cam_x is None
                or sample.cam_y is None
                or max(abs(sample.cam_x - raw[0]), abs(sample.cam_y - raw[1])) > 0.002
            ):
                raise ValueError(
                    "Feature measurement evidence does not match the stored tracking observation"
                )
            mode = window_index
            value = window["positions"][offset]
            position = (
                None
                if value is None
                else replace(
                    sample, cam_x=value[0], cam_y=value[1], x_m=value[2], y_m=value[3]
                )
            )
        if current and (
            mode != current_mode
            or position is None
            or (mode is not None and frame != prior_frame + 1)
        ):
            runs.append((current, current_mode is not None))
            current = []
        if position is not None:
            current.append(position)
        current_mode = mode
        prior_frame = frame
    if current:
        runs.append((current, current_mode is not None))
    return runs
