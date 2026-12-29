"""Compact, event-scoped copies of the measurements supplied to braking detection."""

import json
import math


CONTEXT_SECONDS = 3.0


def event_snapshot(event, run, *, corrected, fps, frame_width, frame_height, provenance=None):
    """Capture observed positions only; never interpolate across a missing frame."""
    points = []
    lower = event.t_start - CONTEXT_SECONDS
    upper = event.t_end + CONTEXT_SECONDS
    for sample in run:
        if sample.secs < lower or sample.secs > upper or sample.frame is None:
            continue
        values = (sample.secs, sample.x_m, sample.y_m)
        if not all(math.isfinite(float(value)) for value in values):
            continue
        camera = (sample.cam_x, sample.cam_y)
        if any(value is not None and not math.isfinite(float(value)) for value in camera):
            continue
        points.append([
            int(sample.frame), float(sample.secs),
            None if camera[0] is None else float(camera[0]),
            None if camera[1] is None else float(camera[1]),
            float(sample.x_m), float(sample.y_m),
        ])
    if not points:
        return ""
    meta = dict(provenance or {})
    if not corrected:
        meta.pop("evidence_sha256", None)
        meta.pop("feature_algorithm", None)
    return json.dumps({
        "schema": 1,
        "source": "cotracker3" if corrected else "box",
        "fps": float(fps),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "provenance": meta,
        "points": points,
    }, separators=(",", ":"), allow_nan=False)


def attach_event_boxes(events, reference, *, video, intersection_id, fps, frame_width, frame_height):
    """Add exact-frame boxes to saved events without changing braking positions."""
    from .boxes import load_event_boxes

    snapshots = [(event, json.loads(event.trajectory_snapshot))
                 for event in events if event.trajectory_snapshot]
    wanted = {(int(event.track_id), int(point[0]))
              for event, snapshot in snapshots for point in snapshot["points"]}
    boxes = load_event_boxes(
        reference, video=video, intersection_id=intersection_id, fps=fps,
        frame_width=frame_width, frame_height=frame_height, wanted=wanted,
    )
    for event, snapshot in snapshots:
        snapshot["boxes"] = [
            [point[0], *boxes[(int(event.track_id), int(point[0]))]]
            for point in snapshot["points"]
            if (int(event.track_id), int(point[0])) in boxes
        ]
        snapshot["provenance"]["box_evidence_sha256"] = reference["sha256"]
        snapshot["provenance"]["box_job_attempt"] = reference.get("job_attempt")
        event.trajectory_snapshot = json.dumps(snapshot, separators=(",", ":"), allow_nan=False)
