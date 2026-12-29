"""Worker-facing entry point for the established braking detector."""

from __future__ import annotations

import logging
import math
import os
import json
import time

from services.braking_settings import DEFAULT_ACCEL_G, validate_settings

from .config import G_STD, DetectorConfig, EdgeVetoConfig, SegmentSplitterConfig
from .detect import compute_braking_for_track
from .geometry import fetch_geometry, approach_side_sign
from .track import fetch_tracks
from .snapshot import event_snapshot, attach_event_boxes
from .writeback import ensure_braking_events_schema, replace_braking_events


LOG = logging.getLogger("braking")


def _float(name: str, default: float, *, positive: bool = False) -> float:
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _int(name: str, default: int, *, minimum: int = 0) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return value == "true"


def detect_and_store(
    ch,
    *,
    video: str,
    intersection_id: str,
    approach_id: str,
    fps: float = 15.0,
    frame_width: int = 1280,
    frame_height: int = 720,
    settings=None,
    should_cancel=None,
    on_geometry=None,
    motion_quality=None,
    feature_measurements=None,
    box_evidence=None,
    position_provenance=None,
) -> int:
    """Detect and idempotently store events for one completed video."""
    started = time.perf_counter()
    events = detect(
        ch,
        video=video,
        intersection_id=intersection_id,
        approach_id=approach_id,
        fps=fps,
        frame_width=frame_width,
        frame_height=frame_height,
        settings=settings,
        should_cancel=should_cancel,
        on_geometry=on_geometry,
        motion_quality=motion_quality,
        feature_measurements=feature_measurements,
        box_evidence=box_evidence,
        position_provenance=position_provenance,
    )
    detected = time.perf_counter()
    ensure_braking_events_schema(ch)
    replace_braking_events(ch, events, intersection_id=intersection_id,
                           approach_id=approach_id, video=video, should_cancel=should_cancel)
    LOG.info("Braking stages video=%s detection_seconds=%.3f publication_seconds=%.3f events=%d",
             video, detected - started, time.perf_counter() - detected, len(events))
    return len(events)


def detect(
    ch,
    *,
    video: str,
    intersection_id: str,
    approach_id: str,
    fps: float = 15.0,
    frame_width: int = 1280,
    frame_height: int = 720,
    settings=None,
    should_cancel=None,
    on_geometry=None,
    motion_quality=None,
    feature_measurements=None,
    box_evidence=None,
    position_provenance=None,
):
    """Run the established detector without modifying ClickHouse."""
    # Validate before calculation/writeback, including legacy jobs and defaults.
    # Read environment fallbacks as strings so unused defaults cannot override
    # or invalidate explicit per-job thresholds.
    settings = settings or {}
    settings = validate_settings(
        settings.get("accel_g", os.getenv("BRAKING_ACCEL_TRIGGER_G", str(DEFAULT_ACCEL_G))),
        settings.get("speed_drop", os.getenv("BRAKING_MIN_DELTA_V", "0.6")),
    )
    # Validate every effective calculation input before any reads or writes.
    # NaN comparisons can silently bypass guards; a misspelled boolean must
    # never turn off the required stop check.
    try:
        fps = float(fps)
        dimensions = [float(frame_width), float(frame_height)]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Valid recording FPS and frame dimensions are required") from None
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Recording FPS must be finite and positive")
    if any(not math.isfinite(value) or value <= 0 or not value.is_integer() for value in dimensions):
        raise ValueError("Frame dimensions must be positive integers")
    frame_width, frame_height = map(int, dimensions)
    det_cfg = DetectorConfig(
        require_stop=_bool("BRAKING_REQUIRE_STOP", True),
        max_event_distance_m=_float("BRAKING_MAX_EVENT_DISTANCE_M", 20.0, positive=True),
        smoothing_window=_int("BRAKING_SMOOTH", 3, minimum=1),
        multiscale=_bool("BRAKING_MULTISCALE", False),
        min_duration=_float("BRAKING_MIN_DURATION", 0.1),
        fps=fps,
        min_event_frames=_int("BRAKING_MIN_EVENT_FRAMES", 4, minimum=1),
    )
    edge_cfg = EdgeVetoConfig(
        frame_w=int(frame_width),
        frame_h=int(frame_height),
        edge_margin_px=_int("BRAKING_EDGE_MARGIN_PX", 40),
        edge_tail_frames=_int("BRAKING_EDGE_TAIL_FRAMES", 8, minimum=1),
        min_post_event_frames=_int("BRAKING_MIN_POST_EVENT_FRAMES", 15, minimum=1),
        edge_tail_edge_frac=_float("BRAKING_EDGE_TAIL_FRAC", 0.6),
    )
    if 2 * edge_cfg.edge_margin_px + 1 >= min(frame_width, frame_height):
        raise ValueError("BRAKING_EDGE_MARGIN_PX leaves no visible frame interior")
    if edge_cfg.edge_tail_edge_frac > 1:
        raise ValueError("BRAKING_EDGE_TAIL_FRAC must be between zero and one")
    window_m = _float("BRAKING_WINDOW_M", 80.0, positive=True)
    min_entry_speed = _float("BRAKING_MIN_ENTRY_SPEED", 0.5)
    mild_thresh = _float("BRAKING_MILD_G", 0.15, positive=True) * G_STD
    moderate_thresh = _float("BRAKING_MODERATE_G", 0.25, positive=True) * G_STD
    severe_thresh = _float("BRAKING_SEVERE_G", 0.40, positive=True) * G_STD
    if (not all(math.isfinite(value) for value in (mild_thresh, moderate_thresh, severe_thresh)) or
            not mild_thresh <= moderate_thresh <= severe_thresh):
        raise ValueError("Braking severity thresholds must be finite and ordered mild <= moderate <= severe")
    side = os.getenv("BRAKING_DIVIDER_SIDE", "auto").strip().lower()
    if side not in {"auto", "negative", "positive"}:
        raise ValueError("BRAKING_DIVIDER_SIDE must be auto, negative, or positive")
    geometry_started = time.perf_counter()
    geom = fetch_geometry(
        ch,
        intersection_id,
        approach_id,
        default_window_m=window_m,
    )
    if geom.crs:
        from rasterio.crs import CRS
        response = ch._post_sql(f"""SELECT ortho_crs FROM {ch.db}.intersections
            WHERE intersection_id = {{intersection:String}} AND approach_id = {{approach:String}}
            ORDER BY created_at DESC LIMIT 1 FORMAT JSONEachRow""",
            params={"intersection": str(intersection_id), "approach": approach_id})
        registered = json.loads(response.text.splitlines()[0]) if response.text.strip() else None
        if (not registered or not CRS.from_user_input(geom.crs).is_projected or
                CRS.from_user_input(registered["ortho_crs"]) != CRS.from_user_input(geom.crs)):
            raise RuntimeError("Geometry and the registered map use different coordinate systems; review Geometry and calibration.")
    if on_geometry is not None:
        on_geometry(geom)
    tracks_started = time.perf_counter()
    tracks = fetch_tracks(ch, video_filter=video, intersection_id=int(intersection_id))
    detector_started = time.perf_counter()
    if not tracks:
        raise RuntimeError(
            "Braking analysis could not run: no mapped trajectories are stored for this video. "
            "Check the recording time, tracking results, and calibration."
        )
    stopbar_side = approach_side_sign(geom)
    side_sign = stopbar_side if side == "auto" else (-1.0 if side == "negative" else 1.0)
    if side_sign != stopbar_side:
        raise RuntimeError("Configured divider side excludes the stop bar; use auto or correct Geometry.")
    events = []
    for (track_video, track_id), samples in tracks.items():
        if should_cancel:
            should_cancel()
        runs = [(samples, False)]
        if feature_measurements and track_id in feature_measurements:
            from feature_tracking.evidence import measurement_runs
            runs = measurement_runs(samples, feature_measurements[track_id])
        for run, corrected in runs:
            run_events = compute_braking_for_track(
                geom=geom,
                video=track_video,
                track_id=track_id,
                samples=run,
                unreliable_intervals=None if corrected else (motion_quality or {}).get(track_id),
                min_entry_speed=min_entry_speed,
                min_delta_v=settings["speed_drop"],
                accel_trigger=settings["accel_g"] * G_STD,
                mild_thresh=mild_thresh,
                moderate_thresh=moderate_thresh,
                severe_thresh=severe_thresh,
                side_sign=side_sign,
                det_cfg=det_cfg,
                seg_cfg=SegmentSplitterConfig(),
                edge_cfg=edge_cfg,
            )
            for event in run_events:
                event.trajectory_snapshot = event_snapshot(
                    event, run, corrected=corrected, fps=fps,
                    frame_width=frame_width, frame_height=frame_height,
                    provenance=position_provenance,
                )
            events.extend(run_events)

    if box_evidence and events:
        attach_event_boxes(
            events, box_evidence, video=video, intersection_id=intersection_id,
            fps=fps, frame_width=frame_width, frame_height=frame_height,
        )

    LOG.info("Braking inputs video=%s geometry_seconds=%.3f fetch_parse_seconds=%.3f detector_seconds=%.3f tracks=%d observations=%d",
             video, tracks_started - geometry_started, detector_started - tracks_started,
             time.perf_counter() - detector_started, len(tracks), sum(map(len, tracks.values())))
    return events
