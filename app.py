#!/usr/bin/env python3
from __future__ import annotations
from services.calibration_profiles import calibration_tag, parse_hiv_number, H_TAG_DEFAULT, H_TAG_SHIFTED

import re
import os
import json
import uuid
import time
import logging
import math
from pathlib import Path
from typing import Optional, List, Dict, Any
import datetime as dt
from clickhouse_client import ClickHouseHTTP
import subprocess

import cv2
import pika
import numpy as np
from ultralytics import YOLO

import rasterio as rio

from homography_store import load_latest_homography_from_clickhouse, repair_unmapped_trajectories, mapping_version, synchronize_trajectories, project_camera_point

from box_smoothing import BoxSmootherEMA
from tracking_motion import MotionQualityMonitor
from services.calibration_grid import ortho_grid, require_binding
from services.processing_provenance import tracking_provenance, braking_provenance
from services.job_control import cancellation_path, job_attempt_is_active
from braking.runner import detect_and_store as detect_and_store_braking_events
from braking.geometry import geometry_snapshot
from braking.quality import jump_protection_enabled

US_SURVEY_FT_TO_M = 0.30480060960121924

LOG = logging.getLogger("ultra_pipeline")
VIDEO_BASE = Path(os.getenv("VIDEO_BASE_DIR", "/mnt/video_pipeline"))
CONTROL_DIR = Path(os.getenv("JOB_CONTROL_DIR", "/mnt/video_pipeline/job_control"))
JOBS_DB_PATH = Path(os.getenv("JOBS_DB_PATH", str(VIDEO_BASE / "state/jobs.sqlite3")))
# === BEV / Homography inputs ===
H_PATH     = os.getenv("H_PATH", "451.npy")


# Default ortho if no per-intersection override
DEFAULT_ORTHO_PATH = os.getenv("ORTHO_PATH_DEFAULT", "ortho_zoom.tif")

# Map intersection_id -> ortho filename (inside container)
# You can override via env (nice for deployment), e.g.
#   ORTHO_1=/mnt/orthos/intersection_1.tif
#   ORTHO_2=/mnt/orthos/intersection_2.tif
ORTHO_BY_INTERSECTION = {
    "1": "ortho_zoom.tif",    # Overseas/Roosevelt
    "2": "truman_zoom.tif",   # Truman intersection
}


_INTERSECTION_RE = re.compile(r"intersection_(\d+)", re.IGNORECASE)



def infer_intersection_id_from_path(video_path: Path) -> Optional[str]:
    """
    Return the numeric ID from an intersection_<id> parent directory.
    """
    for parent in video_path.parents:
        m = _INTERSECTION_RE.fullmatch(parent.name)
        if m:
            # return just the number, or parent.name if you want 'intersection_2'
            return m.group(1)
    return None


# Defaults for ClickHouse homography lookup (can override in .env)
APPROACH_DEFAULT   = os.getenv("APPROACH_ID", "toward_cam_main")
INTERSECTION_FALLBACK = os.getenv("INTERSECTION_ID_DEFAULT", "1")

#
# this is messy but we do it because the camera shifts a little
#


def select_h_path(video_key: str) -> str:
    """
    Choose which homography npy to use based on filename.
    Use the alternate homography for the shifted camera segment.
    """
    n = parse_hiv_number(video_key)
    if n is None:
        raise ValueError(f"Could not parse hiv number from video key: {video_key}")

    if 415 <= n <= 427:
        # hardcoded alternate for shifted camera segment
        LOG.info("Using shifted homography for hiv%03d", n)
        return os.getenv("H_PATH_SHIFTED", "poseB.npy")

    LOG.info("Using default homography for hiv%03d", n)
    return H_PATH


def get_video_duration_seconds(path: Path) -> float:
    """
    Return video duration in seconds using mediainfo only.

    - Runs mediainfo with a hard timeout.
    - Returns duration in seconds as float.
    - Raises RuntimeError if mediainfo is missing, times out, fails,
      or returns an invalid/zero duration.

      P.S. we use mediainfo because ffprobe sometimes returns unreliable
      or straight up wrong durations for broken containers
    """
    cmd = [
        "mediainfo",
        "--Inform=General;%Duration%",
        str(path),
    ]
    LOG.info("[ULTRA] Running mediainfo for %s", path)

    try:
        res = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=5.0,   # do NOT let this hang forever
            check=True,
        )
    except FileNotFoundError as e:
        LOG.error("[ULTRA] mediainfo not found for %s: %s", path, e)
        raise RuntimeError(f"mediainfo not found when reading duration for {path}") from e
    except subprocess.TimeoutExpired as e:
        LOG.error("[ULTRA] mediainfo timeout for %s: %s", path, e)
        raise RuntimeError(f"mediainfo timed out when reading duration for {path}") from e
    except subprocess.CalledProcessError as e:
        LOG.error(
            "[ULTRA] mediainfo failed for %s: returncode=%s stderr=%r",
            path, e.returncode, e.stderr,
        )
        raise RuntimeError(f"mediainfo failed when reading duration for {path}") from e

    out = res.stdout.strip()
    if not out:
        LOG.error("[ULTRA] mediainfo returned empty duration for %s", path)
        raise RuntimeError(f"mediainfo returned empty duration for {path}")

    try:
        ms = float(out)
    except ValueError as e:
        LOG.error("[ULTRA] mediainfo returned non-numeric duration for %s: %r", path, out)
        raise RuntimeError(f"mediainfo returned non-numeric duration for {path}") from e

    if ms <= 0:
        LOG.error("[ULTRA] mediainfo returned non-positive duration for %s: %s", path, ms)
        raise RuntimeError(f"mediainfo returned non-positive duration for {path}")

    sec = ms / 1000.0
    LOG.info("[ULTRA] mediainfo duration for %s: %.3f sec", path, sec)
    return sec


def env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    return default if v is None or v.strip() == "" else float(v)


def env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return default if v is None or v.strip() == "" else int(v)


def env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None else v


def parse_classes(s: str) -> Optional[List[int]]:
    s = (s or "").strip()
    if not s:
        return None
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def publish_log(channel: pika.adapters.blocking_connection.BlockingChannel, log_queue: str, msg: str) -> None:
    try:
        channel.basic_publish(exchange="", routing_key=log_queue, body=msg.encode("utf-8"))
    except Exception:
        LOG.exception("Failed to publish log message to queue=%s", log_queue)


def publish_job_status(channel, log_queue: str, job_id: Optional[str], status: str,
                       message: str, *, attempt, **values) -> None:
    if not job_id:
        return
    event = {
        "type": "trackermalt.job_status",
        "job_id": job_id,
        "attempt": attempt,
        "worker_id": os.getenv("HOSTNAME", "worker"),
        "status": status,
        "message": message,
        **values,
    }
    publish_log(channel, log_queue, json.dumps(event))


class JobCancelled(RuntimeError):
    pass

def is_night_window(t: dt.time) -> bool:
    """
    True if time-of-day is in [19:00:01, 23:59:59] OR [00:00:00, 06:59:59].
    """
    return (t >= dt.time(19, 0, 1)) or (t <= dt.time(6, 59, 59))

def is_daytime(t: dt.time) -> bool:
    return DAY_START <= t < DAY_END

DAY_START = dt.time(7, 0, 0)
DAY_END   = dt.time(19, 0, 1)  # exclusive upper bound

def segment_has_daytime(start: dt.datetime, duration_sec: float) -> bool:
    """
    Return True if [start, start+duration) contains any time-of-day
    in the daytime window [07:00:00, 19:00:01).
    Assumes duration < 24h (true for your clips).
    """
    end = start + dt.timedelta(seconds=duration_sec)

    def intervals_overlap(a_start: dt.datetime, a_end: dt.datetime,
                          b_start: dt.datetime, b_end: dt.datetime) -> bool:
        return max(a_start, b_start) < min(a_end, b_end)

    # Daytime window on the start date
    day1_start = start.replace(hour=DAY_START.hour,
                               minute=DAY_START.minute,
                               second=DAY_START.second,
                               microsecond=0)
    day1_end = start.replace(hour=DAY_END.hour,
                             minute=DAY_END.minute,
                             second=DAY_END.second,
                             microsecond=0)

    if intervals_overlap(start, end, day1_start, day1_end):
        return True

    # If the clip crosses midnight, also check the next day's window
    if end.date() != start.date():
        day2_start = day1_start + dt.timedelta(days=1)
        day2_end = day1_end + dt.timedelta(days=1)
        if intervals_overlap(start, end, day2_start, day2_end):
            return True

    return False

def ffmpeg_compress(
    in_path: Path,
    out_path: Path,
    crf: int = 28,
    preset: str = "veryfast",
    threads: int = 0,
    use_nvenc: bool = True,
    cq: int = 23,
    nvenc_preset: str = "p4",
    gop_frames: Optional[int] = None,
) -> None:
    """
    Compress MP4 using either NVENC or CPU.
    If NVENC fails (missing libnvidia-encode.so.1, no GPU passthrough, etc),
    automatically falls back to libx264.
    """
    destination = Path(out_path)
    out_path = destination.with_name(
        f"{destination.stem}.{uuid.uuid4().hex}.tmp{destination.suffix}"
    )

    def run_cmd(cmd: list[str]) -> None:
        try:
            subprocess.run(cmd, check=True)
            if not out_path.is_file() or out_path.stat().st_size == 0:
                raise RuntimeError("Encoder did not produce a non-empty video")
            os.replace(out_path, destination)
        finally:
            out_path.unlink(missing_ok=True)

    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(in_path)]
    if gop_frames is not None:
        if gop_frames < 1:
            raise ValueError("GOP length must be a positive frame count")
        base += ["-g", str(int(gop_frames))]

    # Try NVENC first if requested
    if use_nvenc:
        cmd_nv = base + [
            "-c:v", "hevc_nvenc",  # or h264_nvenc
            "-preset", nvenc_preset,
            "-rc", "vbr",
            "-cq", str(int(cq)),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(out_path),
        ]
        try:
            run_cmd(cmd_nv)
            return
        except subprocess.CalledProcessError as e:
            LOG.warning("NVENC encode failed; falling back to libx264. err=%s", e)

    # CPU fallback (always works if ffmpeg has libx264)
    cmd_cpu = base + [
        "-c:v", "libx264",
        "-preset", str(preset),
        "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
    ]
    if int(threads) > 0:
        cmd_cpu += ["-threads", str(int(threads))]
    cmd_cpu.append(str(out_path))

    run_cmd(cmd_cpu)


def draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    font_scale: float,
    thickness: int,
) -> None:
    """
    Small readable label with black outline.
    """
    y = max(16, y)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def source_video_metadata(video_path: Path):
    """Use the source clock and camera space; never guess a frame rate."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("Source video is unavailable; timing and dimensions cannot be verified")
        try:
            fps, width, height = (float(capture.get(prop)) for prop in
                                  (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError("Source video metadata is unreadable") from exc
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Source video frame rate is invalid; accurate timing cannot be calculated")
        if any(not math.isfinite(value) or value <= 0 or not value.is_integer() for value in (width, height)):
            raise RuntimeError("Source video frame dimensions are invalid")
        return fps, int(width), int(height)
    finally:
        capture.release()


def process_video_smoothed(
    model: YOLO,
    video_path: Path,
    out_root: Path,
    tracker_yaml: str,
    imgsz: int,
    conf: float,
    iou: float,
    classes: Optional[List[int]],
    device: str,
    smooth_alpha: float,
    smooth_stationary_px: float,
    smooth_max_size_change_stationary: float,
    font_scale: float,
    box_thickness: int,
    text_thickness: int,   # <-- ADD THIS
    draw_conf: bool = True,
    draw_class: bool = False,
    video_start_dt: Optional[dt.datetime] = None,
    on_detections=None,
    should_cancel=None,
    motion_quality_path=None,
    motion_quality_video=None,
    feature_recovery=None,
    on_progress=None,
) -> Path:

    """
    Runs Ultralytics tracking and writes an annotated MP4 with per-track smoothed boxes.
    Returns path to the output video.
    """
    if not video_path.exists():
        raise FileNotFoundError(str(video_path))

    fps, w, h = source_video_metadata(video_path)

    # Create outputs only after the source clock and dimensions pass validation.
    out_dir = out_root / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video_raw = out_dir / f"{video_path.stem}_track_smooth_raw.mp4"
    out_video = out_dir / f"{video_path.stem}_track_smooth.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_raw), fourcc, fps, (w, h))
    cancelled = False
    quality_monitor = None
    quality_output = None
    quality_complete = False
    raw_predictions = []
    capture_callbacks = None
    remove_reid_guard = None

    def capture_raw_detections(predictor):
        raw_predictions[:] = predictor.results

    try:
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter: {out_video}")

        # Experimental observation only: preserve raw coordinates and events.
        # Enable explicitly for offline review until full-recording validation.
        if motion_quality_path is not None or os.getenv("TRACK_MOTION_QUALITY_ENABLED", "0") == "1":
            quality_monitor = MotionQualityMonitor(fps)
            quality_path = Path(motion_quality_path) if motion_quality_path is not None else out_dir / f"{video_path.stem}_motion_quality_{uuid.uuid4().hex}.jsonl"
            quality_path.parent.mkdir(parents=True, exist_ok=True)
            quality_output = quality_path.open("x", encoding="utf-8")
            quality_output.write(json.dumps(dict(type="header", schema_version=1,
                experimental=True, source=str(video_path), fps=fps,
                algorithm="visible_body_translation_v2", lag_frames=quality_monitor.lag,
                video=motion_quality_video,
                frame_size=[w,h], coordinates_modified=False, events_modified=False)) + "\n")
            LOG.info("Experimental motion-quality evidence: %s", quality_path)

        smoother = BoxSmootherEMA(
            alpha=smooth_alpha,
            max_age_frames=int(fps * 10),  # keep state ~10s
            stationary_px=smooth_stationary_px,
            max_size_change_stationary=smooth_max_size_change_stationary,
        )

        # Capture the segmentation result before BoT-SORT selects/reorders
        # boxes. The verified raw masks are identical to an independent prediction.
        if feature_recovery is not None and getattr(model, "task", None) == "segment":
            capture_callbacks = model.callbacks["on_predict_postprocess_end"]
            capture_callbacks.insert(0, capture_raw_detections)
        # Stream inference frame-by-frame
        results = model.track(
            source=str(video_path),
            tracker=tracker_yaml,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=classes,
            device=device,
            persist=False,  # reset identities between videos
            stream=True,
            verbose=False,
            save=False,      # we write ourselves
            **({"retina_masks": True} if feature_recovery is not None else {}),
        )
        from trackers.reid_guard import install_reid_feature_guard
        remove_reid_guard = install_reid_feature_guard(model, LOG)

        frame_idx = 0
        last_progress = time.monotonic()
        if on_progress is not None:
            on_progress("tracking", frame_idx)
        tracking_started = time.perf_counter()
        trajectory_seconds = 0.0
        for r in results:
            if should_cancel is not None and should_cancel():
                cancelled = True
                raise JobCancelled("Cancellation requested")

            frame = r.orig_img  # BGR numpy array
            if frame is None or frame.shape != (h, w, 3):
                raise RuntimeError("Decoded tracking frame does not match the source video dimensions")

            # Tracking outputs
            if r.boxes is not None and r.boxes.id is not None and len(r.boxes) > 0:
                ids = r.boxes.id.cpu().numpy().astype(int)

                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)  # (N,4)
                xyxy_s = smoother.update_many(frame_idx, ids, xyxy)
                # Match TrackerMALT's measured frame bounds, retaining float precision.
                fh, fw = frame.shape[:2]
                valid_boxes = np.isfinite(xyxy_s).all(axis=1)
                xyxy_s[:, (0, 2)] = np.clip(xyxy_s[:, (0, 2)], 0, fw - 1)
                xyxy_s[:, (1, 3)] = np.clip(xyxy_s[:, (1, 3)], 0, fh - 1)

                confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else None
                clss = r.boxes.cls.cpu().numpy().astype(int) if r.boxes.cls is not None else None

                # Invisible/invalid boxes cannot supply a reliable ground footpoint.
                # Keep IDs, classes and confidence aligned with the surviving boxes.
                valid_boxes &= (xyxy_s[:, 2] > xyxy_s[:, 0]) & (xyxy_s[:, 3] > xyxy_s[:, 1])
                ids = ids[valid_boxes]
                xyxy_s = xyxy_s[valid_boxes]
                raw_boxes = xyxy[valid_boxes]
                if confs is not None:
                    confs = confs[valid_boxes]
                if clss is not None:
                    clss = clss[valid_boxes]

                # Measure the same box-size smoothing used for annotations. Retain
                # float precision so rounding does not manufacture motion steps.
                xyxy_i = xyxy_s.astype(np.int32, copy=True)
                xyxy_i[:, 0] = np.clip(xyxy_i[:, 0], 0, w - 1)
                xyxy_i[:, 2] = np.clip(xyxy_i[:, 2], 0, w - 1)
                xyxy_i[:, 1] = np.clip(xyxy_i[:, 1], 0, h - 1)
                xyxy_i[:, 3] = np.clip(xyxy_i[:, 3], 0, h - 1)

                if on_detections is not None:
                    try:
                        callback_started = time.perf_counter()
                        on_detections(frame_idx, fps, ids, clss, confs, xyxy_s, video_start_dt, fw, fh)
                        trajectory_seconds += time.perf_counter() - callback_started
                    except Exception:
                        LOG.exception("Trajectory storage failed")
                        raise

                if feature_recovery is not None:
                    tracked = [dict(id=int(tid), raw_box=raw_boxes[j].tolist(),
                                    footpoint=[float((box[0]+box[2])/2), float(box[3])],
                                    confidence=float(confs[j]) if confs is not None else 0.)
                               for j, (tid, box) in enumerate(zip(ids, xyxy_s))
                               if np.isfinite(raw_boxes[j]).all() and
                               np.all(raw_boxes[j, 2:] > raw_boxes[j, :2])]
                    raw = raw_predictions[0] if len(raw_predictions) == 1 else None
                    prediction = raw if raw is not None and raw.orig_img is frame else None
                    feature_recovery.observe(frame_idx, frame, tracked, prediction=prediction)

                # Run before drawing labels/boxes: annotations are not image evidence.
                if quality_monitor is not None:
                    for measurement in quality_monitor.update(frame_idx, frame, ids, xyxy_s):
                        quality_output.write(json.dumps(measurement) + "\n")

                for i, tid in enumerate(ids):
                    x1i, y1i, x2i, y2i = map(int, xyxy_i[i])


                    # clip to frame bounds
                    x1i = max(0, min(x1i, w - 1))
                    y1i = max(0, min(y1i, h - 1))
                    x2i = max(0, min(x2i, w - 1))
                    y2i = max(0, min(y2i, h - 1))

                    if x2i <= x1i or y2i <= y1i:
                        continue

                    # Dark outer edge keeps the box visible against both pale roads
                    # and dark vehicles after the preview video is compressed.
                    cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), (0, 0, 0), box_thickness + 2)
                    cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), (0, 255, 255), box_thickness)

                    parts = [f"id:{tid}"]
                    if draw_class and clss is not None:
                        parts.insert(0, f"c{int(clss[i])}")
                    if draw_conf and confs is not None:
                        parts.append(f"{float(confs[i]):.2f}")

                    label = " ".join(parts)
                    draw_label(frame, label, x1i, y1i - 5, font_scale, text_thickness)

            else:
                if feature_recovery is not None:
                    feature_recovery.observe(frame_idx, frame, [])
                if quality_monitor is not None:
                    # Preserve the source clock through missing detections.
                    quality_monitor.update(frame_idx, frame, [], [])

            writer.write(frame)
            frame_idx += 1
            if on_progress is not None and time.monotonic() - last_progress >= 5:
                on_progress("tracking", frame_idx)
                last_progress = time.monotonic()

        quality_complete = True

    finally:
        if remove_reid_guard is not None:
            remove_reid_guard()
        if capture_callbacks is not None:
            capture_callbacks.remove(capture_raw_detections)
        raw_predictions.clear()
        writer.release()
        if quality_output is not None:
            try:
                quality_output.write(json.dumps(dict(type="footer", complete=quality_complete)) + "\n")
            finally:
                quality_output.close()
        if cancelled:
            try:
                out_video_raw.unlink(missing_ok=True)
            except OSError:
                pass

    tracking_finished = time.perf_counter()
    if on_progress is not None:
        on_progress("encoding", frame_idx)
    # compress output video
    use_nvenc = os.getenv("OUT_USE_NVENC", "1") == "1"

    # CPU (libx264) settings
    out_crf = int(os.getenv("OUT_CRF", "28"))            # typical 18–30
    out_preset = os.getenv("OUT_PRESET", "veryfast")     # ultrafast..veryslow
    out_threads = int(os.getenv("OUT_THREADS", "0"))     # 0 = auto

    # GPU (NVENC) settings
    out_cq = int(os.getenv("OUT_CQ", "23"))              # typical 19–28
    out_nvenc_preset = os.getenv("OUT_NVENC_PRESET", "p4")  # p1..p7

    ffmpeg_compress(
        out_video_raw,
        out_video,
        crf=out_crf,
        preset=out_preset,
        threads=out_threads,
        use_nvenc=False,
        gop_frames=max(1, round(fps * 2)),
        cq=out_cq,
        nvenc_preset=out_nvenc_preset,
    )


    LOG.info("Video stages video=%s frames=%d tracking_annotation_write_seconds=%.3f trajectory_callback_seconds=%.3f compression_seconds=%.3f",
             video_path, frame_idx, tracking_finished - tracking_started,
             trajectory_seconds, time.perf_counter() - tracking_finished)
    # optionally delete the raw
    if os.getenv("KEEP_RAW", "0") != "1":
        try:
            out_video_raw.unlink()
        except Exception:
            pass

    return out_video


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Required env for RabbitMQ
    rbbt_usr = os.getenv("RBBT_USR")
    rbbt_psw = os.getenv("RBBT_PSW")
    rbbt_ip = os.getenv("RBBT_IP")
    qname = os.getenv("qname")  # output queue name (keep your convention)

    if not rbbt_usr or not rbbt_psw or not rbbt_ip or not qname:
        raise SystemExit("Missing env vars: RBBT_USR, RBBT_PSW, RBBT_IP, qname")

    in_queue = env_str("IN_QUEUE", "video_filename2")
    log_queue = env_str("LOG_QUEUE", "logs")

    # Ultralytics params
    feature_enabled = env_int("TRACK_FEATURE_RECOVERY_ENABLED", 0) == 1
    feature_checkpoint = None
    model_path = env_str("MODEL", "yolo11s.pt")
    if feature_enabled:
        import torch
        threads = max(1, env_int("TRACK_FEATURE_CPU_THREADS", 8))
        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
        from feature_tracking.models import checkpoints
        model_path, feature_checkpoint = checkpoints(env_str("TRACK_FEATURE_MODEL_DIR", "/mnt/video_pipeline/models"))
    tracker_yaml = env_str("TRACKER", "/usr/src/app/trackers/botsort_traffic.yaml")
    imgsz = env_int("IMGSZ", 960)
    conf = env_float("CONF", 0.35)
    iou = env_float("IOU", 0.50)
    classes = parse_classes(env_str("CLASSES", "2,3,5,7"))
    device = env_str("DEVICE", "0")  # "0" for GPU:0, or "cpu"

    feature_device = None
    detector_inference_device = device
    background_features = False
    if feature_enabled:
        def configured_device(value):
            value = value.split(",")[0].strip()
            selected = torch.device(f"cuda:{value}" if value.isdigit() else value)
            if selected.type == "cuda" and selected.index is None:
                selected = torch.device("cuda:0")
            return selected

        detection_device = configured_device(device)
        feature_device = configured_device(env_str("TRACK_FEATURE_DEVICE", "") or device)
        for selected in (detection_device, feature_device):
            if selected.type == "cuda" and selected.index >= torch.cuda.device_count():
                raise RuntimeError(f"Configured tracking device {selected} is unavailable")
        background_features = feature_device != detection_device
        if background_features:
            # An explicit torch.device avoids Ultralytics narrowing CUDA_VISIBLE_DEVICES.
            detector_inference_device = detection_device
        LOG.info("Detection device=%s feature device=%s background recovery=%s",
                 detection_device, feature_device, background_features)

    out_root = Path(env_str("OUT_DIR", "/mnt/video_pipeline/tracking_ultra"))

    # Smoothing + drawing knobs
    smooth_alpha = env_float("SMOOTH_ALPHA", 0.20)
    smooth_stationary_px = env_float("SMOOTH_STATIONARY_PX", 2.0)
    smooth_max_size_change_stationary = env_float("SMOOTH_MAX_SIZE_FRAC", 0.02)

    font_scale = env_float("FONT_SCALE", 0.95)
    box_thickness = max(1, env_int("BOX_THICKNESS", 3))
    text_thickness = env_int("TEXT_THICKNESS", 2)


    draw_conf = env_int("DRAW_CONF", 1) == 1
    draw_class = env_int("DRAW_CLASS", 0) == 1

    # --------------------------
    # BEV / Homography setup (camera px -> ortho px -> meters)
    # --------------------------
    H_cache: dict[str, Optional[np.ndarray]] = {}

    # --------------------------
    # Ortho cache: per-intersection dataset + metadata
    # --------------------------

    ortho_cache: Dict[str, Dict[str, Any]] = {}

    def get_ortho_for_intersection(isect_id: str, approach_id: str) -> Dict[str, Any]:
        """
        Return dict with keys: ds, w, h, transform for this intersection.

        If the ortho can't be opened, all fields except 'ds' will be None.
        """
        if isect_id in ortho_cache:
            return ortho_cache[isect_id]

        path = ORTHO_BY_INTERSECTION.get(isect_id, DEFAULT_ORTHO_PATH)
        if ch_client is not None:
            try:
                response = ch_client._post_sql(
                    f"""
                    SELECT ortho_path
                    FROM {ch_client.db}.intersections
                    WHERE intersection_id = {{intersection_id:String}}
                      AND approach_id = {{approach_id:String}}
                    ORDER BY created_at DESC LIMIT 1
                    FORMAT TSVRaw
                    """,
                    use_db=False,
                    params={"intersection_id": isect_id, "approach_id": approach_id},
                )
                registered_path = response.text.strip()
                if registered_path:
                    path = registered_path
            except Exception as exc:
                LOG.warning("Could not load registered orthophoto for %s: %s", isect_id, exc)
        try:
            ds = rio.open(path)
            info = {
                "ds": ds,
                "w": ds.width,
                "h": ds.height,
                "transform": ds.transform,
                "unit_scale": (
                    float(ds.crs.linear_units_factor[1])
                    if ds.crs and not ds.crs.is_geographic
                    else 1.0
                ),
            }
            ortho_cache[isect_id] = info
            LOG.info(
                "Loaded ortho for intersection %s: %s size=%sx%s CRS=%s",
                isect_id, path, info["w"], info["h"], ds.crs,
            )
            return info
        except Exception as e:
            LOG.error(
                "Could not open ortho %s for intersection %s: %s",
                path, isect_id, e,
            )
            info = {"ds": None, "w": None, "h": None, "transform": None, "unit_scale": 1.0}
            ortho_cache[isect_id] = info
            return info

    # --------------------------
    # Optional AI timestamp reader
    # --------------------------
    use_ai_ts = env_int("USE_AI_TS", 0) == 1  # set USE_AI_TS=1 to enable

    # --------------------------
    # ClickHouse setup (uses your existing clickhouse_client.py schema/table)
    # --------------------------
    ch_enabled = env_int("CH_ENABLED", 0) == 1  # set CH_ENABLED=1 to enable
    ch_client: Optional[ClickHouseHTTP] = None
    if ch_enabled:
        CH_HOST = env_str("CH_HOST", "clickhouse_server_auto")
        CH_PORT = env_int("CH_PORT", 8123)
        CH_USER = env_str("CH_USER", "default")
        CH_PASSWORD = env_str("CH_PASSWORD", "")
        CH_DB = env_str("CH_DB", "trajectories")

        ch_client = ClickHouseHTTP(
            host=CH_HOST,
            port=CH_PORT,
            user=CH_USER,
            password=CH_PASSWORD,
            database=CH_DB,
            logger=LOG,
        )

    # If missing file comes in, requeue or drop (default drop)
    missing_requeue = env_int("MISSING_REQUEUE", 0) == 1


    # Init model once
    LOG.info("Loading YOLO model: %s", model_path)
    model = YOLO(model_path)
    tracker_processing_details = tracking_provenance(
        getattr(model, "ckpt_path", None) or model_path, tracker_yaml,
        dict(imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device,
             smooth_alpha=smooth_alpha, stationary_px=smooth_stationary_px,
             max_size_change=smooth_max_size_change_stationary),
    )

    # RabbitMQ setup
    creds = pika.PlainCredentials(rbbt_usr, rbbt_psw)
    params = pika.ConnectionParameters(
        host=rbbt_ip,
        port=5672,
        virtual_host="/",
        credentials=creds,
        heartbeat=0,
        blocked_connection_timeout=None,
    )
    connection = pika.BlockingConnection(params)
    channel = connection.channel()

    # bump to 2 hours = 7,200,000 ms (or whatever you want)
    CONSUMER_TIMEOUT_MS = int(os.getenv("CONSUMER_TIMEOUT_MS", "7200000"))

    channel.queue_declare(
        queue=in_queue,
        durable=False,
        arguments={"x-consumer-timeout": CONSUMER_TIMEOUT_MS},
    )
    channel.queue_declare(queue=log_queue, durable=False)
    channel.queue_declare(queue=qname, durable=False)

    channel.basic_qos(prefetch_count=1)

    LOG.info("Consuming from queue=%s; output queue=%s; logs=%s", in_queue, qname, log_queue)

    def callback(ch, method, properties, body: bytes):
        t0 = time.time()
        job_id: Optional[str] = None
        video_path: Optional[Path] = None
        recycle_worker = True
        job_attempt = None
        feature_recovery = None
        box_writer = None
        job_started_at = dt.datetime.now(dt.timezone.utc).isoformat()

        def report_status(status, message, **values):
            if status == "processing":
                values.setdefault("started_at", job_started_at)
            publish_job_status(ch, log_queue, job_id, status, message,
                               attempt=job_attempt, **values)
        try:
            raw_message = body.decode("utf-8").strip()
            try:
                job_message = json.loads(raw_message)
            except json.JSONDecodeError:
                job_message = None

            if isinstance(job_message, dict) and job_message.get("type") == "trackermalt.job":
                job_id = str(job_message.get("job_id") or "") or None
                job_attempt = job_message.get("attempt", 1)
                if type(job_attempt) is not int or not 1 <= job_attempt <= 2**63 - 1:
                    raise ValueError("Job attempt must be a positive integer")
                filename = str(job_message.get("path") or "").strip()
                requested_intersection = job_message.get("intersection_id")
                requested_approach = job_message.get("approach_id")
                content_sha256 = str(job_message.get("content_sha256") or "").strip()
            else:
                filename = raw_message
                requested_intersection = None
                requested_approach = None
                content_sha256 = ""

            LOG.info("RX message bytes=%d body=%r", len(body), body[:200])
            LOG.info("RX job_id=%r filename=%r", job_id, filename)

            video_path = Path(filename)
            if not video_path.is_absolute():
                video_path = (VIDEO_BASE / video_path).resolve()

            cancel_path = cancellation_path(CONTROL_DIR, job_id, job_attempt) if job_id else None

            def cancellation_requested() -> bool:
                return bool(cancel_path and cancel_path.exists())

            if cancellation_requested():
                report_status("cancelled",
                    "Job cancelled before processing started",
                )
                # Keep the signal so redelivery of this generation also stops.
                ch.basic_ack(delivery_tag=method.delivery_tag)
                return

            if job_id and not job_attempt_is_active(JOBS_DB_PATH, job_id, job_attempt):
                LOG.info("Skipping obsolete/completed job=%s attempt=%s", job_id, job_attempt)
                recycle_worker = False
                ch.basic_ack(delivery_tag=method.delivery_tag)
                return

            # --- Per-video homography selection + caching (ClickHouse first, file fallback) ---
            # 1) Figure out intersection + approach + tag
                    
            video_key = (
                f"{content_sha256[:16]}__{video_path.name}"
                if content_sha256
                else video_path.name
            )

            # Intersection + HIV number
            isect_id = (
                str(requested_intersection)
                if requested_intersection
                else infer_intersection_id_from_path(video_path) or INTERSECTION_FALLBACK
            )
            previous_calibration = job_message.get("calibration") if isinstance(job_message, dict) else None
            processing_details = dict(job_message.get("processing") or {}) if isinstance(job_message, dict) else {}
            processing_details.pop("progress", None)
            tag = calibration_tag(video_key, requested_approach, isect_id, previous_calibration)

            approach_id = requested_approach or APPROACH_DEFAULT
            if ch_client is not None and not requested_approach:
                try:
                    response = ch_client._post_sql(
                        f"""
                        SELECT approach_id
                        FROM {ch_client.db}.intersections
                        WHERE intersection_id = {{intersection_id:String}}
                        ORDER BY created_at DESC LIMIT 1
                        FORMAT TSVRaw
                        """,
                        use_db=False,
                        params={"intersection_id": isect_id},
                    )
                    registered_approach = response.text.strip()
                    if registered_approach:
                        approach_id = registered_approach
                except Exception as exc:
                    LOG.warning("Could not load registered approach for %s: %s", isect_id, exc)

            # Ortho for this intersection
            previous_ortho = ortho_cache.pop(isect_id, None)
            if previous_ortho and previous_ortho.get("ds") is not None:
                try:
                    previous_ortho["ds"].close()
                except Exception:
                    pass
            ortho_info = get_ortho_for_intersection(isect_id, approach_id)
            if ch_client is not None:
                ch_client._post_sql(
                    f"INSERT INTO {ch_client.db}.video_approaches FORMAT JSONEachRow\n" +
                    json.dumps({"intersection_id": str(isect_id), "video": video_key, "approach_id": approach_id}),
                    use_db=False,
                )
            ortho_w = ortho_info["w"]
            ortho_h = ortho_info["h"]
            ortho_transform = ortho_info["transform"]
            ortho_unit_scale = ortho_info["unit_scale"]

            # Cache key is logical (intersection, approach, tag)
            h_key = f"{isect_id}|{approach_id}|{tag}"

            # Refresh once per video so a newly saved calibration becomes active
            # without restarting the worker process.
            H_cache.pop(h_key, None)

            if h_key not in H_cache:
                H_val: Optional[np.ndarray] = None

                # --- Try ClickHouse first ---
                if ch_client is not None:
                    try:
                        H_val = load_latest_homography_from_clickhouse(
                            ch_client,
                            intersection_id=isect_id,
                            approach_id=approach_id,
                            tag=tag,
                        )
                        if H_val is not None:
                            publish_log(
                                ch,
                                log_queue,
                                f"[ULTRA] Using ClickHouse H for isect={isect_id}, appr={approach_id}, tag={tag}",
                            )
                    except Exception as e:
                        publish_log(
                            ch,
                            log_queue,
                            f"[ULTRA][ERROR] homography lookup failed for "
                            f"({isect_id}, {approach_id}, {tag}): {e}",
                        )

                # --- Fallback: old .npy path logic ---
                if H_val is None and not requested_approach:
                    this_h_path = select_h_path(video_key)
                    try:
                        H_tmp = np.load(this_h_path)
                        if H_tmp.shape != (3, 3):
                            raise ValueError(f"H must be 3x3, got {H_tmp.shape}")
                        H_val = H_tmp
                        publish_log(
                            ch,
                            log_queue,
                            f"[ULTRA] Using file homography {this_h_path} for {video_key}",
                        )
                    except Exception as e:
                        publish_log(
                            ch,
                            log_queue,
                            f"[ULTRA][ERROR] Could not load homography {this_h_path}: {e}",
                        )
                        H_val = None

                H_cache[h_key] = H_val

            H = H_cache[h_key]

            if H is None or not np.isfinite(H).all() or np.linalg.slogdet(H)[0] == 0:
                raise RuntimeError(
                    f"Missing or invalid calibration for intersection {isect_id}, approach {approach_id}, "
                    f"tag {tag}. Save a valid calibration before retrying."
                )
            if ortho_transform is None or not ortho_w or not ortho_h:
                raise RuntimeError("Registered orthophoto is unavailable; restore it before retrying.")
            if not ortho_info["ds"].crs or not ortho_info["ds"].crs.is_projected:
                raise RuntimeError("Registered orthophoto must use a projected CRS with linear units")
            require_binding(os.getenv("CALIBRATION_DIR", "/mnt/calibration"),
                            isect_id, approach_id, tag, H, ortho_grid(ortho_info["ds"]))
            LOG.info("Loaded calibration for %s", h_key)
            # Check before recalibration, mapped-row recovery or full replacement.
            source_metadata = source_video_metadata(video_path)

            current_version = mapping_version(
                H=H, tag=tag, approach_id=approach_id,
                frame_width=source_metadata[1], frame_height=source_metadata[2],
                ortho_width=ortho_w, ortho_height=ortho_h,
                transform=ortho_transform, unit_scale=ortho_unit_scale,
                crs=str(ortho_info["ds"].crs),
            )

            def run_braking_stage(*, trajectories_fresh=False) -> int:
                def check_braking_cancel():
                    if cancellation_requested():
                        raise JobCancelled("Braking recalculation cancelled")
                if ch_client is None:
                    raise RuntimeError("Braking analysis requires an available ClickHouse connection")
                braking_fps, braking_width, braking_height = source_metadata
                motion_quality = None
                if jump_protection_enabled():
                    from braking.quality import load_quality
                    quality = processing_details.get("motion_quality") or {}
                    if not quality.get("path"):
                        raise RuntimeError("Jump protection requires completed image-motion evidence. Run full tracking for this recording first.")
                    motion_quality = load_quality(quality["path"], video=video_key,
                        source=video_path, fps=braking_fps,
                        frame_width=braking_width, frame_height=braking_height)
                version = current_version
                feature_measurements = None
                reference = processing_details.get("feature_recovery")
                if reference:
                    from feature_tracking.evidence import load_evidence
                    feature_measurements = load_evidence(
                        reference, video=video_key, intersection_id=isect_id,
                        fps=braking_fps, calibration=version)
                    if feature_measurements is None:
                        publish_log(ch, log_queue, f"[ULTRA] Calibration changed; using original box positions for {video_key}. Full tracking can regenerate feature measurements.")
                check_braking_cancel()
                if not trajectories_fresh and synchronize_trajectories(
                        ch_client, previous_version=previous_calibration, version=version,
                        video=video_key, intersection_id=int(isect_id), H=H, transform=ortho_transform):
                    publish_log(ch, log_queue, f"[ULTRA] Synchronized ground coordinates with calibration for {video_key}")
                braking_details = braking_provenance(
                    job_message.get("braking_settings") if isinstance(job_message, dict) else None)
                if reference:
                    braking_details["feature_measurement"] = (
                        reference["algorithm"] if feature_measurements is not None else "raw_calibration_changed")
                def publish_braking_inputs(geom=None):
                    if geom is not None:
                        braking_details["geometry"] = geometry_snapshot(geom)
                    report_status("processing",
                        "Trajectories complete; detecting braking events",
                        calibration=version,
                        processing={**processing_details, "braking": braking_details},
                    )
                # Record completed mapping even if geometry lookup fails; then
                # attach the exact geometry fetched by the detector, not a
                # separate query that could observe a concurrent edit.
                publish_braking_inputs()
                count = detect_and_store_braking_events(
                    ch_client,
                    video=video_key,
                    intersection_id=str(isect_id),
                    approach_id=approach_id,
                    fps=braking_fps,
                    frame_width=braking_width,
                    frame_height=braking_height,
                    settings=job_message.get("braking_settings") if isinstance(job_message, dict) else None,
                    should_cancel=check_braking_cancel,
                    on_geometry=publish_braking_inputs,
                    motion_quality=motion_quality,
                    feature_measurements=feature_measurements,
                    box_evidence=processing_details.get("box_evidence"),
                    position_provenance={
                        "job_id": job_id,
                        "job_attempt": job_attempt,
                        "calibration": version["fingerprint"],
                        **({"evidence_sha256": reference["sha256"],
                            "feature_algorithm": reference["algorithm"]}
                           if reference and feature_measurements is not None else {}),
                    },
                )
                publish_log(ch, log_queue, f"[ULTRA] Stored {count} braking events for {video_key}")
                return count


            if isinstance(job_message, dict) and job_message.get("braking_only"):
                count = run_braking_stage()
                report_status("done", f"Braking recalculated; {count} braking events found")
                ch.basic_ack(delivery_tag=method.delivery_tag)
                recycle_worker = False
                return

            # --- ClickHouse skip check (optional) ---
            force_tracking = bool(job_message.get("force_tracking")) if isinstance(job_message, dict) else False
            if ch_client is not None and not force_tracking:
                already_ingested = False
                try:
                    already_ingested = ch_client.video_already_ingested(video_key, int(isect_id))
                except Exception as e:
                    publish_log(
                        ch,
                        log_queue,
                        f"[ULTRA][ERROR] CH skip-check failed for {video_key}; refusing to append unverified observations: {e}"
                    )
                    raise
                if already_ingested:
                    width, height = source_metadata[1:]
                    repaired = repair_unmapped_trajectories(
                        ch_client, video=video_key, intersection_id=int(isect_id), H=H,
                        frame_width=width, frame_height=height, ortho_width=ortho_w,
                        ortho_height=ortho_h, transform=ortho_transform, unit_scale=ortho_unit_scale,
                    )
                    if repaired:
                        publish_log(ch, log_queue, f"[ULTRA] Recovered mapped coordinates for {video_key}")
                    msg = f"[ULTRA] Skipping tracking for {video_key} — trajectories already exist"
                    LOG.warning(msg)
                    publish_log(ch, log_queue, msg)
                    braking_event_count = run_braking_stage()
                    report_status("done",
                        f"Video already processed; {braking_event_count} braking events found",
                    )
                    ch.basic_ack(delivery_tag=method.delivery_tag)
                    recycle_worker = False
                    return


            # publish_log(channel, log_queue, f"[ULTRA] Received {filename}")
            LOG.info("Processing video: orig=%r resolved=%s", filename, video_path)


            if not video_path.exists():
                msg = f"[ULTRA][ERROR] Missing file inside container: {filename} (resolved={video_path})"
                LOG.error(msg)
                publish_log(ch, log_queue, msg)
                report_status("failed",
                    "Video file was not found by the tracker", error=msg,
                )

                ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
                return

            report_status("processing",
                "Video is being processed",
            )

            # AI timestamp (optional)
            video_start_dt: Optional[dt.datetime] = None
            timestamp_cache = VIDEO_BASE / "state" / "timestamps" / f"{Path(video_key).name}.json"
            try:
                cached = json.loads(timestamp_cache.read_text())
                if content_sha256 and cached.get("content_sha256") == content_sha256:
                    video_start_dt = dt.datetime.fromisoformat(cached["start_time"])
                    LOG.info("Using saved recording timestamp: %s", video_start_dt)
            except (OSError, ValueError, KeyError):
                pass
            if use_ai_ts and video_start_dt is None:
                LOG.info("[ULTRA] Calling infer_video_start_time for %s", video_key)
                try:
                    from ai_timestamp_reader import infer_video_start_time
                    video_start_dt = infer_video_start_time(str(video_path), logger=LOG)
                    LOG.info("[ULTRA] infer_video_start_time returned: %r", video_start_dt)
                    if video_start_dt is not None:
                        publish_log(ch, log_queue, f"[ULTRA] AI start time {video_key}: {video_start_dt}")
                    else:
                        publish_log(ch, log_queue, f"[ULTRA][WARN] AI start time not found for {video_key}")
                except Exception as e:
                    LOG.exception("AI timestamp reader crashed")
                    publish_log(ch, log_queue, f"[ULTRA][WARN] AI timestamp reader failed: {e}")
                    video_start_dt = None

            if video_start_dt is not None and content_sha256:
                timestamp_cache.parent.mkdir(parents=True, exist_ok=True)
                timestamp_cache.write_text(json.dumps({"content_sha256": content_sha256, "start_time": video_start_dt.isoformat()}))

            # --- New: duration + daytime overlap check ---
            if video_start_dt is None:
                msg = f"[ULTRA] Dropping {video_key} — start time unknown (day/night filter)"
                LOG.warning(msg)
                publish_log(ch, log_queue, msg)
                report_status("rejected",
                    "Video rejected: start time unknown",
                )
                ch.basic_ack(delivery_tag=method.delivery_tag)
                return

            try:
                LOG.info("[ULTRA] Before get_video_duration_seconds for %s", video_key)
                dur_sec = get_video_duration_seconds(video_path)
                LOG.info("[ULTRA] Duration for %s: %s sec", video_key, dur_sec)
            except Exception as e:
                msg = f"[ULTRA][WARN] mediainfo failed for {video_key}: {e}; processing anyway"
                LOG.warning(msg)
                publish_log(ch, log_queue, msg)
                dur_sec = None

            if dur_sec is not None and os.getenv("DAYTIME_FILTER_ENABLED", "false").lower() == "true":
                if not segment_has_daytime(video_start_dt, dur_sec):
                    # compute end timestamp for logging
                    end_dt = video_start_dt + dt.timedelta(seconds=dur_sec)

                    msg = (
                        f"[ULTRA] Dropping {video_key} — no overlap with daytime window "
                        f"(start={video_start_dt}, end={end_dt}, dur={dur_sec:.1f}s)"
                    )
                    LOG.warning(msg)
                    publish_log(ch, log_queue, msg)
                    report_status("rejected",
                        "Video rejected by the daytime filter",
                    )
                    ch.basic_ack(delivery_tag=method.delivery_tag)
                    return

            publish_log(ch, log_queue, f"[ULTRA] Tracking {video_path.name} (alpha={smooth_alpha})")

            # Preserve the selected view, but invalidate completion evidence
            # before replacing/inserting observations. A failed attempt must
            # not cause a later retry to accept its partial trajectory rows.
            report_status("processing",
                               "Tracking vehicles", calibration={"tag": tag})

            if force_tracking and ch_client is not None:
                # Full regeneration replaces this video's observations only,
                # after its source, recording time and calibration passed checks.
                ch_client._post_sql(
                    f"ALTER TABLE {ch_client.db}.raw DELETE WHERE video = {{video:String}} "
                    "AND intersection_id = {intersection:UInt8} SETTINGS mutations_sync = 1",
                    use_db=False, timeout=180,
                    params={"video": video_key, "intersection": int(isect_id)},
                )

            ch_rows: List[str] = []
            from braking.boxes import BoxEvidenceWriter
            box_writer = BoxEvidenceWriter(
                (out_root / job_id if job_id else out_root) / video_path.stem /
                f"{video_path.stem}_tracking_boxes_{uuid.uuid4().hex}.jsonl.gz",
                video=video_key, intersection_id=isect_id,
                fps=source_metadata[0], frame_width=source_metadata[1],
                frame_height=source_metadata[2],
            ) if ch_client is not None else None

            def on_detections(frame_idx, fps, ids, clss, confs, xyxy_i, vstart, frame_w, frame_h):
                if ch_client is None:
                    return
                if ids is None or len(ids) == 0:
                    return

                if (fps, frame_w, frame_h) != source_metadata:
                    raise RuntimeError("Source video clock or dimensions changed during tracking")
                secs = float(frame_idx) / fps

                if vstart is None:
                    ts = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=secs)
                else:
                    ts = vstart + dt.timedelta(seconds=secs)

                # NEW: skip frames outside daytime window
                if os.getenv("DAYTIME_FILTER_ENABLED", "false").lower() == "true" and not is_daytime(ts.time()):
                    return

                ts_str = ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                if box_writer is not None:
                    box_writer.record(frame_idx, ids, xyxy_i)

                for j, tid in enumerate(ids):
                    x1, y1, x2, y2 = map(float, xyxy_i[j])
                    # --- bottom-center footpoint in CURRENT frame pixel space ---
                    cx = 0.5 * (x1 + x2)
                    cy = float(y2)

                    cls_name = str(int(clss[j])) if clss is not None else "unk"
                    map_px_x = map_px_y = map_m_x = map_m_y = None
                    projection = project_camera_point(
                        H, cam_x=cx, cam_y=cy, frame_width=frame_w,
                        frame_height=frame_h, transform=ortho_transform,
                        unit_scale=ortho_unit_scale,
                    )
                    if projection is not None:
                        map_px_x, map_px_y, map_m_x, map_m_y = projection

                    ch_rows.append(
                        ",".join([
                            video_key,
                            str(int(isect_id)),          # <-- NEW: intersection_id
                            str(int(frame_idx)),
                            f"{secs:.6f}",
                            ts_str,
                            str(int(tid)),
                            cls_name,
                            f"{cx:.3f}",
                            f"{cy:.3f}",
                            "" if map_px_x is None else f"{map_px_x:.3f}",
                            "" if map_px_y is None else f"{map_px_y:.3f}",
                            "" if map_m_x is None else f"{map_m_x:.3f}",
                            "" if map_m_y is None else f"{map_m_y:.3f}",
                        ]) + "\n"
                    )

                if len(ch_rows) >= 5000:
                    ch_client.insert_csv_rows(ch_rows)
                    ch_rows.clear()


            processing_details["tracking"] = tracker_processing_details
            processing_details.pop("feature_recovery", None)
            processing_details.pop("box_evidence", None)
            feature_recovery = None
            if feature_enabled:
                import torch
                from cotracker.predictor import CoTrackerPredictor
                from feature_tracking.pipeline import FeatureRecovery
                from feature_tracking.models import COTRACKER_SHA256
                from feature_tracking.evidence import ALGORITHM

                def check_feature_cancel():
                    if cancellation_requested():
                        raise JobCancelled("Feature measurement cancelled")

                segmenter = YOLO(model_path)
                point_model = CoTrackerPredictor(checkpoint=feature_checkpoint, offline=True).to(feature_device).eval()
                precision = "fp16" if feature_device.type == "cuda" else "fp32"
                feature_recovery = FeatureRecovery(
                    segmenter, point_model, current_version, source_metadata[0],
                    dict(imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=detector_inference_device),
                    feature_device, check_feature_cancel, precision=precision, background=background_features)
                processing_details["tracking"] = {**tracker_processing_details,
                    "feature_measurement": ALGORITHM, "cotracker_sha256": COTRACKER_SHA256,
                    "feature_precision": precision, "joint_feature_tracking": True,
                    "feature_device": str(feature_device), "detection_device": str(detection_device),
                    "parallel_feature_recovery": background_features}
            quality_path = None
            if jump_protection_enabled():
                quality_path = (out_root / job_id if job_id else out_root) / video_path.stem / f"{video_path.stem}_motion_quality_{uuid.uuid4().hex}.jsonl"
                processing_details["motion_quality"] = {"path": str(quality_path), "experimental": True}
            else:
                # New observations must not inherit evidence from an older run.
                processing_details.pop("motion_quality", None)
            total_estimate = (round(dur_sec * source_metadata[0])
                              if dur_sec is not None and math.isfinite(dur_sec) and dur_sec > 0 else None)
            report_status("processing", "Tracking vehicles", processing=processing_details)

            def report_tracking_progress(stage, frames):
                total = frames if stage == "encoding" else total_estimate
                message = "Tracking vehicles" if stage == "tracking" else "Encoding tracked video"
                report_status("processing", message, processing={**processing_details, "progress": {
                    "attempt": job_attempt, "stage": stage, "frames": frames,
                    "total_frames": total, "total_estimated": stage == "tracking",
                    "lower_bound": False,
                }})

            out_video = process_video_smoothed(
                model=model,
                video_path=video_path,
                out_root=out_root / job_id if job_id else out_root,
                tracker_yaml=tracker_yaml,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                classes=classes,
                device=detector_inference_device,
                smooth_alpha=smooth_alpha,
                smooth_stationary_px=smooth_stationary_px,
                smooth_max_size_change_stationary=smooth_max_size_change_stationary,
                font_scale=font_scale,
                box_thickness=box_thickness,
                text_thickness=text_thickness,
                draw_conf=draw_conf,
                draw_class=draw_class,
                video_start_dt=video_start_dt,
                on_detections=on_detections,
                should_cancel=cancellation_requested,
                motion_quality_path=quality_path,
                motion_quality_video=video_key,
                feature_recovery=feature_recovery,
                on_progress=report_tracking_progress,
            )

            # final ClickHouse flush
            if ch_client is not None and ch_rows:
                try:
                    ch_client.insert_csv_rows(ch_rows)
                    ch_rows.clear()
                except Exception as e:
                    publish_log(ch, log_queue, f"[ULTRA][ERROR] Final ClickHouse flush failed: {e}")
                    raise

            if box_writer is not None:
                processing_details["box_evidence"] = {
                    **box_writer.finish(), "job_attempt": job_attempt,
                }

            if feature_recovery is not None:
                from feature_tracking.evidence import write_evidence
                report_status("processing", "Completing feature-based road measurements", processing=processing_details)
                spans = feature_recovery.finish()
                evidence_path = out_video.parent / f"{video_path.stem}_feature_measurements_{uuid.uuid4().hex}.json"
                processing_details["feature_recovery"] = write_evidence(
                    evidence_path, spans, video=video_key, intersection_id=isect_id,
                    fps=source_metadata[0], calibration=current_version)
                processing_details["feature_recovery"].update(
                    joint_windows=feature_recovery.joint_windows, joint_pairs=feature_recovery.joint_pairs,
                    reused_detections=feature_recovery.reused_detections,
                    independent_detections=feature_recovery.independent_detections,
                    parallel_feature_recovery=feature_recovery.background,
                    max_in_flight=feature_recovery.max_in_flight,
                    queue_wait_seconds=feature_recovery.queue_wait_seconds)
                LOG.info("Feature measurement completed windows=%d eligible=%d joint=%d reused_detections=%d independent_detections=%d",
                         feature_recovery.processed, feature_recovery.eligible,
                         feature_recovery.joint_windows, feature_recovery.reused_detections,
                         feature_recovery.independent_detections)

            braking_event_count = run_braking_stage(trajectories_fresh=True)


            elapsed = time.time() - t0
            publish_log(ch, log_queue, f"[ULTRA] Done {video_path.name} in {elapsed:.2f}s -> {out_video}")
            report_status("done",
                f"Processing complete; {braking_event_count} braking events found",
                output_path=str(out_video),
            )

            # notify downstream via qname: output path
            ch.basic_publish(exchange="", routing_key=qname, body=str(out_video).encode("utf-8"))

            # ACK message (success)
            ch.basic_ack(delivery_tag=method.delivery_tag)

        except JobCancelled:
            LOG.warning("Job %s cancelled", job_id)
            report_status("cancelled",
                "Processing cancelled by user; partial database rows may remain",
            )
            ch.basic_ack(delivery_tag=method.delivery_tag)
        except Exception as e:
            LOG.exception("Processing failed")
            publish_log(ch, log_queue, f"[ULTRA][ERROR] Exception: {e}")
            report_status("failed",
                "Video processing failed", error=str(e),
            )
            # Don't poison-loop forever
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
        finally:
            if box_writer is not None:
                box_writer.abort()
            if feature_recovery is not None:
                feature_recovery.close()
            # Full tracking and failed jobs recycle the process to release CUDA
            # and model/cache state. Successful CPU-only jobs can consume the
            # next message without Docker's escalating restart delay.
            if recycle_worker and ch.is_open:
                ch.stop_consuming()

    # IMPORTANT: basic_consume/start_consuming MUST be OUTSIDE callback
    channel.basic_consume(queue=in_queue, on_message_callback=callback, auto_ack=False)

    try:
        channel.start_consuming()
    finally:
        try:
            channel.close()
        except Exception:
            pass
        try:
            connection.close()
        except Exception:
            pass
        # Close all opened ortho datasets
        for info in ortho_cache.values():
            try:
                ds = info.get("ds")
                if ds is not None:
                    ds.close()
            except Exception:
                pass



if __name__ == "__main__":
    main()
