from __future__ import annotations
import os
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

import numpy as np

from .config import G_STD, TIME_EPS_S, DetectorConfig, EdgeVetoConfig, SegmentSplitterConfig
from .geometry import Geometry
from .segments import (smooth_1d, rolling_position_median, split_on_motion_jumps,
                       segment_is_approaching, split_into_plausible_segments)
from .track import Sample



@dataclass
class BrakingEvent:
    intersection_id: str
    approach_id: str
    video: str
    track_id: int
    cls: str

    t_start: float
    t_end: float
    r_start: float
    r_end: float
    v_start: float
    v_end: float
    dv: float

    a_min: float
    avg_decel: float
    severity: str

    x_evt: float
    y_evt: float
    cam_x_evt: float
    cam_y_evt: float
    edge_dist_px: float

    event_ts: Optional[np.datetime64] = None
    trajectory_snapshot: str = ""


class DebugGate:
    def __init__(self, video: str, track_id: int):
        self._enabled = False
        dv = os.getenv("DBG_VIDEO")
        dt = os.getenv("DBG_TRACK")
        if dv and dt:
            try:
                self._enabled = (dv == video) and (int(dt) == int(track_id))
            except Exception:
                self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def log(self, *args):
        if self._enabled:
            print(*args, flush=True)


def _contiguous_runs(idx: np.ndarray) -> List[Tuple[int, int]]:
    if idx.size == 0:
        return []
    runs: List[Tuple[int, int]] = []
    rs = int(idx[0]); rp = int(idx[0])
    for k in idx[1:]:
        k = int(k)
        if k == rp + 1:
            rp = k
        else:
            runs.append((rs, rp + 1))
            rs = k; rp = k
    runs.append((rs, rp + 1))
    return runs


def dbg_drop(dbg: DebugGate, why: str, **kv):
    if dbg.enabled:
        msg = "DROP " + why + " " + " ".join([f"{k}={v}" for k,v in kv.items()])
        dbg.log(msg)


@dataclass
class BestRun:
    ev_i0: int
    ev_i1: int
    v_entry: float
    v_exit: float
    dv: float
    score: Tuple[float, float, float]


def pick_brake_runs(
    *,
    tt: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    accel_trigger: float,
    min_delta_v: float,
    min_entry_speed: float,
    dbg: DebugGate,
    keep_thr_frac: float = 0.3,
) -> List[BestRun]:
    if dbg.enabled:
        dbg.log("STATS",
                "len", len(tt),
                "v_raw_min", float(np.nanmin(v)),
                "v_raw_med", float(np.nanmedian(v)),
                "a_min", float(np.nanmin(a)),
                "a_p05", float(np.nanpercentile(a, 5)),
                "accel_trigger", accel_trigger,
                "mask_ct", int(np.sum((a <= -accel_trigger) & np.isfinite(a) & np.isfinite(v))))

    # Don't consider "braking" when we're basically already stopped (jitter creates fake accel spikes)
    v_floor = max(0.25, 0.5 * float(min_entry_speed))   # tune: 0.25–0.5 m/s works well at 15 FPS
    brake_mask = (a <= -accel_trigger) & np.isfinite(a) & np.isfinite(v) & (v >= v_floor)

    if not np.any(brake_mask):
        return []

    runs = _contiguous_runs(np.flatnonzero(brake_mask))
    candidates: List[BestRun] = []

    for bs, be in runs:
        # Measure the whole slowdown, not just the few frames above the trigger.
        # A real gradual brake may lose <min_delta_v around its peak alone.
        keep_threshold = -keep_thr_frac * accel_trigger
        start, end = bs, be - 1
        while start > 0 and np.isfinite(a[start - 1]) and a[start - 1] <= keep_threshold:
            start -= 1
        while end + 1 < len(v) and np.isfinite(a[end + 1]) and a[end + 1] <= keep_threshold:
            end += 1
        left = max(0, start - 3)
        right = min(len(v), end + 4)

        ev_i1 = end
        pre = v[left:start + 1]
        post = v[end:right]
        v_entry = float(np.nanmedian(pre))
        v_exit = float(np.nanmedian(post))
        if not np.isfinite(v_entry) or not np.isfinite(v_exit):
            continue
        dv = max(0.0, max(0.0, v_entry) - max(0.0, v_exit))

        if dbg.enabled:
            dbg.log("RUN_TIMES", "tt[left..ev_i1]", tt[left:ev_i1+1].tolist())

        dt = float(tt[ev_i1] - tt[left])
        if dt <= 1e-6:
            continue

        if dbg.enabled:
            a_run_min = float(np.nanmin(a[bs:be])) if np.any(np.isfinite(a[bs:be])) else float("nan")
            dbg.log("  RUN", "bs/be", (bs, be), "dv", dv, "dt", dt, "dv/dt", dv/dt, "a_min_run", a_run_min)

        if dv < min_delta_v:
            continue
        if v_entry < min_entry_speed:
            continue


        score = (dv / dt, dv, -dt)
        cand = BestRun(ev_i0=left, ev_i1=ev_i1, v_entry=v_entry, v_exit=v_exit, dv=dv, score=score)
        candidates.append(cand)

    return candidates


def segment_is_stationary(
    tt: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cam_x: Optional[np.ndarray],
    cam_y: Optional[np.ndarray],
    *,
    min_disp_m: float = 1.0,          # total displacement over segment
    min_r_span_m: float = 0.8,         # r max-min over segment
    min_med_speed_mps: float = 0.5,    # robust median speed
    max_cam_jitter_px: float = 2.5,    # median frame-to-frame jitter in pixels
) -> bool:
    if len(tt) < 3:
        return True

    dt = np.diff(tt)
    ok = np.isfinite(dt) & (dt > 1e-6)
    if not np.any(ok):
        return True

    dx = np.diff(x); dy = np.diff(y)
    step_m = np.hypot(dx, dy)
    step_m = step_m[ok]; dt = dt[ok]
    speed = step_m / dt

    disp_m = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    r_span = float(np.nanmax(np.hypot(x - x[0], y - y[0])) - np.nanmin(np.hypot(x - x[0], y - y[0])))
    med_speed = float(np.nanmedian(speed)) if speed.size else 0.0

    cam_ok = False
    cam_jitter = 0.0
    if cam_x is not None and cam_y is not None and len(cam_x) == len(tt):
        cx = cam_x; cy = cam_y
        m = np.isfinite(cx) & np.isfinite(cy)
        if np.sum(m) >= 3:
            dc = np.hypot(np.diff(cx[m]), np.diff(cy[m]))
            cam_jitter = float(np.nanmedian(dc)) if dc.size else 0.0
            cam_ok = True

    # “stationary” if it barely moved in map-space and speed is tiny;
    # optional pixel jitter gate catches “vibration-only” tracks.
    stationary_map = (disp_m < min_disp_m) and (r_span < min_r_span_m) and (med_speed < min_med_speed_mps)

    stationary_cam = cam_ok and (cam_jitter <= max_cam_jitter_px)

    return stationary_map and (stationary_cam or not cam_ok)



def compute_event_timestamp(samples: List[Sample], mask: np.ndarray, seg_s: int, seg_e: int) -> Optional[np.datetime64]:
    ts_all = np.array([s.ts for s in samples], dtype=object)
    ts_seg = ts_all[mask][seg_s:seg_e]
    finite_ts = [t for t in ts_seg if t is not None and not np.isnat(t)]
    if not finite_ts:
        return None
    arr = np.sort(np.array(finite_ts, dtype="datetime64[ms]"))
    return arr[len(arr) // 2]


def post_event_visibility_ok(
    *,
    samples: List[Sample],
    cam_x_all: np.ndarray,
    cam_y_all: np.ndarray,
    near_edge_all: np.ndarray,
    event_end_full_idx: int,
    min_post_event_frames: int,
) -> bool:
    N_full = len(samples)
    post = int(min_post_event_frames)
    post_start = event_end_full_idx + 1
    post_end = post_start + post
    if post_end > N_full:
        return False

    frames_all = np.array([(s.frame if s.frame is not None else -1) for s in samples], dtype=int)
    # Include the event endpoint: the first confirming observation must be the
    # very next frame, not a later reacquisition followed by consecutive frames.
    post_frames = frames_all[event_end_full_idx:post_end]
    if post_frames.size != post + 1 or np.any(post_frames < 0):
        return False
    if not np.all(np.diff(post_frames) == 1):
        return False

    post_cam_ok = np.isfinite(cam_x_all[post_start:post_end]) & np.isfinite(cam_y_all[post_start:post_end])
    if int(np.sum(post_cam_ok)) < post:
        return False

    post_visible = int(np.sum(~near_edge_all[post_start:post_end]))
    if post_visible < post:
        return False

    return True

def split_on_sustained_stop(
    tt: np.ndarray,
    v: np.ndarray,
    *,
    v_stop: float = 0.35,      # m/s (tune 0.25–0.5)
    stop_s: float = 1.5,       # seconds of continuous low speed to declare "stopped"
    fps: float = 15.0,
    min_len: int = 5,
):
    """
    Split segment when we observe a sustained stop. Returns list of (s,e) index ranges.
    This is the red-light jitter killer.
    """
    N = len(tt)
    if N < min_len:
        return []
    # Observations can be missing after tracking/ROI filtering. A count based
    # on nominal FPS does not measure the requested duration of a stop.
    below = np.isfinite(v) & (v <= v_stop)
    cuts = []
    i = 0
    while i < N:
        if not below[i]:
            i += 1
            continue
        j = i + 1
        while j < N and below[j]:
            j += 1
        # Stored observation times have six decimal places; allow their rounding.
        if j - i >= 3 and float(tt[j - 1] - tt[i]) >= stop_s - TIME_EPS_S:
            cuts.append(i)
        i = j

    segs = []
    s = 0
    for c in cuts:
        if c - s >= min_len:
            segs.append((s, c))
        s = c
    if N - s >= min_len:
        segs.append((s, N))
    return segs


def events_dedupe_key(ev: BrakingEvent, *, tol_s: float = 0.6) -> tuple:
    """
    Dedupe events coming from multiple passes (plausible segments + raw fallback).
    """
    return (ev.video, ev.track_id, int(round(ev.t_start / tol_s)), int(round(ev.t_end / tol_s)))


def merge_close_segments(segments, tt, max_gap_s=0.4, min_len=5):
    merged = []
    for start, end in segments:
        if merged and tt[start] - tt[merged[-1][1] - 1] <= max_gap_s:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(start, end) for start, end in merged if end - start >= min_len]



def _window_speed(t, x, y, start_a, end_a, start_b, end_b) -> float:
    a = (t >= start_a) & (t <= end_a)
    b = (t >= start_b) & (t <= end_b)
    if int(a.sum()) < 2 or int(b.sum()) < 2:
        return float("nan")
    dt = float(np.median(t[b]) - np.median(t[a]))
    if dt <= 0:
        return float("nan")
    return float(np.hypot(np.median(x[b]) - np.median(x[a]),
                          np.median(y[b]) - np.median(y[a])) / dt)


def independent_speed_drop(t, x, y, start, end, min_entry_speed, min_delta_v) -> bool:
    """Confirm slowdown from median positions outside the acceleration peak."""
    before = _window_speed(t, x, y, start - .9, start - .7, start - .4, start - .2)
    after = _window_speed(t, x, y, end + .2, end + .4, end + .7, end + .9)
    return bool(np.isfinite(before) and np.isfinite(after) and
                before >= min_entry_speed and before - after >= min_delta_v)


def sustained_approach_confirmed(t, r, start, end, min_distance) -> bool:
    """Reject box pulses that return to the same location over a longer baseline."""
    before = (t >= start - 3.0) & (t <= start - 1.5)
    after = (t >= end + 1.5) & (t <= end + 3.0)
    if int(before.sum()) < 3 or int(after.sum()) < 3:
        # Short tracks must still pass the required local motion checks.
        return True
    return float(np.median(r[before]) - np.median(r[after])) >= min_distance


def compute_braking_for_track(*, det_cfg=DetectorConfig(), unreliable_intervals=None, **kwargs) -> List[BrakingEvent]:
    """Measure short and gradual slowdowns without counting one brake twice."""
    if unreliable_intervals:
        from .quality import merge_intervals
        kwargs['unreliable_intervals'] = merge_intervals(unreliable_intervals)
    return _compute_with_scales(det_cfg=det_cfg, **kwargs)


def _compute_with_scales(*, det_cfg, **kwargs):
    if not det_cfg.multiscale:
        return _compute_braking_for_track(det_cfg=det_cfg, **kwargs)
    step = max(2, 2 * int(round(det_cfg.fps / 15.0)))
    events = []
    for window in (det_cfg.smoothing_window, det_cfg.smoothing_window + step,
                   det_cfg.smoothing_window + 2 * step):
        candidates = _compute_braking_for_track(
            det_cfg=replace(det_cfg, smoothing_window=window, multiscale=False), **kwargs)
        # Extra windows must add strong slowdowns, not multiply weak noise peaks.
        # The base window still handles partial speed reductions normally.
        events.extend(event for event in candidates
                      if window == det_cfg.smoothing_window or event.dv >= .5 * event.v_start)
    events.sort(key=lambda event: event.t_start)
    distinct = []
    for event in events:
        if distinct and event.t_start <= distinct[-1].t_end + .6:
            previous = distinct[-1]
            # Prefer supported duration to a brief noisy peak's larger deceleration.
            if (event.t_end - event.t_start, event.dv) > (previous.t_end - previous.t_start, previous.dv):
                distinct[-1] = event
        else:
            distinct.append(event)
    return sorted(distinct, key=lambda event: (event.avg_decel, event.dv), reverse=True)


def _compute_braking_for_track(
    *,
    geom: Geometry,
    video: str,
    track_id: int,
    samples: List[Sample],
    min_entry_speed: float,
    min_delta_v: float,
    accel_trigger: float,
    severe_thresh: float,
    moderate_thresh: float,
    mild_thresh: float,
    disable_window: bool = False,
    side_sign: float = 1.0,
    det_cfg: DetectorConfig = DetectorConfig(),
    seg_cfg: SegmentSplitterConfig = SegmentSplitterConfig(),
    edge_cfg: EdgeVetoConfig = EdgeVetoConfig(),
    unreliable_intervals=None,
) -> List[BrakingEvent]:
    if not samples:
        return []
    # Validate the track in one NumPy operation, preserving first-observation
    # precedence for duplicate timestamps and the established time ordering.
    valid = np.isfinite([(sample.secs, sample.x_m, sample.y_m) for sample in samples]).all(axis=1)
    unique = {}
    for sample, usable in zip(samples, valid):
        if usable:
            unique.setdefault(sample.secs, sample)
    samples = sorted(unique.values(), key=lambda sample: sample.secs)
    observed_samples = samples
    observed_t = np.array([s.secs for s in observed_samples], dtype=float)
    observed_x = np.array([s.x_m for s in observed_samples], dtype=float)
    observed_y = np.array([s.y_m for s in observed_samples], dtype=float)
    filtered_x, filtered_y = rolling_position_median(observed_t, observed_x, observed_y)
    # Smooth the calculation only: keep all times, frames and raw observations.
    samples = [sample if sample.x_m == x and sample.y_m == y
               else replace(sample, x_m=float(x), y_m=float(y))
               for sample, x, y in zip(samples, filtered_x, filtered_y)]
    if len(samples) < 5:
        return []
    dbg = DebugGate(video, track_id)

    cx, cy = geom.stopbar_center
    t_all = np.array([s.secs for s in samples], dtype=float)
    x_all = np.array([s.x_m for s in samples], dtype=float)
    y_all = np.array([s.y_m for s in samples], dtype=float)

    cam_x_all = np.array([s.cam_x if s.cam_x is not None else np.nan for s in samples], dtype=float)
    cam_y_all = np.array([s.cam_y if s.cam_y is not None else np.nan for s in samples], dtype=float)

    r_all = np.hypot(x_all - cx, y_all - cy)
    motion_spans = split_on_motion_jumps(
        observed_t, observed_x, observed_y, max_speed=max(seg_cfg.v_max_near, seg_cfg.v_max_far), min_len=1,
    )
    motion_group = np.empty(len(t_all), dtype=int)
    for group, (start, end) in enumerate(motion_spans):
        motion_group[start:end] = group

    # full-track edge proximity
    w = int(edge_cfg.frame_w)
    h = int(edge_cfg.frame_h)
    m = int(edge_cfg.edge_margin_px)
    observed_cam_x = np.array([s.cam_x if s.cam_x is not None else np.nan for s in observed_samples])
    observed_cam_y = np.array([s.cam_y if s.cam_y is not None else np.nan for s in observed_samples])
    observed_near_edge = (
        (observed_cam_x <= m) | (observed_cam_x >= w - 1 - m) |
        (observed_cam_y <= m) | (observed_cam_y >= h - 1 - m)
    )
    near_edge_all = (
        np.isfinite(cam_x_all) & np.isfinite(cam_y_all) &
        (
            (cam_x_all <= m) | (cam_x_all >= (w - 1 - m)) |
            (cam_y_all <= m) | (cam_y_all >= (h - 1 - m))
        )
    )
    N_full = len(samples)

    mask_window = np.ones_like(r_all, dtype=bool) if disable_window else (r_all <= geom.braking_window_m)

    dx = geom.divider_p2[0] - geom.divider_p1[0]
    dy = geom.divider_p2[1] - geom.divider_p1[1]
    side_vals_all = (dx * (observed_y - geom.divider_p1[1])
                     - dy * (observed_x - geom.divider_p1[0]))
    den = float(np.hypot(dx, dy)) + 1e-9
    signed_dist_m_all = side_vals_all / den
    mask_side = (signed_dist_m_all * side_sign) > float(det_cfg.divider_buffer_m)

    if dbg.enabled:
        dbg.log("MASK_COUNTS",
                "N_full", len(mask_side),
                "mask_side", int(mask_side.sum()),
                "mask_window", int(mask_window.sum()))
        dbg.log("SIDE_DIST_STATS",
                "signed_p05", float(np.nanpercentile(signed_dist_m_all, 5)),
                "signed_p50", float(np.nanpercentile(signed_dist_m_all, 50)),
                "signed_p95", float(np.nanpercentile(signed_dist_m_all, 95)))


    mask = mask_window & mask_side
    if int(mask.sum()) < 3:
        dbg_drop(dbg, "mask<3", mask_sum=int(mask.sum()), mask_window=int(mask_window.sum()), mask_side=int(mask_side.sum()))
        return []
    mask_idx = np.flatnonzero(mask)

    t = t_all[mask]; x = x_all[mask]; y = y_all[mask]; r = r_all[mask]; side_vals = side_vals_all[mask]
    cam_x_masked = cam_x_all[mask]
    cam_y_masked = cam_y_all[mask]

    # --- existing: segments from plausibility splitter ---
    segments = split_into_plausible_segments(
        t, x, y, r, side_vals,
        braking_window_m=geom.braking_window_m,
        cfg=seg_cfg,
        video=video,
        track_id=track_id,
    )
    segments = merge_close_segments(segments, t, max_gap_s=0.4, min_len=5)

    # --- NEW: also consider "raw fallback" segments that keep ALL points ---
    # Split only on time gaps, so we don't merge disjoint chunks.
    fallback = split_on_motion_jumps(t, x, y, max_speed=max(seg_cfg.v_max_near, seg_cfg.v_max_far))
    group_cuts = np.r_[0, np.flatnonzero(np.diff(motion_group[mask_idx])) + 1, len(t)]
    fallback = [(max(s, a), min(e, b)) for s, e in fallback
                for a, b in zip(group_cuts[:-1], group_cuts[1:])
                if min(e, b) - max(s, a) >= 5]

    # Combine (plausible + raw fallback). We'll dedupe events later.
    # Plausibility fragments must also respect hard continuity boundaries.
    all_segments = [(max(s, a), min(e, b)) for s, e in segments for a, b in fallback
                    if min(e, b) - max(s, a) >= 5] + fallback
    # Plausibility and fallback often produce the exact same interval. Keep its
    # first occurrence rather than repeating all derivatives and candidate checks.
    all_segments = list(dict.fromkeys(all_segments))

    events: List[BrakingEvent] = []
    seen = set()
    event_segments = {}

    for seg_s, seg_e in all_segments:
        tt = t[seg_s:seg_e]
        xx = x[seg_s:seg_e]
        yy = y[seg_s:seg_e]
        rr = r[seg_s:seg_e]

        cam_x_seg = cam_x_masked[seg_s:seg_e]
        cam_y_seg = cam_y_masked[seg_s:seg_e]

        # If it's wholly stationary, no braking event here (but we also split stops below)
        if len(tt) < 5:
            continue
        if float(tt[-1] - tt[0]) + TIME_EPS_S < float(det_cfg.min_duration):
            continue


        # --- velocity/accel as before (radial) ---
        v_raw = -np.gradient(rr, tt)
        v = smooth_1d(v_raw, det_cfg.smoothing_window)
        v = np.where(np.isfinite(v), np.clip(v, -5.0, 40.0), np.nan)

        # --- true map speed (m/s): invariant to stopbar geometry ---
        vx_map = np.gradient(xx, tt)
        vy_map = np.gradient(yy, tt)
        # Cancel position jitter while velocity still has a direction. Averaging
        # magnitudes first turns lateral jitter into a positive speed bias,
        # inflating exit speed and hiding real slowdowns and stops.
        v_map = np.hypot(smooth_1d(vx_map, det_cfg.smoothing_window),
                         smooth_1d(vy_map, det_cfg.smoothing_window))
        v_map = np.where(np.isfinite(v_map), np.clip(v_map, 0.0, 40.0), np.nan)


        # Radial acceleration can reflect a changing direction to the stop bar.
        # Confirm candidate deceleration in the same map speed used for severity.
        a_map = smooth_1d(np.gradient(v_map, tt), det_cfg.smoothing_window)
        a_raw = np.gradient(v, tt)
        a = smooth_1d(a_raw, det_cfg.smoothing_window)

        # --- NEW: split this segment at sustained stops (red-light dwell) ---
        sub_segs = split_on_sustained_stop(
            tt, np.clip(v, 0.0, None),  # stop detection should use nonnegative speed
            v_stop=0.35,
            stop_s=1.5,
            fps=float(det_cfg.fps),
            min_len=5,
        )
        if not sub_segs:
            sub_segs = [(0, len(tt))]

        for sub_s, sub_e in sub_segs:
            ttt = tt[sub_s:sub_e]
            xxx = xx[sub_s:sub_e]
            yyy = yy[sub_s:sub_e]
            rrr = rr[sub_s:sub_e]
            vv  = v[sub_s:sub_e]
            aa  = a[sub_s:sub_e]

            if len(ttt) < 5:
                continue
            if float(ttt[-1] - ttt[0]) + TIME_EPS_S < float(det_cfg.min_duration):
                continue

            # Skip truly stationary subsegments (this is now safer because stop-tail is isolated)
            cam_x_sub = cam_x_seg[sub_s:sub_e] if cam_x_seg is not None else None
            cam_y_sub = cam_y_seg[sub_s:sub_e] if cam_y_seg is not None else None
            if segment_is_stationary(
                ttt, xxx, yyy, cam_x_sub, cam_y_sub,
                min_disp_m=1.0,
                min_r_span_m=0.8,
                min_med_speed_mps=0.5,
                max_cam_jitter_px=2.5,
            ):
                continue

            # Keep your "approaching" guards (still useful to reject sideways junk)
            if not segment_is_approaching(
                rrr,
                min_approach_m=det_cfg.seg_min_approach_m,
                max_move_away_m=det_cfg.seg_max_move_away_m,
            ):
                continue

            candidates = pick_brake_runs(
                tt=ttt, v=vv, a=aa,
                accel_trigger=accel_trigger,
                min_delta_v=min_delta_v,
                min_entry_speed=min_entry_speed,
                dbg=dbg,
                keep_thr_frac=det_cfg.keep_thr_frac,
            )
            if not candidates:
                continue

            for best in candidates:
                # Convert best indices back into tt indices for this subsegment
                ev_i0 = sub_s + best.ev_i0
                ev_i1 = sub_s + best.ev_i1

                t_start = float(tt[ev_i0])
                t_end = float(tt[ev_i1])
                if (t_end - t_start) + TIME_EPS_S < float(det_cfg.min_duration):
                    continue

                rr_evt = rr[ev_i0:ev_i1 + 1]
                if not segment_is_approaching(
                    rr_evt,
                    min_approach_m=det_cfg.evt_min_approach_m,
                    max_move_away_m=det_cfg.evt_max_move_away_m,
                ):
                    continue

                a_slice = a[ev_i0:ev_i1 + 1]
                if a_slice.size == 0 or not np.any(np.isfinite(a_slice)):
                    continue
                a_robust = float(np.nanpercentile(a_slice, 5))
                robust_frac = 0.85
                if a_robust > -robust_frac * accel_trigger:
                    continue

                # peak expand logic uses "a" indexes, unchanged
                i0 = ev_i0 + int(np.nanargmin(a[ev_i0:ev_i1 + 1]))
                keep_thr = -float(det_cfg.keep_thr_frac) * float(accel_trigger)

                L = i0
                while L > sub_s and np.isfinite(a[L]) and a[L] <= keep_thr:
                    L -= 1
                R = i0
                while R < sub_e - 1 and np.isfinite(a[R]) and a[R] <= keep_thr:
                    R += 1

                # A radial peak alone is not braking. The true speed must also
                # decelerate within these boundaries, rather than in later frames
                # borrowed by the entry/exit speed-estimation windows.
                if float(np.nanpercentile(a_map[L:R + 1], 5)) > -mild_thresh:
                    continue

                # All evidence and exported boundaries must describe the same
                # interval; peak expansion can move both ends of the candidate.
                t_start = float(tt[L])
                t_end = float(tt[R])
                if unreliable_intervals:
                    from .quality import motion_evidence_overlaps
                    if motion_evidence_overlaps(tt,L,R,det_cfg.smoothing_window,unreliable_intervals):
                        dbg_drop(dbg,"image_supported_box_shift",t_start=t_start,t_end=t_end)
                        continue
                if t_end - t_start + TIME_EPS_S < float(det_cfg.min_duration):
                    continue

                # Report and cap radial acceleration over the exported interval.
                a_slice = a[L:R + 1]
                if not np.any(np.isfinite(a_slice)):
                    continue
                a_min = float(np.nanpercentile(a_slice, 5))
                if a_min < -G_STD:
                    continue

                # how far away was it

                ev_k = (L + R) // 2

                x_evt = float(xx[ev_k])
                y_evt = float(yy[ev_k])
                r_evt = float(rr[ev_k])

                cx_evt = float(cam_x_seg[ev_k])
                cy_evt = float(cam_y_seg[ev_k])

                if not (np.isfinite(cx_evt) and np.isfinite(cy_evt)):
                    edge_dist_px = float("nan")
                else:
                    edge_dist_px = float(min(
                        cx_evt, (w - 1) - cx_evt,
                        cy_evt, (h - 1) - cy_evt
                    ))

                if r_evt > det_cfg.max_event_distance_m:
                    dbg_drop(dbg, "evt_too_far_r", r_evt=r_evt)
                    continue


                if dbg.enabled:
                    dbg.log("EV_POS",
                            "t", float(tt[ev_k]),
                            "map", (x_evt, y_evt),
                            "r", r_evt,
                            "cam", (cx_evt, cy_evt),
                            "edge_dist_px", edge_dist_px)



                evt_frames = (R - L + 1)
                if evt_frames < int(det_cfg.min_event_frames):
                    continue
                # The selection mask must not join selected observations across
                # a trustworthy excursion onto the opposite divider side.
                event_start_full_idx = int(mask_idx[seg_s + L])
                event_end_full_idx = int(mask_idx[seg_s + R])
                if np.any(signed_dist_m_all[event_start_full_idx:event_end_full_idx + 1] * side_sign <= 0):
                    continue

                # robust entry/exit speeds around the event — use TRUE speed, not radial
                k_pre  = 5
                k_post = 8

                # Stop cuts separate candidate searches, not the motion evidence.
                # Include the following stopped observations when estimating exit
                # speed; tt is already bounded by the same continuous identity.
                pre0 = max(sub_s, L - k_pre)
                pre1 = L + 1
                post0 = R
                post1 = min(len(tt), R + 1 + k_post)

                v_entry = float(np.nanmedian(v_map[pre0:pre1]))
                v_exit  = float(np.nanmedian(v_map[post0:post1]))

                if dbg.enabled:
                    v_entry_rad = float(np.nanmedian(np.clip(v[pre0:pre1], 0.0, None)))
                    v_exit_rad  = float(np.nanmedian(np.clip(v[post0:post1], 0.0, None)))
                    dbg.log("EV_SPEEDS_MAP", "v_entry", v_entry, "v_exit", v_exit,
                            "| radial", v_entry_rad, v_exit_rad)

                if not np.isfinite(v_entry) or not np.isfinite(v_exit):
                    dbg_drop(dbg, "nonfinite_speed", v_entry=v_entry, v_exit=v_exit)
                    continue

                if v_entry < float(min_entry_speed):
                    dbg_drop(dbg, "evt_entry_too_slow", v_entry=v_entry)
                    continue

                # Use the full mapped track here: the side/window mask can hide
                # the return half of a stationary vehicle's bounding-box pulse.
                motion_start, motion_end = motion_spans[motion_group[mask_idx[seg_s + ev_i0]]]
                if t_start - 0.9 < t_all[motion_start] or t_end + 0.9 > t_all[motion_end - 1]:
                    # Independent entry/exit evidence must belong to the same
                    # uninterrupted identity, even when a jump fell outside the ROI.
                    continue
                before = (t_all >= t_start - 0.8) & (t_all <= t_start - 0.2)
                after = (t_all >= t_end + 0.2) & (t_all <= t_end + 0.8)
                if int(before.sum()) < 3 or int(after.sum()) < 3:
                    continue
                net_approach = float(np.median(r_all[before]) - np.median(r_all[after]))
                if net_approach < max(0.5, 0.4 * v_entry):
                    continue
                if not sustained_approach_confirmed(
                    t_all[motion_start:motion_end], r_all[motion_start:motion_end],
                    t_start, t_end, max(0.5, 0.4 * v_entry)
                ):
                    continue

                # Confirm the local speed drop using longer, independent portions
                # of the same track. One-frame footpoint jitter cannot supply both.
                # Also retain the original observations: dropping spikes can
                # selectively change the median and manufacture a speed drop.
                if not independent_speed_drop(
                    observed_t, observed_x, observed_y, t_start, t_end,
                    min_entry_speed, min_delta_v,
                ):
                    continue
                pre_motion = _window_speed(t_all, x_all, y_all,
                                           t_start - 0.9, t_start - 0.7,
                                           t_start - 0.4, t_start - 0.2)
                post_motion = _window_speed(t_all, x_all, y_all,
                                            t_end + 0.2, t_end + 0.4,
                                            t_end + 0.7, t_end + 0.9)
                if (not np.isfinite(pre_motion) or not np.isfinite(post_motion) or
                        pre_motion < min_entry_speed or
                        pre_motion - post_motion < min_delta_v or
                        (det_cfg.require_stop and (post_motion > 1.0 or post_motion > 0.6 * pre_motion))):
                    continue

                dv_evt = max(0.0, v_entry - v_exit)
                if dv_evt < float(min_delta_v):
                    dbg_drop(dbg, "dv_evt<min", dv_evt=dv_evt, min_delta_v=min_delta_v)
                    continue

                # stoplike must be based on TRUE speed
                if det_cfg.require_stop and v_exit > 0.7:
                    dbg_drop(dbg, "evt_not_stoplike_map", v_exit=v_exit)
                    continue

                min_slowdown_frac = 0.50
                if det_cfg.require_stop and v_exit > (1.0 - min_slowdown_frac) * v_entry:
                    dbg_drop(dbg, "not_enough_slowdown_map", v_entry=v_entry, v_exit=v_exit, dv_evt=dv_evt)
                    continue


                dt_evt = float(tt[R] - tt[L])
                dr_evt = float(rr[L] - rr[R])

                if dr_evt < -float(det_cfg.max_move_away_evt):
                    continue
                if dr_evt < float(det_cfg.min_dr_evt):
                    continue

                # Classify the slowdown over its braking interval, as the desktop
                # detector does. The speed-estimation windows include cruising
                # and stopped frames; adding those times dilutes deceleration.
                avg_decel = dv_evt / max(dt_evt, 1e-6)
                if avg_decel > G_STD:
                    continue

                SEVERE_MIN_ENTRY = 4.0      # m/s
                MODERATE_MIN_ENTRY = 2.0    # m/s

                if avg_decel >= severe_thresh and v_entry >= SEVERE_MIN_ENTRY:
                    severity = "severe"
                elif avg_decel >= moderate_thresh and v_entry >= MODERATE_MIN_ENTRY:
                    severity = "moderate"
                elif avg_decel >= mild_thresh:
                    severity = "mild"
                else:
                    continue

                full_i_evt = int(mask_idx[seg_s + ev_k])
                event_ts = samples[full_i_evt].ts

                event_end_full_idx = int(mask_idx[seg_s + R])  # note: ev_i1 is within [seg_s, seg_e)
                observed_end_idx = event_end_full_idx

                if not post_event_visibility_ok(
                    samples=observed_samples,
                    cam_x_all=observed_cam_x,
                    cam_y_all=observed_cam_y,
                    near_edge_all=observed_near_edge,
                    event_end_full_idx=observed_end_idx,
                    min_post_event_frames=edge_cfg.min_post_event_frames,
                ):
                    continue

                tail = int(edge_cfg.edge_tail_frames)
                ends_near_end = (len(observed_samples) - 1 - observed_end_idx) <= tail
                if ends_near_end:
                    tail_start = max(0, len(observed_samples) - tail)
                    tail_edge_frac = float(np.mean(observed_near_edge[tail_start:]))
                    post_start = observed_end_idx + 1
                    post_end = post_start + int(edge_cfg.min_post_event_frames)
                    post_visible = int(np.sum(~observed_near_edge[post_start:post_end]))
                    if tail_edge_frac >= float(edge_cfg.edge_tail_edge_frac) and post_visible < int(edge_cfg.min_post_event_frames):
                        continue

                cls = samples[0].cls
                ev = BrakingEvent(
                    intersection_id=geom.intersection_id,
                    approach_id=geom.approach_id,
                    video=video,
                    track_id=track_id,
                    cls=cls,
                    t_start=float(tt[L]),
                    t_end=float(tt[R]),
                    r_start=float(rr[L]),
                    r_end=float(rr[R]),
                    v_start=float(v_entry),
                    v_end=float(v_exit),
                    dv=float(dv_evt),
                    a_min=float(a_min),
                    avg_decel=float(avg_decel),
                    severity=severity,
                    event_ts=event_ts,
                    x_evt=x_evt,
                    y_evt=y_evt,
                    cam_x_evt=cx_evt,
                    cam_y_evt=cy_evt,
                    edge_dist_px=edge_dist_px,
                )

                key = events_dedupe_key(ev, tol_s=0.6)
                if key in seen:
                    continue
                seen.add(key)
                events.append(ev)
                event_segments[id(ev)] = (seg_s, seg_e, sub_s, sub_e)

    if not events:
        return []
    events.sort(key=lambda ev: ev.t_start)
    distinct = []
    for ev in events:
        if distinct and ev.t_start <= distinct[-1].t_end + 0.6:
            old = distinct[-1]
            if (ev.dv, ev.t_end - ev.t_start) > (old.dv, old.t_end - old.t_start):
                distinct[-1] = ev
        else:
            distinct.append(ev)
    # Like the reference tool, retain the strongest brake per stop segment.
    # Select after validation so a rejected box pulse cannot hide a valid brake.
    best_by_segment = {}
    score = lambda event: (event.avg_decel, event.dv, -(event.t_end - event.t_start))
    for ev in distinct:
        group = event_segments[id(ev)]
        old = best_by_segment.get(group)
        if old is None or score(ev) > score(old):
            best_by_segment[group] = ev
    distinct = list(best_by_segment.values())
    distinct.sort(key=lambda ev: (ev.avg_decel, ev.dv), reverse=True)
    return distinct
