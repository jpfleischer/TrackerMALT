"""Bounded, offline CoTracker vehicle measurement stage for full tracking jobs."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import nullcontext
import logging
import math
import time
from threading import Event

import cv2
import numpy as np

from . import metric
from .anchors import clear_mask, ground_point, select_anchor_proposals
from .handoff import estimate_handoff_motion
from .masks import match_masks

LOG = logging.getLogger(__name__)
MAX_FRAMES = 300
GROUP_WAIT_FRAMES = 60
MAX_IN_FLIGHT = 3
MAX_GROUP_CROP_SCALE = 1.8
MIN_COVERAGE = 0.90


def queries_from_mask(image, row, other_rows, crop, count=64):
    x0, y0, x1, y1 = crop
    origin = np.array([x0, y0])
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for polygon in row["mask"]["polygons"]:
        cv2.fillPoly(mask, [(np.asarray(polygon) - origin).astype(np.int32)], 255)
    for other in other_rows:
        if other is row or other["mask"] is None:
            continue
        for polygon in other["mask"]["polygons"]:
            cv2.fillPoly(mask, [(np.asarray(polygon) - origin).astype(np.int32)], 0)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    _, y, _, h = cv2.boundingRect(mask)
    mask[int(y + 0.75 * h) :] = 0
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, count, 0.01, 3, mask=mask)
    if corners is None or len(corners) < 6:
        return None
    return corners[:, 0] + origin


def track_direction(model, images, crop, queries, device, precision="fp32"):
    import torch

    x0, y0, x1, y1 = crop
    origin = np.array([x0, y0])
    rgb = np.stack([cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB) for im in images])
    video = (
        torch.from_numpy(rgb)
        .permute(0, 3, 1, 2)[None]
        .to(device=device, dtype=torch.float32)
    )
    prompts = np.column_stack([np.zeros(len(queries)), queries - origin]).astype(
        np.float32
    )
    mixed = (
        torch.autocast("cuda", dtype=torch.float16)
        if precision == "fp16" and torch.device(device).type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), mixed:
        points, visible = model(
            video, queries=torch.from_numpy(prompts)[None].to(device)
        )
    return points[0].float().cpu().numpy() + origin, visible[0].cpu().numpy().astype(
        bool
    )


def candidate_seeds(rows, fps):
    """Choose queries by geometry and visibility, independently of brake labels."""
    if len(rows) < 16:
        return []
    direction = np.sign(rows[-1]["box_point"][0] - rows[0]["box_point"][0])
    clear = [
        (i, ground_point(row["mask"], direction))
        for i, row in enumerate(rows)
        if clear_mask(row["mask"])
    ]
    clear = [(i, p) for i, p in clear if p is not None]
    if len(clear) < 2 or not any(
        j - i >= 15 and np.linalg.norm(b - a) >= 40 for i, a in clear for j, b in clear
    ):
        return []
    eligible = [
        i
        for i, row in enumerate(rows)
        if row["mask"] is not None
        and row["mask"]["width"] >= 35
        and row["mask"]["height"] >= 20
    ]
    if not eligible:
        return []
    # A larger partially visible body often yields more persistent feature tracks
    # than the initial distant silhouette. Backward tracking ties them to it.
    first_occluded = next(
        (
            i
            for i in range(clear[0][0] + 1, len(rows))
            if rows[i]["mask"] is None or rows[i]["mask"]["lower_overlap"] > 0.15
        ),
        None,
    )
    proposed = [round(0.265 * (len(rows) - 1)), len(rows) // 2, clear[-1][0]]
    if first_occluded is not None:
        # Select a large clear view shortly before foreground overlap starts,
        # allowing a margin for imprecise masks at its onset.
        before = [i for i, _ in clear if i < first_occluded]
        if before:
            proposed.insert(
                0,
                min(before, key=lambda i: abs(i - (first_occluded - round(0.5 * fps)))),
            )
        proposed.insert(1, first_occluded + round(2 * fps))
    seeds = []
    for desired in proposed:
        seed = min(eligible, key=lambda i: abs(i - desired))
        if seed not in seeds:
            seeds.append(seed)
    return seeds


def crop_for(boxes, frame_size):
    lo = np.maximum(np.floor(boxes[:, :2].min(axis=0) - 65).astype(int), 0)
    hi = np.minimum(np.ceil(boxes[:, 2:].max(axis=0) + 65).astype(int), frame_size)
    return np.r_[lo, hi].tolist()


def measure_window(rows, points, visible, calibration, seed, precision, inference):
    """Convert tracked points to the same calibrated, quality-gated road positions."""
    first = rows[0]["frame"]
    boxes = np.asarray([row["raw_box"] for row in rows])
    valid = visible & np.all(
        (points >= boxes[:, None, :2] - 4) & (points <= boxes[:, None, 2:] + 4), axis=2
    )
    proposals, detail, _ = select_anchor_proposals(rows, points, valid, first)
    if detail["anchors"] is None:
        return None
    corrected, _, _, transfers, recovered = estimate_handoff_motion(
        points, valid, proposals, detail, first, calibration, metric
    )
    supported = np.isfinite(corrected).all(axis=1)
    supported &= ((corrected >= 0) & (corrected < calibration["frame_size"])).all(
        axis=1
    )
    return {
        "first": first,
        "last": rows[-1]["frame"],
        "seed": seed,
        "anchors": detail["anchors"],
        "transferred_features": len(transfers),
        "relative_recoveries": recovered,
        "coverage": int(supported.sum()),
        "positions": [
            p.tolist() if ok else None for p, ok in zip(corrected, supported)
        ],
        "raw_points": [row["box_point"] for row in rows],
        "precision": precision,
        "inference": inference,
    }


def track_bidirectionally(
    point_model, images, seed, forward_crop, backward_crop, queries, device, precision
):
    points, visible = track_direction(
        point_model, images[seed:], forward_crop, queries, device, precision
    )
    if seed:
        backwards, seen = track_direction(
            point_model,
            images[: seed + 1][::-1],
            backward_crop,
            queries,
            device,
            precision,
        )
        points = np.concatenate([backwards[::-1][:-1], points])
        visible = np.concatenate([seen[::-1][:-1], visible])
    return points, visible


def recover_window(
    rows,
    snapshots,
    calibration,
    fps,
    point_model,
    device,
    should_cancel=None,
    precision="fp32",
    seeds=None,
):
    """Return a supported position series for a contiguous vehicle observation window."""
    import torch

    seeds = candidate_seeds(rows, fps) if seeds is None else list(seeds)
    if not seeds:
        return None
    first = rows[0]["frame"]
    boxes = np.asarray([row["raw_box"] for row in rows])
    frame_size = calibration["frame_size"]
    crop = crop_for(boxes, frame_size)
    images = [snapshots[row["frame"]][0] for row in rows]
    # Prefer a clear early view with enough actual texture for tracking.
    for i, row in enumerate(rows):
        if not clear_mask(row["mask"]):
            continue
        queries = queries_from_mask(
            images[i], row, snapshots[first + i][1].values(), crop, 48
        )
        if queries is not None and len(queries) >= 35:
            seeds = [i] + [seed for seed in seeds if seed != i]
            break
    else:
        # When every clear silhouette is too distant for a textured seed,
        # first try the later, larger body views used for feature transfer.
        seeds.sort(key=lambda i: clear_mask(rows[i]["mask"]))
    best = None
    for seed in seeds:
        if should_cancel:
            should_cancel()
        is_clear = clear_mask(rows[seed]["mask"])
        forward_crop = crop_for(boxes[seed:], frame_size) if is_clear else crop
        backward_crop = crop_for(boxes[: seed + 1], frame_size) if is_clear else crop
        queries = queries_from_mask(
            images[seed],
            rows[seed],
            snapshots[first + seed][1].values(),
            forward_crop,
            48 if is_clear else 64,
        )
        if queries is None:
            continue
        try:
            points, visible = track_bidirectionally(
                point_model,
                images,
                seed,
                forward_crop,
                backward_crop,
                queries,
                device,
                precision,
            )
        except torch.cuda.OutOfMemoryError:
            LOG.warning(
                "Insufficient GPU memory for feature window %s-%s at seed %s",
                first,
                rows[-1]["frame"],
                first + seed,
            )
            torch.cuda.empty_cache()
            continue
        result = measure_window(
            rows, points, visible, calibration, first + seed, precision, "individual"
        )
        if result is None or (
            best is not None and result["coverage"] <= best["coverage"]
        ):
            continue
        best = result
        if result["coverage"] >= math.ceil(0.98 * len(rows)) and all(
            p is not None for p in result["positions"][result["anchors"][0] - first :]
        ):
            break
    return (
        best
        if best is not None and best["coverage"] >= math.ceil(MIN_COVERAGE * len(rows))
        else None
    )


def joint_plan(left, right, calibration, fps):
    """Use a common clear seed only for nearby, substantially overlapping windows."""
    first = min(left[0]["frame"], right[0]["frame"])
    last = max(left[-1]["frame"], right[-1]["frame"])
    common_start = max(left[0]["frame"], right[0]["frame"])
    common_end = min(left[-1]["frame"], right[-1]["frame"])
    overlap = common_end - common_start + 1
    if last - first + 1 > MAX_FRAMES or overlap < 0.75 * max(len(left), len(right)):
        return None
    windows = (left, right)
    clear = [
        frame
        for frame in range(common_start, common_end + 1)
        if all(clear_mask(rows[frame - rows[0]["frame"]]["mask"]) for rows in windows)
    ]
    if not clear:
        return None
    seed = min(clear, key=lambda frame: abs(frame - (clear[-1] - round(0.5 * fps))))
    frame_size = calibration["frame_size"]
    boxes = [np.asarray([row["raw_box"] for row in rows]) for rows in windows]
    offsets = [seed - rows[0]["frame"] for rows in windows]
    forward = [b[offset:] for b, offset in zip(boxes, offsets)]
    backward = [b[: offset + 1] for b, offset in zip(boxes, offsets)]
    crops = []
    for direction in (forward, backward):
        shared = crop_for(np.concatenate(direction), frame_size)
        shared_size = np.asarray(shared[2:]) - shared[:2]
        for b in direction:
            individual = crop_for(b, frame_size)
            if np.any(
                shared_size
                > MAX_GROUP_CROP_SCALE * (np.asarray(individual[2:]) - individual[:2])
            ):
                return None
        crops.append(shared)
    return first, seed, last, crops[0], crops[1]


def recover_joint_windows(
    windows,
    plan,
    snapshots,
    calibration,
    point_model,
    device,
    should_cancel=None,
    precision="fp16",
):
    """Track two vehicles together, keeping each vehicle's geometry and visibility separate."""
    import torch

    first, seed, last, forward_crop, backward_crop = plan
    images = [snapshots[frame][0] for frame in range(first, last + 1)]
    groups = []
    for rows in windows:
        row = rows[seed - rows[0]["frame"]]
        queries = queries_from_mask(
            snapshots[seed][0], row, snapshots[seed][1].values(), forward_crop, 48
        )
        if queries is None:
            return [None, None]
        groups.append(queries)
    if should_cancel:
        should_cancel()
    try:
        points, visible = track_bidirectionally(
            point_model,
            images,
            seed - first,
            forward_crop,
            backward_crop,
            np.concatenate(groups),
            device,
            precision,
        )
    except torch.cuda.OutOfMemoryError:
        LOG.warning(
            "Joint feature window exceeded GPU memory; recovering vehicles separately"
        )
        torch.cuda.empty_cache()
        return [None, None]
    results = []
    offset = 0
    for rows, queries in zip(windows, groups):
        start = rows[0]["frame"] - first
        stop = start + len(rows)
        end = offset + len(queries)
        result = measure_window(
            rows,
            points[start:stop, offset:end],
            visible[start:stop, offset:end],
            calibration,
            seed,
            precision,
            "joint",
        )
        # Joint tracking is an optimization. If the shared crop loses any
        # measurements, try the original per-vehicle recovery for that vehicle.
        results.append(result if result and result["coverage"] == len(rows) else None)
        offset = end
    return results


class FeatureRecovery:
    """Bounded vehicle windows with a brief wait to group neighboring trajectories."""

    def __init__(
        self,
        segmenter,
        point_model,
        calibration,
        fps,
        settings,
        device,
        should_cancel=None,
        precision="fp16",
        joint=True,
        background=False,
    ):
        self.segmenter = segmenter
        self.point_model = point_model
        self.calibration = calibration
        self.fps = fps
        self.settings = settings
        self.device = device
        self.should_cancel = should_cancel
        self.precision = precision if str(device).startswith("cuda") else "fp32"
        self.joint = joint
        self.background = background
        self.stopping = Event()
        self.executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="feature-recovery")
            if background
            else None
        )
        self.in_flight = deque()
        self.max_in_flight = 0
        self.queue_wait_seconds = 0.0
        self.snapshots = {}
        self.frames = deque()
        self.active = {}
        self.pending = []
        self.spans = defaultdict(list)
        self.last_frame = -1
        self.processed = 0
        self.eligible = 0
        self.joint_pairs = 0
        self.joint_windows = 0
        self.reused_detections = 0
        self.independent_detections = 0

    def _complete(self, tid):
        rows = self.active.pop(tid)
        seeds = candidate_seeds(rows, self.fps)
        if seeds:
            self.eligible += 1
            self.pending.append((tid, rows, seeds, self.last_frame))

    def _store(self, tid, result):
        if result is not None:
            self.spans[tid].append(result)
            self.processed += 1
            if result["inference"] == "joint":
                self.joint_windows += 1
            LOG.info(
                "Feature recovery track=%s frames=%s-%s coverage=%s transfers=%s inference=%s",
                tid,
                result["first"],
                result["last"],
                result["coverage"],
                result["transferred_features"],
                result["inference"],
            )

    def _check_cancel(self):
        if self.stopping.is_set():
            raise RuntimeError("Feature recovery stopped")
        if self.should_cancel:
            self.should_cancel()

    def _individual(self, entry, snapshots):
        tid, rows, seeds, _ = entry
        result = recover_window(
            rows,
            snapshots,
            self.calibration,
            self.fps,
            self.point_model,
            self.device,
            self._check_cancel,
            self.precision,
            seeds,
        )
        return tid, result

    def _recover(self, entries, plan, snapshots):
        self._check_cancel()
        # CUDA device selection and autocast are thread-local. All point-model
        # work belongs to this thread/device; detector tensors never enter it.
        import torch

        device_context = (
            torch.cuda.device(self.device)
            if self.background and torch.device(self.device).type == "cuda"
            else nullcontext()
        )
        with device_context:
            if len(entries) == 1:
                return [self._individual(entries[0], snapshots)]
            results = recover_joint_windows(
                [entry[1] for entry in entries],
                plan,
                snapshots,
                self.calibration,
                self.point_model,
                self.device,
                self._check_cancel,
                self.precision,
            )
            return [
                (
                    self._individual(entry, snapshots)
                    if result is None
                    else (entry[0], result)
                )
                for entry, result in zip(entries, results)
            ]

    def _collect(self, block=False):
        # Preserve submission order even while detection advances. Only the
        # producer mutates the result dictionary and tracking state.
        while self.in_flight:
            future = self.in_flight[0]
            if not block and not future.done():
                break
            self._check_cancel()
            try:
                results = future.result(timeout=0.2)
            except TimeoutError:
                if future.done():
                    future.result()
                continue
            self.in_flight.popleft()
            for tid, result in results:
                self._store(tid, result)
            if block:
                break

    def _submit(self, entries, plan):
        if self.executor is None:
            for tid, result in self._recover(entries, plan, self.snapshots):
                self._store(tid, result)
            return
        self._collect()
        if len(self.in_flight) >= MAX_IN_FLIGHT:
            started = time.monotonic()
            self._collect(block=True)
            self.queue_wait_seconds += time.monotonic() - started
        first = min(entry[1][0]["frame"] for entry in entries)
        last = max(entry[1][-1]["frame"] for entry in entries)
        # Retain references to the immutable copied source images until the
        # background job completes, independently of producer eviction.
        snapshots = {frame: self.snapshots[frame] for frame in range(first, last + 1)}
        self.in_flight.append(
            self.executor.submit(self._recover, entries, plan, snapshots)
        )
        self.max_in_flight = max(self.max_in_flight, len(self.in_flight))

    def _drain(self, force=False):
        self._collect()
        wait = GROUP_WAIT_FRAMES if self.joint else 0
        while self.pending and (force or self.last_frame - self.pending[0][3] >= wait):
            entry = self.pending.pop(0)
            partner = None
            plan = None
            if self.joint:
                for i, other in enumerate(self.pending):
                    plan = joint_plan(entry[1], other[1], self.calibration, self.fps)
                    if plan is not None:
                        partner = self.pending.pop(i)
                        break
            if partner is None:
                self._submit([entry], None)
            else:
                self.joint_pairs += 1
                self._submit([entry, partner], plan)

    def observe(self, frame_index, frame, tracked, prediction=None):
        if frame_index != self.last_frame + 1:
            raise ValueError("Feature recovery requires sequential source frames")
        self.last_frame = frame_index
        ids = {str(row["id"]) for row in tracked}
        for tid in list(self.active):
            if tid not in ids:
                self._complete(tid)
        if tracked:
            if prediction is None:
                self.independent_detections += 1
                prediction = self.segmenter.predict(
                    frame, **self.settings, retina_masks=True, verbose=False
                )[0]
            else:
                self.reused_detections += 1
            rows = match_masks(frame_index, tracked, prediction, native_masks=True)
            self.snapshots[frame_index] = (frame.copy(), rows)
            self.frames.append(frame_index)
            for tid, row in rows.items():
                history = self.active.setdefault(tid, [])
                history.append(row)
                if len(history) >= MAX_FRAMES:
                    self._complete(tid)
        self._drain()
        # A pending window can require its oldest image until the grouping
        # deadline; drain all expired windows before evicting that image.
        limit = MAX_FRAMES + (GROUP_WAIT_FRAMES if self.joint else 0)
        while self.frames and self.frames[0] <= frame_index - limit:
            self.snapshots.pop(self.frames.popleft())

    def finish(self):
        try:
            for tid in list(self.active):
                self._complete(tid)
            self._drain(force=True)
            while self.in_flight:
                self._collect(block=True)
            return dict(self.spans)
        finally:
            self.close()

    def close(self):
        """Release pending image references and stop the inference thread on failure or cancellation."""
        self.stopping.set()
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
        self.in_flight.clear()
        self.snapshots.clear()
        self.frames.clear()
        self.pending.clear()
        self.active.clear()
