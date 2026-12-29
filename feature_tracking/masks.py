"""Associate independent segmentation masks with tracked vehicle identities."""

import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    intersection = np.maximum(
        0,
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2]),
    ).prod(axis=2)
    area_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / np.maximum(
        area_a[:, None] + area_b[None, :] - intersection, 1e-8
    )


def match_masks(f, tracked, result, *, native_masks=False):
    """Return independently associated mask geometry for each tracked vehicle."""
    matched = {}
    if not tracked:
        return matched
    if result.boxes is None or not len(result.boxes) or result.masks is None:
        return {
            str(t["id"]): {
                "frame": f,
                "box_point": t["footpoint"],
                "raw_box": t["raw_box"],
                "confidence": t["confidence"],
                "mask": None,
            }
            for t in tracked
        }
    r = result
    raw = np.array([t["raw_box"] for t in tracked])
    det = r.boxes.xyxy.cpu().numpy()
    confidences = r.boxes.conf.cpu().numpy()
    matrix = iou(raw, det)
    match_a, match_b = linear_sum_assignment(-matrix)
    matches = {int(i): int(j) for i, j in zip(match_a, match_b)}
    for i, t in enumerate(tracked):
        tid = str(t["id"])
        item = {
            "frame": f,
            "box_point": t["footpoint"],
            "raw_box": t["raw_box"],
            "confidence": t["confidence"],
            "mask": None,
        }
        matched[tid] = item
        if i not in matches:
            continue
        j = matches[i]
        score = matrix[i, j]
        # Association must be geometrically plausible and unambiguous in both directions.
        alternatives = np.delete(matrix[i], j)
        competitors = np.delete(matrix[:, j], i)
        if (
            score < 0.60
            or (alternatives.size and score - alternatives.max() < 0.08)
            or (competitors.size and score - competitors.max() < 0.08)
        ):
            continue
        x0, y0, x1, y1 = det[j]
        w = x1 - x0
        h = y1 - y0
        if w <= 0 or h <= 0:
            continue
        mask_data = r.masks.data[j]
        left = top = 0
        # The pinned native-mask predictor clips the mask to its detection box.
        # Read that support (plus a border) rather than copying millions of zeros.
        if native_masks and tuple(mask_data.shape) == tuple(r.orig_shape):
            mask_height, mask_width = mask_data.shape
            left = max(0, math.floor(x0) - 1)
            top = max(0, math.floor(y0) - 1)
            right = min(mask_width, math.ceil(x1) + 1)
            bottom_edge = min(mask_height, math.ceil(y1) + 1)
            mask_data = mask_data[top:bottom_edge, left:right]
        mask = mask_data.cpu().numpy().astype(np.uint8, copy=False)
        ys, xs = np.nonzero(mask)
        if len(xs) < 40:
            continue
        xs += left
        ys += top
        lower = ys >= np.quantile(ys, 0.90)
        bottom = ys >= np.quantile(ys, 0.97)
        # The lower interior region is used to avoid isolated mask pixels.
        point = [float(np.median(xs[bottom])), float(np.quantile(ys, 0.99))]
        # A separate occluder check examines boxes overlapping the lower third.
        lower_rect = np.array([x0, y0 + 2 * h / 3, x1, y1])
        other = np.delete(det, j, axis=0)
        overlap = np.maximum(
            0,
            np.minimum(lower_rect[2:], other[:, 2:])
            - np.maximum(lower_rect[:2], other[:, :2]),
        ).prod(axis=1) / max(w * h / 3, 1)
        # Only objects whose image bottoms extend to or below this vehicle's lower region.
        foreground = other[:, 3] >= y1 - 0.1 * h
        lower_overlap = float(overlap[foreground].max()) if foreground.any() else 0.0
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(left, top)
        )
        polygons = [
            cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2).tolist()
            for c in contours
            if cv2.contourArea(c) >= 4
        ]
        item["mask"] = {
            "iou": float(score),
            "confidence": float(confidences[j]),
            "point": point,
            "lower_median": [float(np.median(xs[lower])), float(np.quantile(ys, 0.98))],
            "area_ratio": float(len(xs) / (w * h)),
            "width": float(w),
            "height": float(h),
            "lower_overlap": lower_overlap,
            "polygons": polygons,
            "det_box": det[j].tolist(),
        }
    return matched
