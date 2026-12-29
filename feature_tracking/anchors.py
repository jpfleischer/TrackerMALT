"""Estimate road-contact geometry from clear vehicle silhouettes and tracked features."""

import cv2
import numpy as np


def ground_point(mask, direction):
    # Approximate the visible front tire-side ground position from the lower silhouette.
    # These recordings approach the camera on a straight lane; the near front tire
    # is toward the trailing horizontal side of the lower contour.
    x0, y0, x1, y1 = np.rint(mask["det_box"]).astype(int)
    lo = np.array([x0 - 3, y0 - 3])
    area = np.zeros((max(y1 - y0 + 7, 1), max(x1 - x0 + 7, 1)), np.uint8)
    for poly in mask["polygons"]:
        cv2.fillPoly(area, [(np.array(poly) - lo).astype(np.int32)], 1)
    ys, xs = np.nonzero(area)
    if len(xs) < 5:
        return None
    lower = ys >= np.quantile(ys, 0.90)
    x = float(np.quantile(xs[lower], 0.25 if direction > 0 else 0.75))
    local = np.abs(xs - x) <= max(2, 0.10 * (x1 - x0))
    if local.sum() < 5:
        return None
    return np.array([x + lo[0], np.quantile(ys[local], 0.98) + lo[1]], float)


def clear_mask(mask):
    return (
        mask is not None
        and mask["width"] >= 35
        and mask["height"] >= 20
        and mask["confidence"] >= 0.60
        and mask["area_ratio"] >= 0.65
        and mask["lower_overlap"] <= 0.15
    )


def select_anchor_proposals(rows, points, valid, first):
    direction = np.sign(rows[-1]["box_point"][0] - rows[0]["box_point"][0])
    candidates = {}
    for row in rows:
        m = row["mask"]
        i = row["frame"] - first
        if m is None or i < 0 or i >= len(points) or valid[i].sum() < 6:
            continue
        if not clear_mask(m):
            continue
        p = ground_point(m, direction)
        if p is not None:
            candidates[i] = p
    stable = {}
    # Reconcile a short window of clear mask anchors using measured feature motion.
    for i, p in candidates.items():
        others = []
        for k in range(max(0, i - 2), min(len(points), i + 3)):
            if k not in candidates:
                continue
            visible = valid[i] & valid[k]
            if visible.sum() < 6:
                continue
            delta = np.median(points[i, visible] - points[k, visible], axis=0)
            others.append(candidates[k] + delta)
        if len(others) < 3:
            continue
        center = np.median(others, axis=0)
        if np.median(np.linalg.norm(np.array(others) - center, axis=1)) <= 2.5:
            stable[i] = center
    # Prefer a large spatial separation to estimate the geometry, requiring
    # persistent features covering both reference frames and all intervening frames.
    # Coverage is bounded by one. Examine pairs in descending spatial
    # separation and skip pairs that cannot beat the current score. Preserve
    # the original insertion-order tie break, including equal-score pairs.
    pairs = []
    for i, a in stable.items():
        for j, b in stable.items():
            if j - i < 15:
                continue
            dist = np.linalg.norm(b - a)
            if dist >= 40:
                pairs.append((dist, len(pairs), i, j, a, b))
    pairs.sort(key=lambda pair: -pair[0])
    best = None
    best_order = None
    for dist, order, i, j, a, b in pairs:
        if best is not None and dist < best[0]:
            break
        cohort = valid[i] & valid[j]
        if cohort.sum() < 6:
            continue
        motion = points[j] - points[i]
        denom = np.linalg.norm(motion, axis=1)
        ratio = complex(*(b - a)) / np.where(
            denom > 1e-6, motion[:, 0] + 1j * motion[:, 1], 1 + 0j
        )
        use = (
            cohort
            & (np.abs(ratio) > 0.5)
            & (np.abs(ratio) < 1.5)
            & (np.abs(np.angle(ratio)) < np.deg2rad(15))
        )
        if use.sum() < 6:
            continue
        coverage = np.mean((valid[:, use].sum(axis=1) >= 6))
        score = dist * coverage
        if best is None or score > best[0] or (score == best[0] and order < best_order):
            best = (score, i, j, a, b, use, ratio)
            best_order = order
    proposals = np.full(points.shape, np.nan)
    detail = {
        "candidate_frames": len(candidates),
        "stable_frames": len(stable),
        "anchors": None,
    }
    if best is None:
        return proposals, detail, stable
    _, i, j, a, b, use, ratio = best
    for f in range(len(points)):
        ok = use & valid[f]
        motion = points[f, ok] - points[i, ok]
        shift = (motion[:, 0] + 1j * motion[:, 1]) * ratio[ok]
        proposals[f, ok] = a + np.c_[shift.real, shift.imag]
    detail.update(
        anchors=[first + i, first + j],
        anchor_positions=[a.tolist(), b.tolist()],
        features=int(use.sum()),
    )
    return proposals, detail, stable


def select_anchors(rows, points, valid, first):
    proposals, detail, stable = select_anchor_proposals(rows, points, valid, first)
    p = np.full((len(points), 2), np.nan)
    if detail["anchors"] is None:
        return p, detail, stable
    i, j = np.asarray(detail["anchors"]) - first
    for f, proposed in enumerate(proposals):
        eligible = proposed[np.isfinite(proposed).all(axis=1)]
        if len(eligible) < 6:
            continue
        estimate = np.median(eligible, axis=0)
        spread = np.median(np.linalg.norm(eligible - estimate, axis=1))
        if (f < i or f > j) and spread > 3.0:
            continue
        p[f] = estimate
    return p, detail, stable
