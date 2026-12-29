"""Road-coordinate feature agreement and shared-feature displacement."""

import cv2
import numpy as np
from affine import Affine


def project(points, cal):
    """Vectorized form of the calibrated camera-to-road point projection."""
    H = np.asarray(cal["h_values"], dtype=float).reshape(3, 3)
    transform = Affine(*cal["transform"])
    width, height = cal.get("frame_size", [1920, 1080])
    if min(width, height) <= 0:
        raise ValueError("Valid source frame dimensions are required")
    points = np.asarray(points, dtype=float)
    x = points[..., 0] * 1280.0 / width
    y = points[..., 1] * 720.0 / height
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        denominator = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        px = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / denominator
        py = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / denominator
        mx, my = transform * (px, py)
        road = np.stack((mx, my), axis=-1) * cal["unit_scale"]
    invalid = (
        ~np.isfinite(points).all(axis=-1)
        | ~np.isfinite(road).all(axis=-1)
        | (denominator == 0)
    )
    road[invalid] = np.nan
    return road


def metric_positions(
    proposals,
    world,
    detail,
    first,
    median_limit,
    tail_limit=None,
    persistent=False,
    screen_all=False,
):
    result = np.full((len(proposals), 2), np.nan)
    stats = np.full((len(proposals), 5), np.nan)
    if detail["anchors"] is None:
        return result, stats
    i, j = np.asarray(detail["anchors"]) - first
    # A fixed cohort after the final reference removes position jumps caused by
    # changing which points enter the median. Offline visibility is known for the whole clip.
    fixed = np.isfinite(world[j:]).all(axis=2).all(axis=0)
    for f, (image, road) in enumerate(zip(proposals, world)):
        valid = np.isfinite(road).all(axis=1)
        if valid.sum() < 6:
            continue
        estimate = np.median(image[valid], axis=0)
        center = np.median(road[valid], axis=0)
        err = np.linalg.norm(road[valid] - center, axis=1)
        median = float(np.median(err))
        q90 = float(np.quantile(err, 0.90))
        stats[f] = [valid.sum(), median, q90, np.nan, np.nan]
        if screen_all or f < i or f > j:
            if median > median_limit or (tail_limit is not None and q90 > tail_limit):
                continue
        if persistent and f > j and fixed.sum() >= 6:
            selected = valid & fixed
            if selected.sum() < 6:
                continue
            fixed_center = np.median(road[selected], axis=0)
            # Agreement with all available features guards against a biased cohort.
            if np.linalg.norm(fixed_center - center) > median_limit:
                continue
            estimate = np.median(image[selected], axis=0)
            stats[f, 3] = selected.sum()
            stats[f, 4] = np.linalg.norm(fixed_center - center)
        result[f] = estimate
    return result, stats


def unproject(points, cal):
    H = np.asarray(cal["h_values"]).reshape(3, 3)
    transform = Affine(*cal["transform"])
    out = np.full(points.shape, np.nan)
    ok = np.isfinite(points).all(axis=1)
    raster = np.asarray([~transform * tuple(p / cal["unit_scale"]) for p in points[ok]])
    if len(raster):
        out[ok] = cv2.perspectiveTransform(raster[None], np.linalg.inv(H))[0] * [
            cal.get("frame_size", [1920, 1080])[0] / 1280,
            cal.get("frame_size", [1920, 1080])[1] / 720,
        ]
    return out


def fit_relative(base, observed, anchors, weight):
    """Fit robust shared-feature displacements, within available contiguous runs."""
    output = np.full_like(base, np.nan)
    valid = np.isfinite(base).all(axis=1)
    ids = np.flatnonzero(valid)
    for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
        if len(run) == 0:
            continue
        if len(run) < 2:
            output[run] = base[run]
            continue
        lo, hi = run[0], run[-1] + 1
        origin = base[lo]
        p = base[run] - origin
        n = len(run)
        edges = []
        deltas = []
        confidence = []
        for j in range(lo, hi):
            for lag in (1, 5, 15):
                i = j - lag
                if i < lo:
                    continue
                good = np.isfinite(observed[i]).all(axis=1) & np.isfinite(
                    observed[j]
                ).all(axis=1)
                if good.sum() < 6:
                    continue
                motion = observed[j, good] - observed[i, good]
                center = np.median(motion, axis=0)
                spread = np.median(np.linalg.norm(motion - center, axis=1))
                if spread > 0.15:
                    continue
                row = np.zeros(n)
                row[i - lo] = -1
                row[j - lo] = 1
                edges.append(row)
                deltas.append(center)
                confidence.append(min(1.0, 0.03 / max(spread, 1e-6)))
        if not edges:
            output[run] = base[run]
            continue
        A = np.array(edges)
        D = np.array(deltas)
        confidence = np.array(confidence)
        x = p.copy()
        fixed = np.isin(run, anchors)
        fixed_values = p[fixed]
        # Hold the two observed reference positions exactly. Other absolute observations
        # discourage accumulated displacement drift but permit the common-feature motion to dominate.
        free = ~fixed
        if not free.any():
            output[run] = base[run]
            continue
        for _ in range(10):
            bw = np.minimum(1.0, 0.15 / np.maximum(1e-9, np.linalg.norm(x - p, axis=1)))
            fw = (
                weight
                * confidence
                * np.minimum(
                    1.0, 0.03 / np.maximum(1e-9, np.linalg.norm(A @ x - D, axis=1))
                )
            )
            M = np.diag(bw) + A.T @ (fw[:, None] * A)
            rhs = bw[:, None] * p + A.T @ (fw[:, None] * D)
            new = x.copy()
            new[fixed] = fixed_values
            new[free] = np.linalg.solve(
                M[np.ix_(free, free)], rhs[free] - M[np.ix_(free, fixed)] @ fixed_values
            )
            if np.max(abs(new - x)) < 1e-5:
                x = new
                break
            x = new
        output[run] = x + origin
    return output


def estimate_metric_motion(proposals, detail, first, calibration):
    """Development candidate with a 0.25 m median agreement limit and relative weight 16."""
    world = project(proposals, calibration)
    base, statistics = metric_positions(proposals, world, detail, first, 0.25)
    anchors = np.asarray(detail["anchors"] or [], int) - first
    adjusted = fit_relative(project(base, calibration), world, anchors, 16)
    return unproject(adjusted, calibration), statistics
