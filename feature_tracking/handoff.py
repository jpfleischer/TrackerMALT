"""Calibrate additional feature tracks from overlapping measured vehicle positions."""

import cv2
import numpy as np


def transfer_features(points, valid, proposals, reference, project, max_rounds=3):
    """Use already positioned frames to calibrate points that remain visible later.

    Each newly calibrated feature must predict held-out overlap positions. A
    point with no observed overlap never receives a geometric reference.
    """
    output = proposals.copy()
    positioned = np.isfinite(output).all(axis=2).any(axis=0)
    transfers = []
    # The caller computes the initial reference and supplies a metric estimator
    # for recomputing it between rounds.
    for iteration in range(max_rounds):
        estimate = reference(output)
        reference_valid = np.isfinite(estimate).all(axis=1)
        if reference_valid.sum() < 15:
            break
        accepted = []
        for n in np.flatnonzero(~positioned):
            overlap = np.flatnonzero(valid[:, n] & reference_valid)
            # Separate physically disconnected overlaps; use the largest span.
            runs = np.split(overlap, np.flatnonzero(np.diff(overlap) > 5) + 1)
            runs = [
                r
                for r in runs
                if len(r) >= 15
                and np.linalg.norm(estimate[r[-1]] - estimate[r[0]]) >= 40
            ]
            if not runs:
                continue
            use = max(
                runs, key=lambda r: np.linalg.norm(estimate[r[-1]] - estimate[r[0]])
            )
            # Require held-out timestamps throughout the overlap, including the
            # later portion where perspective begins changing.
            test = use[::3]
            train = np.setdiff1d(use, test)
            if len(train) < 10 or len(test) < 5:
                continue
            cv2.setRNGSeed(42)
            matrix, inliers = cv2.estimateAffinePartial2D(
                points[train, n],
                estimate[train],
                method=cv2.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=1000,
                confidence=0.99,
                refineIters=10,
            )
            if matrix is None or inliers is None or float(inliers.mean()) < 0.75:
                continue
            scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
            angle = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
            if not 0.5 < scale < 1.5 or abs(angle) >= 15:
                continue
            check = points[test, n] @ matrix[:, :2].T + matrix[:, 2]
            pixel_error = np.linalg.norm(check - estimate[test], axis=1)
            metric_error = np.linalg.norm(
                project(check) - project(estimate[test]), axis=1
            )
            if (
                np.median(pixel_error) > 2.5
                or np.quantile(pixel_error, 0.90) > 5
                or not np.isfinite(metric_error).all()
                or np.median(metric_error) > 0.15
                or np.quantile(metric_error, 0.90) > 0.30
            ):
                continue
            estimate_all = points[:, n] @ matrix[:, :2].T + matrix[:, 2]
            # Do not extrapolate backwards into a disconnected earlier segment.
            # Visibility and within-vehicle checks still apply individually.
            keep = valid[:, n].copy()
            keep[: use[0]] = False
            output[keep, n] = estimate_all[keep]
            accepted.append(n)
            transfers.append(
                {
                    "round": iteration + 1,
                    "feature": int(n),
                    "overlap": [int(use[0]), int(use[-1])],
                    "overlap_count": len(use),
                    "median_held_out_px": float(np.median(pixel_error)),
                    "median_held_out_m": float(np.median(metric_error)),
                    "max_frame": int(np.flatnonzero(keep)[-1]),
                }
            )
        if not accepted:
            break
        positioned[accepted] = True
    return output, transfers


def recover_isolated_measurements(base, world, project, unproject):
    """Recover a single rejected absolute estimate using measured motion on both sides."""
    road = project(base)
    available = np.isfinite(road).all(axis=1)
    restored = road.copy()
    recovered = []
    for i in range(1, len(road) - 1):
        if available[i] or not (available[i - 1] and available[i + 1]):
            continue
        common = np.isfinite(world[i - 1 : i + 2]).all(axis=(0, 2))
        if common.sum() < 6:
            continue
        left = world[i, common] - world[i - 1, common]
        right = world[i, common] - world[i + 1, common]
        dl, dr = np.median(left, axis=0), np.median(right, axis=0)
        if (
            max(
                np.median(np.linalg.norm(left - dl, axis=1)),
                np.median(np.linalg.norm(right - dr, axis=1)),
            )
            > 0.05
        ):
            continue
        a, b = road[i - 1] + dl, road[i + 1] + dr
        if np.linalg.norm(a - b) > 0.10:
            continue
        restored[i] = (a + b) / 2
        recovered.append(i)
    return unproject(restored), recovered


def estimate_handoff_motion(
    points, valid, proposals, detail, first, calibration, metric
):
    """Extend the calibrated cohort only when motion is lost despite visible points."""

    def project(p):
        return metric.project(p, calibration)

    def unproject(p):
        return metric.unproject(p, calibration)

    def reference(p):
        return metric.metric_positions(p, project(p), detail, first, 0.25)[0]

    support = np.isfinite(proposals).all(axis=2).sum(axis=1)
    output = proposals
    transfers = []
    if np.any((support < 6) & (valid.sum(axis=1) >= 6)):
        output, transfers = transfer_features(
            points, valid, proposals, reference, project
        )
    world = project(output)
    base, stats = metric.metric_positions(output, world, detail, first, 0.25)
    base, recovered = recover_isolated_measurements(base, world, project, unproject)
    anchors = np.asarray(detail["anchors"] or [], int) - first
    adjusted = metric.fit_relative(project(base), world, anchors, 16)
    return unproject(adjusted), output, stats, transfers, [first + i for i in recovered]
