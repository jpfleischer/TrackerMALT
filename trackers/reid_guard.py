"""Keep BoT-SORT running when Ultralytics supplies misaligned ReID features."""

import numpy as np


def install_reid_feature_guard(model, logger):
    """Use box association for one bad feature frame, then restore ReID."""
    callbacks = model.callbacks["on_predict_postprocess_end"]
    tracker_index = next((i for i, callback in enumerate(callbacks)
                          if getattr(getattr(callback, "func", callback), "__name__", "") == "on_predict_postprocess_end"
                          and getattr(getattr(callback, "func", callback), "__module__", "") == "ultralytics.trackers.track"), None)
    if tracker_index is None:
        raise RuntimeError("Could not locate the BoT-SORT callback")
    disabled = {}
    guarded_distances = {}

    def guard_distances(tracker):
        if id(tracker) in guarded_distances or not callable(getattr(tracker, "get_dists", None)):
            return
        original = tracker.get_dists
        had_override = "get_dists" in vars(tracker)
        prior_override = vars(tracker).get("get_dists")

        def get_dists(tracks, detections):
            if not tracker.args.with_reid or tracker.encoder is None:
                return original(tracks, detections)
            feature_tracks = [i for i, track in enumerate(tracks) if track.smooth_feat is not None]
            feature_detections = [i for i, detection in enumerate(detections)
                                  if detection.curr_feat is not None]
            if len(feature_tracks) == len(tracks) and len(feature_detections) == len(detections):
                return original(tracks, detections)

            # A frame without aligned features can initialize a track with no
            # embedding. Keep native ReID costs for the other pairs and use
            # BoT-SORT's box costs for pairs involving that track. On a later
            # box match, BOTrack.update can attach a fresh embedding to it.
            from ultralytics.trackers.utils import matching

            distances = matching.iou_distance(tracks, detections)
            if tracker.args.fuse_score:
                distances = matching.fuse_score(distances, detections)
            if feature_tracks and feature_detections:
                reid_distances = original(
                    [tracks[i] for i in feature_tracks],
                    [detections[i] for i in feature_detections],
                )
                distances[np.ix_(feature_tracks, feature_detections)] = reid_distances
            return distances

        tracker.get_dists = get_dists
        guarded_distances[id(tracker)] = (tracker, had_override, prior_override)

    def before_tracking(predictor):
        disabled.clear()
        stream = predictor.dataset.mode == "stream"
        for i, result in enumerate(predictor.results):
            tracker = predictor.trackers[i if stream else 0]
            if tracker.args.with_reid:
                guard_distances(tracker)
            features = getattr(result, "feats", None)
            boxes = result.obb if predictor.args.task == "obb" else result.boxes
            box_count = len(boxes) if boxes is not None else 0
            if features is None or len(features) == box_count:
                continue
            # The upstream tracker indexes features with a detection mask. A
            # mismatched count raises before association, losing the whole job.
            result.feats = None
            if tracker.args.with_reid and id(tracker) not in disabled:
                disabled[id(tracker)] = (tracker, tracker.args.with_reid)
                tracker.args.with_reid = False
            logger.warning("ReID feature count %d differs from %d detections; using box association for this frame",
                           len(features), box_count)

    def after_tracking(_predictor):
        for tracker, previous in disabled.values():
            tracker.args.with_reid = previous
        disabled.clear()

    callbacks.insert(tracker_index, before_tracking)
    callbacks.insert(tracker_index + 2, after_tracking)

    def remove():
        after_tracking(None)
        for tracker, had_override, prior_override in guarded_distances.values():
            if had_override:
                tracker.get_dists = prior_override
            else:
                del tracker.get_dists
        guarded_distances.clear()
        callbacks.remove(before_tracking)
        callbacks.remove(after_tracking)

    return remove
