import logging
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from trackers.reid_guard import install_reid_feature_guard


class ReIDGuardTests(unittest.TestCase):
    def test_featureless_track_uses_boxes_until_it_gains_an_embedding(self):
        import numpy as np
        from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
        from ultralytics.trackers.utils import matching
        from ultralytics.utils import IterableSimpleNamespace, YAML

        config = YAML.load(Path(__file__).resolve().parents[1] / 'trackers/botsort_traffic.yaml')
        tracker = BOTSORT(IterableSimpleNamespace(**config))
        original_get_dists = tracker.get_dists
        no_feature = BOTrack(np.array([10., 10., 10., 10., 0.]), .9, 2)
        with_feature = BOTrack(np.array([30., 10., 10., 10., 1.]), .9, 2,
                               np.array([1., 0., 0.], dtype=np.float32))
        detection = BOTrack(np.array([10., 10., 10., 10., 2.]), .9, 2,
                            np.array([1., 0., 0.], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'XA must be a 2-dimensional array'):
            original_get_dists([no_feature], [detection])

        def tracker_callback(_predictor):
            pass
        tracker_callback.__name__ = 'on_predict_postprocess_end'
        tracker_callback.__module__ = 'ultralytics.trackers.track'
        callbacks = [partial(tracker_callback)]
        model = SimpleNamespace(callbacks={'on_predict_postprocess_end': callbacks})
        predictor = SimpleNamespace(
            results=[SimpleNamespace(feats=None, boxes=[], obb=None)],
            trackers=[tracker], args=SimpleNamespace(task='segment'),
            dataset=SimpleNamespace(mode='video'),
        )
        remove = install_reid_feature_guard(model, logging.getLogger(__name__))
        try:
            for callback in callbacks:
                callback(predictor)
            box_cost = matching.fuse_score(matching.iou_distance([no_feature], [detection]), [detection])
            np.testing.assert_allclose(tracker.get_dists([no_feature], [detection]), box_cost)
            mixed = tracker.get_dists([no_feature, with_feature], [detection])
            np.testing.assert_allclose(mixed[0], box_cost[0])
            np.testing.assert_allclose(mixed[1], original_get_dists([with_feature], [detection])[0])
            no_feature.update_features(detection.curr_feat.copy())
            self.assertIsNotNone(no_feature.smooth_feat)
            np.testing.assert_allclose(tracker.get_dists([no_feature], [detection]),
                                       original_get_dists([no_feature], [detection]))
        finally:
            remove()
        self.assertEqual(tracker.get_dists.__func__, original_get_dists.__func__)

    def test_bad_feature_count_uses_boxes_for_one_frame(self):
        def tracker_callback(predictor):
            seen.append((predictor.results[0].feats, tracker.args.with_reid))
        tracker_callback.__name__ = 'on_predict_postprocess_end'
        tracker_callback.__module__ = 'ultralytics.trackers.track'
        callbacks = [partial(tracker_callback)]
        model = SimpleNamespace(callbacks={'on_predict_postprocess_end': callbacks})
        tracker = SimpleNamespace(args=SimpleNamespace(with_reid=True))
        result = SimpleNamespace(feats=[1, 2, 3], boxes=[1, 2], obb=None)
        predictor = SimpleNamespace(results=[result], trackers=[tracker],
                                    args=SimpleNamespace(task='segment'),
                                    dataset=SimpleNamespace(mode='video'))
        seen = []
        remove = install_reid_feature_guard(model, logging.getLogger(__name__))
        for callback in callbacks:
            callback(predictor)
        self.assertEqual(seen, [(None, False)])
        self.assertTrue(tracker.args.with_reid)
        result.feats = [1, 2]
        for callback in callbacks:
            callback(predictor)
        self.assertEqual(seen[-1], ([1, 2], True))
        remove()
        self.assertEqual(len(callbacks), 1)
        self.assertIs(callbacks[0].func, tracker_callback)


if __name__ == '__main__':
    unittest.main()
