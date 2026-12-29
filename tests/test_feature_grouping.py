"""Joint inference keeps each vehicle's geometry, identity and fallback independent."""

import unittest
from threading import Event
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np

from feature_tracking import pipeline


def rows(first, last, x):
    return [
        dict(
            frame=frame,
            box_point=[x + frame, 100.0],
            raw_box=[x + frame, 40.0, x + frame + 80.0, 100.0],
            mask=dict(
                width=80.0,
                height=60.0,
                confidence=0.9,
                area_ratio=0.9,
                lower_overlap=0.0,
            ),
        )
        for frame in range(first, last + 1)
    ]


class JointFeatureTests(unittest.TestCase):
    def setUp(self):
        self.calibration = {"frame_size": [1920, 1080]}
        self.left = rows(0, 99, 200)
        self.right = rows(5, 99, 250)

    def test_joint_plan_requires_temporal_and_spatial_overlap(self):
        self.assertIsNotNone(
            pipeline.joint_plan(self.left, self.right, self.calibration, 15.0)
        )
        self.assertIsNone(
            pipeline.joint_plan(self.left, rows(80, 150, 250), self.calibration, 15.0)
        )
        self.assertIsNone(
            pipeline.joint_plan(self.left, rows(5, 99, 1000), self.calibration, 15.0)
        )
        for row in self.right:
            row["mask"]["lower_overlap"] = 0.9
        self.assertIsNone(
            pipeline.joint_plan(self.left, self.right, self.calibration, 15.0)
        )

    def test_joint_inference_slices_each_vehicle_and_rejects_incomplete_result(self):
        plan = pipeline.joint_plan(self.left, self.right, self.calibration, 15.0)
        snapshots = {f: (np.zeros((2, 2, 3), np.uint8), {}) for f in range(100)}
        pts = np.zeros((100, 14, 2))
        pts[:, 6:] = 5
        visible = np.ones((100, 14), bool)
        with patch.object(
            pipeline,
            "queries_from_mask",
            side_effect=[np.zeros((6, 2)), np.zeros((8, 2))],
        ), patch.object(
            pipeline, "track_bidirectionally", return_value=(pts, visible)
        ) as infer, patch.object(
            pipeline,
            "measure_window",
            side_effect=[{"coverage": 100}, {"coverage": 94}],
        ) as measure:
            output = pipeline.recover_joint_windows(
                [self.left, self.right],
                plan,
                snapshots,
                self.calibration,
                Mock(),
                "cpu",
            )
        self.assertEqual(output, [{"coverage": 100}, None])
        infer.assert_called_once()
        first, second = measure.call_args_list
        self.assertEqual(first.args[1].shape, (100, 6, 2))
        self.assertEqual(second.args[1].shape, (95, 8, 2))
        np.testing.assert_allclose(second.args[1], 5.0)

    def test_native_mask_crop_preserves_full_frame_geometry(self):
        import torch
        from feature_tracking.masks import match_masks

        mask = torch.zeros((1, 64, 80), dtype=torch.uint8)
        mask[0, 12:42, 8:57] = 1
        mask[0, 34:42, 35:57] = 0
        box = [7.9, 11.8, 57.2, 42.1]
        result = SimpleNamespace(
            orig_shape=(64, 80), masks=SimpleNamespace(data=mask), boxes=Mock()
        )
        result.boxes.__len__ = Mock(return_value=1)
        result.boxes.xyxy = torch.tensor([box])
        result.boxes.conf = torch.tensor([0.95])
        tracked = [dict(id=1, raw_box=box, footpoint=[32.0, 42.0], confidence=0.95)]
        self.assertEqual(
            match_masks(0, tracked, result),
            match_masks(0, tracked, result, native_masks=True),
        )

    def test_background_recovery_owns_queued_images_and_preserves_result_order(self):
        engine = pipeline.FeatureRecovery(
            None,
            Mock(),
            self.calibration,
            15.0,
            {},
            "cpu",
            joint=False,
            background=True,
        )
        engine.snapshots = {f: (np.zeros((2, 2, 3), np.uint8), {}) for f in range(100)}
        started, release = Event(), Event()

        def recover(window, snapshots, *args):
            started.set()
            self.assertTrue(release.wait(5))
            self.assertTrue(all(row["frame"] in snapshots for row in window))
            return {
                "coverage": len(window),
                "first": window[0]["frame"],
                "last": window[-1]["frame"],
                "transferred_features": 0,
                "inference": "individual",
            }

        try:
            with patch.object(pipeline, "recover_window", side_effect=recover):
                engine._submit((("left", self.left, [0], 99),), None)
                self.assertTrue(started.wait(5))
                self.assertEqual(
                    engine.processed, 0, "producer waited for background inference"
                )
                engine._submit((("right", self.right, [0], 99),), None)
                engine.snapshots.clear()  # producer evicts the source images
                release.set()
                spans = engine.finish()
            self.assertEqual(list(spans), ["left", "right"])
            self.assertEqual(engine.processed, 2)
            self.assertIsNone(engine.executor)
        finally:
            release.set()
            engine.close()

    def test_background_failure_reaches_producer_and_closes_executor(self):
        engine = pipeline.FeatureRecovery(
            None,
            Mock(),
            self.calibration,
            15.0,
            {},
            "cpu",
            joint=False,
            background=True,
        )
        engine.snapshots = {f: (np.zeros((2, 2, 3), np.uint8), {}) for f in range(100)}
        try:
            with patch.object(
                pipeline, "recover_window", side_effect=ValueError("point model failed")
            ):
                engine._submit((("left", self.left, [0], 99),), None)
                with self.assertRaisesRegex(ValueError, "point model failed"):
                    engine.finish()
            self.assertIsNone(engine.executor)
            self.assertFalse(engine.snapshots)
        finally:
            engine.close()

    def test_pending_window_retains_images_until_group_deadline_and_falls_back(self):
        engine = pipeline.FeatureRecovery(
            None, Mock(), self.calibration, 15.0, {}, "cpu"
        )
        sample = {
            "id": "one",
            "raw_box": [1, 1, 10, 10],
            "footpoint": [5.5, 10],
            "confidence": 0.9,
        }
        image = np.zeros((16, 16, 3), np.uint8)

        def match(frame, tracked, prediction, **kwargs):
            return {
                "one": {
                    "frame": frame,
                    "raw_box": sample["raw_box"],
                    "box_point": sample["footpoint"],
                    "mask": None,
                }
            }

        def recover(window, snapshots, *args):
            # Window of 300 frames can be evaluated only while every original
            # image is still present, after the wait for a joint partner.
            self.assertTrue(all(row["frame"] in snapshots for row in window))
            return {
                "coverage": len(window),
                "first": window[0]["frame"],
                "last": window[-1]["frame"],
                "transferred_features": 0,
                "inference": "individual",
            }

        with patch.object(pipeline, "candidate_seeds", return_value=[0]), patch.object(
            pipeline, "match_masks", side_effect=match
        ), patch.object(pipeline, "recover_window", side_effect=recover) as individual:
            for f in range(pipeline.MAX_FRAMES + pipeline.GROUP_WAIT_FRAMES + 1):
                engine.observe(f, image, [sample], prediction=object())
            engine.finish()
        self.assertEqual(individual.call_count, 2)
        self.assertEqual(
            engine.reused_detections,
            pipeline.MAX_FRAMES + pipeline.GROUP_WAIT_FRAMES + 1,
        )
        self.assertEqual(engine.processed, 2)
        self.assertFalse(engine.snapshots)


if __name__ == "__main__":
    unittest.main()
