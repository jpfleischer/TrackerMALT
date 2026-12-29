"""The production feature evidence must preserve visibility gaps and raw observations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from braking import runner
from braking.geometry import Geometry
from braking.track import Sample
from feature_tracking.evidence import load_evidence, measurement_runs, write_evidence
from feature_tracking.metric import project, unproject


class FeatureMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.calibration = {
            "fingerprint": "fixture",
            "frame_size": [1280, 720],
            "h_values": np.eye(3).ravel().tolist(),
            "transform": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "unit_scale": 1.0,
        }
        self.samples = [
            Sample(i / 15, float(i), 10.0, "2", frame=i, cam_x=float(i), cam_y=10.0)
            for i in range(9)
        ]
        self.windows = [
            {
                "first": 2,
                "last": 6,
                "coverage": 4,
                "positions": [[2.0, 20.0], [3.0, 20.0], None, [5.0, 20.0], [6.0, 20.0]],
                "raw_points": [[float(i), 10.0] for i in range(2, 7)],
            }
        ]

    def test_persisted_measurements_split_missing_frames_and_preserve_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "measurements.json"
            reference = write_evidence(
                path,
                {"42": self.windows},
                video="clip",
                intersection_id="6",
                fps=15.0,
                calibration=self.calibration,
            )
            evidence = load_evidence(
                reference,
                video="clip",
                intersection_id="6",
                fps=15.0,
                calibration=self.calibration,
            )
            runs = measurement_runs(self.samples, evidence[42])
            self.assertEqual(
                [([s.frame for s in run], corrected) for run, corrected in runs],
                [([0, 1], False), ([2, 3], True), ([5, 6], True), ([7, 8], False)],
            )
            self.assertEqual(
                [s.y_m for run, corrected in runs if corrected for s in run], [20.0] * 4
            )
            self.assertEqual([s.y_m for s in self.samples], [10.0] * 9)
            self.assertIsNone(
                load_evidence(
                    reference,
                    video="clip",
                    intersection_id="6",
                    fps=15.0,
                    calibration={**self.calibration, "fingerprint": "changed"},
                )
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_evidence(
                    reference,
                    video="another",
                    intersection_id="6",
                    fps=15.0,
                    calibration=self.calibration,
                )
            self.samples[2].cam_x = 100.0
            with self.assertRaisesRegex(ValueError, "stored tracking observation"):
                measurement_runs(self.samples, evidence[42])
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed since tracking"):
                load_evidence(
                    reference,
                    video="clip",
                    intersection_id="6",
                    fps=15.0,
                    calibration=self.calibration,
                )

    def test_calibration_projection_uses_actual_camera_size(self):
        for width, height in [(1280, 720), (1920, 1080), (2560, 1440)]:
            calibration = {**self.calibration, "frame_size": [width, height]}
            point = np.array([[width / 2, height / 2]])
            road = project(point, calibration)
            np.testing.assert_allclose(road, [[640.0, 360.0]])
            np.testing.assert_allclose(unproject(road, calibration), point)

    def test_vector_projection_matches_single_point_projection(self):
        from affine import Affine
        from homography_store import project_camera_point

        H = np.array([[1.1, 0.2, 12.0], [-0.1, 0.8, 4.0], [0.0002, -0.001, 1.0]])
        transform = Affine(1.2, 0.1, 30.0, 0.3, -2.0, 50.0)
        calibration = {
            **self.calibration,
            "h_values": H.ravel().tolist(),
            "frame_size": [1920, 1080],
            "transform": list(transform)[:6],
            "unit_scale": 0.3048,
        }
        points = np.array(
            [[[40.0, 100.0], [1200.0, 500.0]], [[np.nan, 0.0], [100.0, 1000.0]]]
        )
        expected = np.full_like(points, np.nan)
        for index in np.ndindex(points.shape[:-1]):
            if np.isfinite(points[index]).all():
                x, y = points[index]
                expected[index] = project_camera_point(
                    H,
                    cam_x=x,
                    cam_y=y,
                    frame_width=1920,
                    frame_height=1080,
                    transform=transform,
                    unit_scale=0.3048,
                )[2:]
        np.testing.assert_array_equal(project(points, calibration), expected)

    def test_detector_uses_corrected_measurements_and_raw_motion_veto_only_for_raw(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            ref = write_evidence(
                Path(tmp) / "measurements.json",
                {"42": self.windows},
                video="clip",
                intersection_id="6",
                fps=15.0,
                calibration=self.calibration,
            )
            evidence = load_evidence(
                ref,
                video="clip",
                intersection_id="6",
                fps=15.0,
                calibration=self.calibration,
            )
        geom = Geometry("6", "East_Bound", (2.0, 0.0), 80.0, (0.0, -10.0), (0.0, 10.0))
        with patch.object(runner, "fetch_geometry", return_value=geom), patch.object(
            runner, "fetch_tracks", return_value={("clip", 42): self.samples}
        ), patch.object(
            runner, "compute_braking_for_track", return_value=[]
        ) as compute:
            runner.detect(
                None,
                video="clip",
                intersection_id="6",
                approach_id="East_Bound",
                feature_measurements=evidence,
                motion_quality={42: [(0.0, 0.1)]},
            )
        self.assertEqual(
            [c.kwargs["unreliable_intervals"] for c in compute.call_args_list],
            [[(0.0, 0.1)], None, None, [(0.0, 0.1)]],
        )
        self.assertEqual(
            [c.kwargs["track_id"] for c in compute.call_args_list], [42] * 4
        )
        self.assertEqual(
            [c.kwargs["samples"][0].y_m for c in compute.call_args_list],
            [10.0, 20.0, 20.0, 10.0],
        )


if __name__ == "__main__":
    unittest.main()
