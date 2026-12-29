import json
import unittest

from braking.snapshot import event_snapshot
from braking.track import Sample


class EventSnapshotTests(unittest.TestCase):
    def test_saves_only_observed_run_positions_and_provenance(self):
        event = type("Event", (), {"t_start": 4.0, "t_end": 4.2})()
        run = [Sample(secs=i / 10, x_m=float(i), y_m=2.0, cls="car",
                      frame=i, cam_x=float(i + 20), cam_y=30.0)
               for i in (0, 10, 39, 40, 42, 71, 80)]
        saved = json.loads(event_snapshot(
            event, run, corrected=True, fps=10, frame_width=100, frame_height=60,
            provenance={"job_attempt": 2, "calibration": "map-hash", "evidence_sha256": "file-hash"},
        ))
        self.assertEqual([point[0] for point in saved["points"]], [10, 39, 40, 42, 71])
        self.assertEqual(saved["points"][2], [40, 4.0, 60.0, 30.0, 40.0, 2.0])
        self.assertEqual(saved["source"], "cotracker3")
        self.assertEqual(saved["provenance"]["evidence_sha256"], "file-hash")
        raw = json.loads(event_snapshot(event, run, corrected=False, fps=10,
                                        frame_width=100, frame_height=60,
                                        provenance=saved["provenance"]))
        self.assertEqual(raw["source"], "box")
        self.assertNotIn("evidence_sha256", raw["provenance"])


if __name__ == "__main__":
    unittest.main()
