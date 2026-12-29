import json
from pathlib import Path
import tempfile
import unittest

from braking.boxes import BoxEvidenceWriter, load_event_boxes
from braking.snapshot import attach_event_boxes, event_snapshot
from braking.track import Sample


class EventBoxesTests(unittest.TestCase):
    def test_exact_track_and_frame_boxes_are_added_to_position_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "boxes.jsonl.gz"
            writer = BoxEvidenceWriter(path, video="hash__clip.mp4", intersection_id=6,
                                       fps=10, frame_width=100, frame_height=60)
            writer.record(10, [7, 8], [[10, 10, 30, 30], [50, 10, 70, 30]])
            writer.record(12, [7], [[12, 10, 32, 30]])
            writer.record(13, [8], [[51, 10, 71, 30]])
            reference = {**writer.finish(), "job_attempt": 4}

            event = type("Event", (), {"t_start": 1.0, "t_end": 1.2, "track_id": 7})()
            run = [Sample(secs=i / 10, x_m=float(i), y_m=2, cls="car",
                          frame=i, cam_x=float(i + 10), cam_y=30)
                   for i in (10, 11, 12, 13)]
            event.trajectory_snapshot = event_snapshot(
                event, run, corrected=True, fps=10, frame_width=100, frame_height=60)
            attach_event_boxes([event], reference, video="hash__clip.mp4",
                               intersection_id=6, fps=10, frame_width=100, frame_height=60)
            saved = json.loads(event.trajectory_snapshot)
            self.assertEqual([p[0] for p in saved["points"]], [10, 11, 12, 13])
            self.assertEqual(saved["boxes"], [[10, 10, 10, 30, 30], [12, 12, 10, 32, 30]])
            self.assertEqual(saved["provenance"]["box_evidence_sha256"], reference["sha256"])
            self.assertEqual(saved["provenance"]["box_job_attempt"], 4)

            with self.assertRaisesRegex(ValueError, "does not match this recording"):
                load_event_boxes(reference, video="other.mp4", intersection_id=6,
                                 fps=10, frame_width=100, frame_height=60, wanted={(7, 10)})
            with path.open("ab") as output:
                output.write(b"changed")
            with self.assertRaisesRegex(ValueError, "has changed since tracking"):
                load_event_boxes(reference, video="hash__clip.mp4", intersection_id=6,
                                 fps=10, frame_width=100, frame_height=60, wanted={(7, 10)})


if __name__ == "__main__":
    unittest.main()
