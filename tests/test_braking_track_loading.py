import json
import unittest
from unittest.mock import Mock
import numpy as np
from braking.track import fetch_tracks


class TrackLoadingTests(unittest.TestCase):
    def test_compact_rows_preserve_identity_order_precision_and_missing_values(self):
        rows = [["video", 12, .800001, "2025-02-13 12:30:00.800", "7", "2", 12.125, 44.75, 1.23456789, -9.87654321],
                ["video", 13, .866667, None, "7", "2", None, float('inf'), 1.2, -9.5]]
        ch = Mock(db="trajectories")
        ch._post_sql.return_value.iter_lines.return_value = [b"", *(json.dumps(row).encode() for row in rows)]
        tracks = fetch_tracks(ch, video_filter="video", intersection_id=6)
        self.assertEqual(list(tracks), [("video", 7)])
        first, second = tracks[("video", 7)]
        self.assertEqual((first.frame, first.secs, first.x_m, first.y_m, first.cls, first.cam_x, first.cam_y),
                         (12, .800001, 1.23456789, -9.87654321, "2", 12.125, 44.75))
        self.assertEqual(first.ts, np.datetime64("2025-02-13T12:30:00.800"))
        self.assertIsNone(second.ts)
        self.assertIsNone(second.cam_x)
        self.assertIsNone(second.cam_y)
        sql = ch._post_sql.call_args.args[0]
        self.assertIn("FORMAT JSONCompactEachRow", sql)
        self.assertIn("ORDER BY video, track_id, frame", sql)
