import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.job_recording_clock import reported_start_time, with_recording_clock


class JobRecordingClockTests(unittest.TestCase):
    def test_reads_only_matching_video_timestamp_cache(self):
        digest = 'a' * 64
        job = {'filename': 'traffic.mp4', 'content_sha256': digest}
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ', VIDEO_BASE_DIR=directory):
            cache = Path(directory) / 'state' / 'timestamps' / f'{digest[:16]}__traffic.mp4.json'
            cache.parent.mkdir(parents=True)
            cache.write_text(json.dumps({'content_sha256': digest, 'start_time': '2025-02-13T05:50:34'}))
            self.assertEqual(reported_start_time(job), '2025-02-13 05:50:34')
            self.assertEqual(with_recording_clock(job)['reported_start_time'], '2025-02-13 05:50:34')
            self.assertNotIn('reported_start_time', job)
            cache.write_text(json.dumps({'content_sha256': 'b' * 64, 'start_time': '2025-02-13T05:50:34'}))
            self.assertIsNone(reported_start_time(job))
            cache.write_text('{')
            self.assertIsNone(reported_start_time(job))


if __name__ == '__main__':
    unittest.main()
