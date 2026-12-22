import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from services import jobs_store


class StoredBrakingSettings(unittest.TestCase):
    def test_settings_survive_worker_events_and_retry(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs_store, "DB_PATH", Path(directory) / "jobs.sqlite3"):
            jobs_store.initialize()
            jobs_store.create_job("test", "video.mp4", "/tmp/video.mp4", "1", approach_id="camera")
            settings = {"accel_g": .3, "speed_drop": .7}
            calibration = {'tag':'cam_to_map_shifted','fingerprint':'test-version'}
            processing = {'tracking': {'model_sha256': 'original-weights', 'conf': .35}}
            jobs_store.update_job("test", "queued", "queued", braking_settings=settings, braking_only=1,
                                  output_path="/tmp/video_track_smooth.mp4")
            jobs_store.apply_event({"job_id": "test", "status": "processing", "calibration": calibration,
                                   "processing": processing})
            jobs_store.apply_event({"job_id": "test", "status": "failed"})
            retried = jobs_store.retry_job("test")
            self.assertEqual(retried["braking_settings"], settings)
            self.assertEqual(retried["braking_only"], 1)
            self.assertEqual(retried["output_path"], "/tmp/video_track_smooth.mp4")
            self.assertEqual(retried['calibration'],calibration)
            self.assertEqual(retried['processing'], processing)
            jobs_store.apply_event({'job_id':'test','status':'processing','attempt':2,
                                    'calibration':{'tag':calibration['tag']}})
            # Beginning a new tracking attempt retains its camera view but
            # removes the earlier completed-mapping fingerprint.
            self.assertEqual(jobs_store.get_job('test')['calibration'],{'tag':calibration['tag']})
