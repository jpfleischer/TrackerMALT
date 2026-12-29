"""Expose stage progress without altering active jobs or guessing corrupt timestamps."""
import datetime as dt
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from services.job_progress import current_motion_progress, with_job_progress


class JobProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root
        job_root = root / 'job'
        job_root.mkdir()
        self.source = root / 'source.mp4'
        self.previous = job_root / 'previous.mp4'
        self.previous.touch()
        started = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=10)
        os.utime(self.previous, (started.timestamp()-1, started.timestamp()-1))
        self.quality = job_root / 'quality.jsonl'
        self.header = dict(type='header', video='source.mp4', source=str(self.source), fps=15., frame_size=[1920,1080])
        self.quality.write_text(json.dumps(self.header) + '\n' + json.dumps({'frame': 20})+'\n'+ '{"frame":100')
        self.job = dict(id='job', attempt=2, status='processing', message='Tracking vehicles', path=str(self.source),
                        started_at=started.isoformat(), output_path=str(self.previous),
                        processing={'motion_quality': {'path': str(self.quality)}})
        env = patch.dict(os.environ, {'OUT_DIR': str(root)})
        env.start()
        self.addCleanup(env.stop)

    def test_prior_encoded_video_reference_and_live_complete_lines(self):
        with patch('services.job_progress.previous_video_frames', return_value=1000) as frames:
            result = current_motion_progress(self.job)
        self.assertEqual(result, dict(stage='tracking', frames=21, total_frames=1000,
                                      total_estimated=False, lower_bound=True))
        frames.assert_called_once()
        self.assertNotIn('progress', self.job)

    def test_missing_previous_output_and_footer(self):
        self.previous.unlink()
        self.assertIsNone(current_motion_progress(self.job)['total_frames'])
        self.quality.write_text(json.dumps(self.header)+'\n'+json.dumps({'type':'footer','complete':True})+'\n')
        self.assertEqual(current_motion_progress(self.job)['stage'], 'encoding')

    def test_old_or_unrelated_evidence_is_not_used(self):
        os.utime(self.quality, (1, 1))
        self.assertIsNone(current_motion_progress(self.job))
        self.job['processing']['motion_quality']['path'] = str(self.root/'unrelated.jsonl')
        self.assertIsNone(current_motion_progress(self.job))

    def test_worker_progress_matches_attempt_and_previous_total(self):
        self.job['processing']['progress'] = dict(attempt=2, stage='tracking', frames=123,
                                                  total_frames=999, total_estimated=True, lower_bound=False)
        with patch('services.job_progress.previous_video_frames', return_value=1000):
            result = with_job_progress(self.job)['progress']
        self.assertEqual(result['frames'], 123)
        self.assertEqual(result['total_frames'],1000)
        self.assertFalse(result['total_estimated'])
        self.job['attempt'] = 3
        with patch('services.job_progress.previous_video_frames', return_value=1000):
            self.assertEqual(with_job_progress(self.job)['progress']['frames'],21)


if __name__ == '__main__':
    unittest.main()
