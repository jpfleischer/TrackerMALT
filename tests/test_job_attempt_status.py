"""Delayed messages must not overwrite another attempt's status or provenance."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException
from services import jobs_store as store
from routers import jobs


class JobAttemptStatusTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        upload = patch.object(jobs, 'UPLOAD_DIR', root)
        upload.start()
        self.addCleanup(upload.stop)
        self.db = patch.object(store, 'DB_PATH', root / 'jobs.sqlite3')
        self.db.start()
        self.addCleanup(self.db.stop)
        store.initialize()
        self.source = root / 'source.mp4'
        self.source.touch()
        store.create_job('job', 'source.mp4', str(self.source), '6', approach_id='East_Bound')
        self.marker = patch.object(jobs, 'cancel_marker', return_value=root / 'cancel')
        self.marker.start()
        self.addCleanup(self.marker.stop)

    def status(self, status='done', attempt=1, **extra):
        return store.apply_event(dict(job_id='job', status=status, attempt=attempt, **extra))

    def test_old_retry_status_cannot_change_any_new_attempt_fields(self):
        store.update_job('job', 'failed', 'original failure')
        current = store.retry_job('job')
        for status in ('processing', 'done', 'failed', 'rejected', 'cancelled'):
            self.assertFalse(self.status(status, 1, worker_id='old', output_path='old.mp4',
                calibration={'tag':'old'}, processing={'braking':{'code':'old'}}, error='old'))
            self.assertEqual(store.get_job('job'), current)
        self.assertTrue(self.status('processing', 2, worker_id='current'))
        self.assertTrue(self.status('done', 2, output_path='current.mp4'))
        self.assertEqual(store.get_job('job')['output_path'], 'current.mp4')

    def test_untagged_compatibility_is_limited_to_first_attempt(self):
        self.assertTrue(store.apply_event({'job_id':'job','status':'failed'}))
        current = store.retry_job('job')
        self.assertFalse(store.apply_event({'job_id':'job','status':'done'}))
        self.assertEqual(store.get_job('job'), current)
        for bad in (None, True, 0, -1, 1.0, '2', 2**63):
            self.assertFalse(self.status('done', bad))

    def test_terminal_and_cancellation_states_do_not_regress(self):
        store.update_job('job', 'cancelling', 'requested cancellation')
        self.assertFalse(self.status('processing'))
        self.assertEqual(store.get_job('job')['status'], 'cancelling')
        self.assertTrue(self.status('cancelled'))
        completed = store.get_job('job')
        self.assertFalse(self.status('done'))
        self.assertEqual(store.get_job('job'), completed)
        self.assertFalse(self.status('queued'))

    def test_conditional_write_checks_attempt_and_status_inside_sql(self):
        store.update_job('job', 'failed', 'failed')
        current = store.retry_job('job')
        self.assertFalse(store.update_job('job', 'done', 'stale', expected_attempt=1))
        self.assertFalse(store.update_job('job', 'done', 'wrong status',
                         expected_attempt=2, expected_statuses=('processing',)))
        self.assertEqual(store.get_job('job'), current)

    def test_only_one_concurrent_retry_can_advance_a_terminal_job(self):
        store.update_job('job', 'failed', 'failed')
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: store.retry_job('job'), range(2)))
        self.assertEqual(sum(r is not None for r in results), 1)
        self.assertEqual(store.get_job('job')['attempt'], 2)
        self.assertIsNone(store.retry_job('job'))

    def test_recalculation_advances_generation_and_publishes_it(self):
        store.update_job('job', 'done', 'previous result')
        with patch.object(jobs, 'publish_job') as publish:
            queued = jobs.recalculate_braking('job', .25, .6, None)
        self.assertEqual(queued['attempt'], 2)
        self.assertEqual(publish.call_args.args[0]['attempt'], 2)
        self.assertFalse(self.status('done', 1))
        with self.assertRaises(HTTPException):
            jobs.recalculate_braking('job', .25, .6, None)
        self.assertTrue(self.status('processing', 2))
        self.assertTrue(self.status('done', 2))

    def test_full_tracking_requeues_a_completed_recording(self):
        store.update_job('job', 'done', 'previous result', calibration={'tag': 'original', 'fingerprint': 'completed'},
                         braking_only=1)
        with patch.object(jobs, 'publish_job') as publish:
            queued = jobs.recalculate_braking('job', .25, .6, None, True)
        self.assertEqual(queued['attempt'], 2)
        self.assertFalse(queued['braking_only'])
        self.assertEqual(queued['calibration'], {'tag': 'original'})
        self.assertEqual(publish.call_args.args[0]['calibration'], {'tag': 'original'})
        self.assertTrue(self.status('failed', 2))
        retried = store.retry_job('job')
        self.assertFalse(retried['braking_only'])
        self.assertNotIn('fingerprint', retried['calibration'])

    def test_queue_failure_restores_result_without_reusing_a_generation(self):
        store.update_job('job', 'done', 'previous result', completed_at='original-time',
                         calibration={'tag':'original'})
        with patch.object(jobs, 'publish_job', side_effect=RuntimeError('queue unavailable')):
            with self.assertRaises(HTTPException) as error:
                jobs.recalculate_braking('job', .3, .7, None)
        self.assertEqual(error.exception.status_code, 503)
        job = store.get_job('job')
        self.assertEqual((job['status'],job['attempt'],job['completed_at']), ('done',2,'original-time'))
        self.assertEqual(job['calibration'], {'tag':'original'})
        self.assertFalse(self.status('done', 1))
        with patch.object(jobs, 'publish_job'):
            self.assertEqual(jobs.recalculate_braking('job', .25, .6, None)['attempt'], 3)

    def test_free_text_logs_cannot_finish_jobs_by_filename(self):
        for text in ('[ULTRA] Done source.mp4', 'Missing file inside container source.mp4',
                     'Dropping source.mp4 day/night', 'source.mp4 start time unknown',
                     'Skipping source.mp4 already in ClickHouse'):
            before = store.get_job('job')
            jobs.update_job_from_log(text)
            self.assertEqual(store.get_job('job'), before)

    def test_queue_error_cannot_roll_back_work_already_accepted_by_worker(self):
        store.update_job('job', 'done', 'previous result')
        def publish(job):
            self.assertTrue(self.status('processing', job['attempt'], worker_id='current'))
            raise RuntimeError('connection lost after publish')
        with patch.object(jobs, 'publish_job', side_effect=publish):
            response = jobs.recalculate_braking('job', .25, .6, None)
            self.assertEqual(response['status'], 'processing')
        job = store.get_job('job')
        self.assertEqual((job['attempt'],job['status'],job['worker_id']), (2,'processing','current'))

    def test_structured_listener_applies_only_the_current_attempt(self):
        import json
        store.update_job('job', 'failed', 'failed')
        store.retry_job('job')
        for attempt in (1, 2):
            jobs.update_job_from_log(json.dumps(dict(type='trackermalt.job_status',
                job_id='job',status='processing',attempt=attempt,worker_id=str(attempt))))
        self.assertEqual(store.get_job('job')['worker_id'], '2')


if __name__ == '__main__':
    unittest.main()
