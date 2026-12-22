"""Cancellation signals and state transitions belong to a single attempt."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException
from routers import jobs
from services import jobs_store as store


class JobCancellationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.control = self.root / 'control'
        self.control.mkdir()
        for module, name, value in ((store,'DB_PATH',self.root/'jobs.sqlite3'),
                                     (jobs,'UPLOAD_DIR',self.root),(jobs,'CONTROL_DIR',self.control)):
            patched = patch.object(module,name,value)
            patched.start()
            self.addCleanup(patched.stop)
        store.initialize()
        self.source = self.root / 'source.mp4'
        self.source.touch()
        store.create_job('job','source.mp4',str(self.source),'6',approach_id='East_Bound')

    def marker(self, attempt):
        return self.control / f'job.attempt-{attempt}.cancel'

    def test_marker_cannot_escape_control_directory_or_use_an_invalid_generation(self):
        for identifier in ('../outside','/outside','',None):
            with self.assertRaises(ValueError):jobs.cancel_marker(identifier,1)
        for attempt in (None,False,0,-1,'1',1.0,2**63):
            with self.assertRaises(ValueError):jobs.cancel_marker('job',attempt)

    def test_cancel_signal_belongs_to_the_current_generation(self):
        job = asyncio.run(jobs.cancel_job('job'))
        self.assertEqual(job['status'],'cancelling')
        self.assertTrue(self.marker(1).exists())
        self.assertFalse(self.marker(2).exists())
        self.assertFalse(store.apply_event(dict(job_id='job',attempt=1,status='processing')))
        self.assertTrue(store.apply_event(dict(job_id='job',attempt=1,status='cancelled')))
        with patch.object(jobs,'publish_job'):
            retried = asyncio.run(jobs.retry_failed_job('job'))
        self.assertEqual((retried['status'],retried['attempt']),('queued',2))
        self.assertTrue(self.marker(1).exists())
        self.assertFalse(self.marker(2).exists())

    def test_late_cancel_does_not_overwrite_completion(self):
        def complete_then_cancel(*args, **kwargs):
            store.update_job('job','done','finished',completed_at='finished-time')
            return store.update_job(*args,**kwargs)
        with patch.object(jobs,'update_job',side_effect=complete_then_cancel):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(jobs.cancel_job('job'))
        self.assertEqual(error.exception.status_code,409)
        job = store.get_job('job')
        self.assertEqual((job['status'],job['completed_at']),('done','finished-time'))
        self.assertFalse(any(self.control.iterdir()))

    def test_late_cancel_cannot_stop_a_newer_retry(self):
        def retry_then_cancel(*args, **kwargs):
            store.update_job('job','failed','failed')
            store.retry_job('job')
            return store.update_job(*args,**kwargs)
        with patch.object(jobs,'update_job',side_effect=retry_then_cancel):
            with self.assertRaises(HTTPException):
                asyncio.run(jobs.cancel_job('job'))
        job = store.get_job('job')
        self.assertEqual((job['status'],job['attempt']),('queued',2))
        self.assertFalse(any(self.control.iterdir()))

    def test_signal_failure_restores_only_the_same_pending_attempt(self):
        with patch.object(Path,'touch',side_effect=OSError('read-only control volume')):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(jobs.cancel_job('job'))
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(store.get_job('job')['status'],'queued')

    def test_signal_failure_does_not_undo_concurrent_completion(self):
        def fail_signal(*args, **kwargs):
            store.apply_event(dict(job_id='job',attempt=1,status='done'))
            raise OSError('control write failed')
        with patch.object(Path,'touch',side_effect=fail_signal):
            with self.assertRaises(HTTPException):
                asyncio.run(jobs.cancel_job('job'))
        self.assertEqual(store.get_job('job')['status'],'done')

    def test_retry_and_recalculation_do_not_erase_prior_cancel_intent(self):
        legacy = self.control / 'job.cancel'
        legacy.touch()
        self.marker(1).touch()
        store.update_job('job','failed','failed')
        with patch.object(jobs,'publish_job'):
            asyncio.run(jobs.retry_failed_job('job'))
        self.assertTrue(legacy.exists())
        self.assertTrue(self.marker(1).exists())
        store.apply_event(dict(job_id='job',attempt=2,status='done'))
        self.marker(2).touch()
        with patch.object(jobs,'publish_job'):
            recalculated = jobs.recalculate_braking('job',.25,.6,None)
        self.assertEqual(recalculated['attempt'],3)
        self.assertTrue(legacy.exists())
        self.assertTrue(self.marker(2).exists())
        self.assertFalse(self.marker(3).exists())

    def test_removed_job_retains_stop_intent_for_queued_redeliveries(self):
        asyncio.run(jobs.cancel_job('job'))
        store.apply_event(dict(job_id='job',attempt=1,status='cancelled'))
        marker = jobs.cancel_marker('job',1)
        self.assertTrue(marker.exists())
        asyncio.run(jobs.remove_job('job',delete_file=False))
        self.assertIsNone(store.get_job('job'))
        self.assertTrue(marker.exists())


if __name__ == '__main__':
    unittest.main()
