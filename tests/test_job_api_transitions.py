"""Keep active jobs/sources intact when API requests race queue transitions."""
import asyncio
import io
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException, UploadFile
from routers import jobs
from services import jobs_store as store


class JobApiTransitionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        for module,name,value in ((store,'DB_PATH',self.root/'jobs.sqlite3'),(jobs,'UPLOAD_DIR',self.root)):
            patched=patch.object(module,name,value);patched.start();self.addCleanup(patched.stop)
        store.initialize()
        self.source=self.root/'source.mp4';self.source.write_bytes(b'original source')
        store.create_job('job','source.mp4',str(self.source),'6',approach_id='East_Bound')
        store.update_job('job','failed','old attempt failed')

    def race_removal(self, *, delete_file, completed=False):
        stale=store.get_job('job')
        store.retry_job('job')
        if completed:store.apply_event(dict(job_id='job',status='done',attempt=2))
        current=store.get_job('job')
        with patch.object(jobs,'get_job',return_value=stale):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(jobs.remove_job('job',delete_file=delete_file))
        self.assertEqual(error.exception.status_code,409)
        self.assertEqual(store.get_job('job'),current)
        self.assertEqual(self.source.read_bytes(),b'original source')

    def test_remove_source_cannot_delete_a_newly_queued_retry(self):
        self.race_removal(delete_file=True)

    def test_remove_history_cannot_delete_an_active_retry(self):
        self.race_removal(delete_file=False)

    def test_remove_cannot_delete_a_newer_generation_even_if_it_finished(self):
        self.race_removal(delete_file=True,completed=True)

    def test_source_unlink_failure_retains_job_history(self):
        before=store.get_job('job')
        with patch.object(Path,'unlink',side_effect=OSError('permission denied')):
            with self.assertRaises(HTTPException) as error:
                asyncio.run(jobs.remove_job('job',delete_file=True))
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(store.get_job('job'),before)
        self.assertTrue(self.source.exists())

    def test_normal_removal_keeps_or_removes_source_as_requested(self):
        result=asyncio.run(jobs.remove_job('job',delete_file=False))
        self.assertEqual(result,{'status':'success','file_deleted':False})
        self.assertIsNone(store.get_job('job'));self.assertTrue(self.source.exists())
        store.create_job('second','source.mp4',str(self.source),'6',approach_id='East_Bound')
        store.update_job('second','done','done')
        self.assertEqual(asyncio.run(jobs.remove_job('second',delete_file=True))['file_deleted'],True)
        self.assertIsNone(store.get_job('second'));self.assertFalse(self.source.exists())

    def test_conditional_delete_holds_ownership_through_source_unlink(self):
        entered=threading.Event();release=threading.Event();retry_started=threading.Event()
        original=Path.unlink
        def unlink(path,*args,**kwargs):
            entered.set()
            if not release.wait(4):raise AssertionError('test synchronization timeout')
            return original(path,*args,**kwargs)
        def retry():
            retry_started.set()
            return store.retry_job('job')
        with ThreadPoolExecutor(max_workers=2) as pool,patch.object(Path,'unlink',unlink):
            removed=pool.submit(store.delete_job,'job',expected_attempt=1,source_path=self.source)
            try:
                self.assertTrue(entered.wait(2))
                retried=pool.submit(retry);self.assertTrue(retry_started.wait(2))
            finally:release.set()
            self.assertTrue(removed.result(timeout=5))
            self.assertIsNone(retried.result(timeout=5))
        self.assertIsNone(store.get_job('job'));self.assertFalse(self.source.exists())

    def upload_error(self, accepted_status):
        captured={}
        def publish(job):
            captured['id']=job['id']
            if accepted_status:
                self.assertTrue(store.apply_event(dict(job_id=job['id'],attempt=1,status=accepted_status,
                                                      worker_id='accepted-worker')))
            raise RuntimeError('queue connection interrupted')
        ready=dict(registered=True,orthophoto=True,calibration=True,geometry=True,ready=True)
        file=UploadFile(file=io.BytesIO(b'new upload '+str(accepted_status).encode()),filename='uploaded.mp4')
        with patch.object(jobs,'get_intersection_readiness',return_value=ready),patch.object(jobs,'publish_job',side_effect=publish):
            if accepted_status:
                response=asyncio.run(jobs.upload_video(file,'6','East_Bound',.25,.6,None))
                self.assertEqual(response['status'],'success')
            else:
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(jobs.upload_video(file,'6','East_Bound',.25,.6,None))
                self.assertEqual(error.exception.status_code,503)
        result=store.get_job(captured['id'])
        self.assertEqual(result['status'],accepted_status or 'failed')
        self.assertTrue(Path(result['path']).exists())
        if accepted_status:self.assertEqual(result['worker_id'],'accepted-worker')

    def test_upload_queue_error_cannot_override_processing_work(self):
        self.upload_error('processing')

    def test_upload_queue_error_cannot_override_completed_work(self):
        self.upload_error('done')

    def test_upload_not_accepted_by_worker_still_reports_queue_failure(self):
        self.upload_error(None)


if __name__=='__main__':unittest.main()
