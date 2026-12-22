"""Duplicate admission must be atomic across upload and retry requests."""
import asyncio
import hashlib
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


class JobAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        self.root=Path(self.folder.name)
        for module,name,value in ((store,'DB_PATH',self.root/'jobs.sqlite3'),(jobs,'UPLOAD_DIR',self.root)):
            patched=patch.object(module,name,value);patched.start();self.addCleanup(patched.stop)
        store.initialize()
        self.body=b'same source recording';self.digest=hashlib.sha256(self.body).hexdigest()
        self.source=self.root/'source.mp4';self.source.write_bytes(self.body)

    def create(self, id, *, intersection='6', approach='East_Bound', digest='default'):
        return store.create_job(id,'source.mp4',str(self.source),intersection,
            content_sha256=self.digest if digest=='default' else digest,approach_id=approach)

    def race(self, functions):
        barrier=threading.Barrier(len(functions))
        def run(fn):
            barrier.wait(timeout=3)
            try:return fn()
            except RuntimeError:return None
        with ThreadPoolExecutor(max_workers=len(functions)) as pool:
            return list(pool.map(run,functions))

    def test_concurrent_upload_admission_has_one_winner(self):
        results=self.race([lambda:self.create('first'),lambda:self.create('second')])
        self.assertEqual(sum(result is not None for result in results),1)
        self.assertEqual(len(store.list_jobs()),1)

    def test_cancelling_job_still_blocks_duplicate_upload(self):
        self.create('first');store.update_job('first','cancelling','stopping')
        self.assertEqual(store.find_duplicate_job(self.digest,'6','East_Bound')['id'],'first')
        with self.assertRaises(RuntimeError):self.create('second')

    def test_retry_cannot_conflict_with_another_completed_copy(self):
        self.create('old');store.update_job('old','failed','failed')
        self.create('new');store.update_job('new','done','done')
        before=store.get_job('old')
        with self.assertRaises(RuntimeError):store.retry_job('old')
        self.assertEqual(store.get_job('old'),before)

    def test_upload_and_retry_compete_in_one_admission_transaction(self):
        self.create('old');store.update_job('old','failed','failed')
        results=self.race([lambda:self.create('new'),lambda:store.retry_job('old')])
        self.assertEqual(sum(result is not None for result in results),1)
        self.assertEqual(sum(j['status']=='queued' for j in store.list_jobs()),1)

    def test_existing_scope_and_unknown_content_behavior_are_preserved(self):
        self.create('east')
        self.create('west',approach='West_Bound')
        self.create('another_intersection',intersection='2')
        self.create('unknown_a',digest=None);self.create('unknown_b',digest=None)
        with self.assertRaises(RuntimeError):self.create('same_east')
        self.create('legacy',digest='legacy-hash',approach=None)
        with self.assertRaises(RuntimeError):self.create('legacy_overlap',digest='legacy-hash')

    def test_stale_duplicate_preview_cleans_only_the_private_loser(self):
        self.create('winner')
        ready=dict(registered=True,orthophoto=True,calibration=True,geometry=True,ready=True)
        with patch.object(jobs,'get_intersection_readiness',return_value=ready), \
             patch.object(jobs,'find_duplicate_job',return_value=None),patch.object(jobs,'publish_job') as publish:
            file=UploadFile(file=io.BytesIO(self.body),filename='source.mp4')
            with self.assertRaises(HTTPException) as error:
                asyncio.run(jobs.upload_video(file,'6','East_Bound',.25,.6,None))
        self.assertEqual(error.exception.status_code,409)
        self.assertIn('winner',error.exception.detail);publish.assert_not_called()
        self.assertEqual([j['id'] for j in store.list_jobs()],['winner'])
        self.assertEqual(self.source.read_bytes(),self.body)
        self.assertFalse(list((self.root/'intersection_6').rglob('*.mp4')))

    def test_retry_conflict_is_409_and_does_not_change_the_failed_job(self):
        self.create('old');store.update_job('old','failed','failed')
        self.create('new');store.update_job('new','done','done')
        before=store.get_job('old')
        with patch.object(jobs,'publish_job') as publish:
            with self.assertRaises(HTTPException) as error:asyncio.run(jobs.retry_failed_job('old'))
        self.assertEqual(error.exception.status_code,409);publish.assert_not_called()
        self.assertEqual(store.get_job('old'),before)

    def test_stop_after_creation_is_not_overwritten_and_initial_settings_are_present(self):
        original=store.create_job
        def create_then_stop(*args,**kwargs):
            job=original(*args,**kwargs)
            store.update_job(job['id'],'cancelling','stop requested')
            return job
        ready=dict(registered=True,orthophoto=True,calibration=True,geometry=True,ready=True)
        with patch.object(jobs,'get_intersection_readiness',return_value=ready), \
             patch.object(jobs,'create_job',side_effect=create_then_stop),patch.object(jobs,'publish_job') as publish:
            file=UploadFile(file=io.BytesIO(self.body),filename='source.mp4')
            result=asyncio.run(jobs.upload_video(file,'6','East_Bound',.3,.7,'reviewed_view'))
        job=store.get_job(result['job_id'])
        self.assertEqual(job['status'],'cancelling')
        self.assertEqual(job['braking_settings'],{'accel_g':.3,'speed_drop':.7})
        self.assertEqual(job['calibration'],{'selected_tag':'reviewed_view'})
        self.assertEqual(publish.call_args.args[0],job)


if __name__=='__main__':unittest.main()
