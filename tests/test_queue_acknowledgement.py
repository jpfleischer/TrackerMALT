"""A queue transport error is not a failed request once this attempt is running."""
import asyncio,io,tempfile,unittest,uuid
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException,UploadFile
from routers import jobs
from services import jobs_store as store

class QueueAcknowledgementTests(unittest.TestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name)
  for module,name,value in [(store,'DB_PATH',self.root/'jobs.sqlite3'),(jobs,'UPLOAD_DIR',self.root)]:
   p=patch.object(module,name,value);p.start();self.addCleanup(p.stop)
  store.initialize()
  self.ready=dict(registered=True,orthophoto=True,calibration=True,geometry=True,ready=True)
 def request(self,kind,status):
  identifier=str(uuid.uuid4())
  if kind!='upload':
   source=self.root/(identifier+'.mp4');source.write_bytes(b'source')
   store.create_job(identifier,source.name,str(source),'6',approach_id='East_Bound')
   store.update_job(identifier,'done' if kind=='recalculate' else 'failed','prior result')
  observed={}
  def publish(job):
   observed['id']=job['id'];observed['attempt']=job['attempt']
   if status:
    self.assertTrue(store.apply_event(dict(job_id=job['id'],attempt=job['attempt'],status=status,worker_id='current-worker')))
   raise RuntimeError('Connection lost after possible delivery')
  with patch.object(jobs,'get_intersection_readiness',return_value=self.ready),patch.object(jobs,'publish_job',side_effect=publish):
   try:
    if kind=='upload':
     result=asyncio.run(jobs.upload_video(UploadFile(file=io.BytesIO(identifier.encode()),filename='source.mp4'),'6','East_Bound',.25,.6,None))
    elif kind=='retry':result=asyncio.run(jobs.retry_failed_job(identifier))
    else:result=jobs.recalculate_braking(identifier,.25,.6,None)
   except HTTPException as error:return error,store.get_job(observed['id'])
  return result,store.get_job(observed['id'])
 def test_upload_acceptance_is_not_reported_as_failure(self):
  for status in ('processing','done'):
   with self.subTest(status=status):
    result,job=self.request('upload',status)
    self.assertIsInstance(result,dict,'Confirmed worker acceptance must not return HTTP 503')
    self.assertEqual(result['status'],'success');self.assertEqual(job['status'],status)
 def test_retry_acceptance_is_not_reported_as_failure(self):
  for status in ('processing','done'):
   with self.subTest(status=status):
    result,job=self.request('retry',status)
    self.assertIsInstance(result,dict,'Confirmed retry acceptance must not return HTTP 503')
    self.assertEqual(result['status'],status);self.assertEqual(job['attempt'],2)
 def test_recalculation_acceptance_is_not_reported_as_failure(self):
  for status in ('processing','done'):
   with self.subTest(status=status):
    result,job=self.request('recalculate',status)
    self.assertIsInstance(result,dict,'Confirmed recalculation acceptance must not return HTTP 503')
    self.assertEqual(result['status'],status);self.assertEqual(job['attempt'],2)
 def test_unconfirmed_delivery_still_fails_and_preserves_rollback(self):
  for kind in ('upload','retry','recalculate'):
   with self.subTest(kind=kind):
    result,job=self.request(kind,None)
    self.assertIsInstance(result,HTTPException);self.assertEqual(result.status_code,503)
    self.assertEqual(job['status'],'done' if kind=='recalculate' else 'failed')
 def test_another_generation_is_not_acceptance_proof(self):
  source=self.root/'retry.mp4';source.write_bytes(b'source')
  store.create_job('old','retry.mp4',str(source),'6',approach_id='East_Bound')
  store.update_job('old','failed','failed')
  def publish(job):
   store.update_job('old','failed','failed again')
   later=store.retry_job('old');self.assertEqual(later['attempt'],3)
   self.assertTrue(store.apply_event(dict(job_id='old',attempt=3,status='processing')))
   raise RuntimeError('Old publisher failed')
  with patch.object(jobs,'publish_job',side_effect=publish):
   with self.assertRaises(HTTPException) as error:asyncio.run(jobs.retry_failed_job('old'))
  self.assertEqual(error.exception.status_code,503)
  current=store.get_job('old');self.assertEqual((current['attempt'],current['status']),(3,'processing'))
if __name__=='__main__':unittest.main()
