"""Blocking readiness/broker work must not hold the API event loop."""
import asyncio,io,tempfile,threading,unittest,uuid
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException,UploadFile
from routers import jobs
from services import jobs_store as store

class UploadEventLoopTests(unittest.IsolatedAsyncioTestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name)
  for module,name,value in [(jobs,'UPLOAD_DIR',self.root),(store,'DB_PATH',self.root/'jobs.sqlite3')]:
   p=patch.object(module,name,value);p.start();self.addCleanup(p.stop)
  store.initialize()
  self.ready=dict(ready=True,registered=True,orthophoto=True,calibration=True,geometry=True)
 def blocking(self,result):
  entered,release=threading.Event(),threading.Event()
  def slow(*args,**kwargs):
   entered.set();release.wait(timeout=2);return result
  return slow,entered,release
 async def responsive(self,coroutine,entered,release):
  async def capture():
   try:return await coroutine
   except HTTPException as error:return error
  task=asyncio.create_task(capture())
  try:
   self.assertTrue(await asyncio.to_thread(entered.wait,2),'Dependency was not reached')
   self.assertFalse(task.done(),'Dependency blocked the event loop until it returned')
  finally:
   release.set()
   result=await task
  return result
 async def test_readiness_request_allows_other_async_work(self):
  slow,entered,release=self.blocking({'ready':False})
  with patch.object(jobs,'get_intersection_readiness',side_effect=slow):
   result=await self.responsive(jobs.analysis_readiness('6','East_Bound',None,None),entered,release)
  self.assertEqual(result,{'ready':False})
 async def test_initial_chunk_readiness_does_not_block(self):
  slow,entered,release=self.blocking({'ready':False})
  with patch.object(jobs,'get_intersection_readiness',side_effect=slow):
   result=await self.responsive(jobs.upload_video_chunk(file=UploadFile(file=io.BytesIO(b'x'),filename='x.mp4'),upload_id=str(uuid.uuid4()),offset=0,total=1,filename='x.mp4',intersection_id='6',approach_id='East_Bound',accel_g=.25,speed_drop=.6,calibration_tag=None),entered,release)
  self.assertIsInstance(result,HTTPException);self.assertEqual(result.status_code,409)
 async def test_direct_upload_readiness_does_not_block(self):
  slow,entered,release=self.blocking({'registered':False})
  with patch.object(jobs,'get_intersection_readiness',side_effect=slow):
   result=await self.responsive(jobs.upload_video(UploadFile(file=io.BytesIO(b'x'),filename='x.mp4'),'6','East_Bound',.25,.6,None),entered,release)
  self.assertIsInstance(result,HTTPException);self.assertEqual(result.status_code,409)
 async def test_upload_broker_wait_does_not_block(self):
  slow,entered,release=self.blocking(None)
  with patch.object(jobs,'get_intersection_readiness',return_value=self.ready),patch.object(jobs,'publish_job',side_effect=slow):
   result=await self.responsive(jobs.upload_video(UploadFile(file=io.BytesIO(b'x'),filename='x.mp4'),'6','East_Bound',.25,.6,None),entered,release)
  self.assertEqual(result['status'],'success');self.assertEqual(store.get_job(result['job_id'])['status'],'queued')
 async def test_retry_broker_wait_does_not_block(self):
  source=self.root/'old.mp4';source.write_bytes(b'x')
  store.create_job('old','old.mp4',str(source),'6',approach_id='East_Bound')
  store.update_job('old','failed','old failure')
  slow,entered,release=self.blocking(None)
  with patch.object(jobs,'publish_job',side_effect=slow):
   result=await self.responsive(jobs.retry_failed_job('old'),entered,release)
  self.assertEqual(result['status'],'queued');self.assertEqual(result['attempt'],2)
if __name__=='__main__':unittest.main()
