"""Calibration IO must yield; a matrix must not publish before its grid binding."""
import asyncio,json,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import AsyncMock,Mock,patch
import numpy as np
import requests
from fastapi import HTTPException
from routers import calibration as c
from services.calibration_grid import save_binding,require_binding

class CalibrationIOSafetyTests(unittest.IsolatedAsyncioTestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name)
  p=patch.object(c,'CALIBRATION_DIR',self.root);p.start();self.addCleanup(p.stop)
  self.grid=dict(size=[1000,800],transform=[.1,0,423000.,0,-.1,2717000.],crs='EPSG:32617',unit_scale=1.)
  self.old=np.eye(3).ravel().tolist();self.new=np.array([[1.,0.,1.],[0.,1.,0.],[0.,0.,1.]]).ravel().tolist()
  save_binding(self.root,'6','East_Bound','cam_to_map',self.old,self.grid)
  self.record=dict(intersection_id='6',approach_id='East_Bound',tag='cam_to_map',h_values=self.old)
  self.response=Mock(ok=True,text=json.dumps(self.record));self.response.json.return_value={'data':[]}
  self.computed={'quality':'pass','h_values':self.new}
  self.points=[[10,10],[500,10],[10,500],[500,500],[250,10],[10,250]]
 def request(self):
  return c.SaveHomographyRequest(intersection_id='6',approach_id='East_Bound',h_values=self.new,camera_points=self.points,ortho_points=self.points,ortho_size=self.grid['size'],ortho_grid=self.grid)
 def blocking(self,result):
  entered,release=threading.Event(),threading.Event()
  entered.finished=threading.Event()
  def slow(*args,**kwargs):
   entered.set();release.wait(timeout=2);entered.finished.set();return result
  return slow,entered,release
 async def responsive(self,coroutine,entered,release):
  async def capture():
   try:return await coroutine
   except HTTPException as error:return error
  task=asyncio.create_task(capture())
  try:
   self.assertTrue(await asyncio.to_thread(entered.wait,2))
   self.assertFalse(entered.finished.is_set(),'Dependency timed out before the event loop could release it')
   self.assertFalse(task.done(),'Calibration IO blocked the event loop')
  finally:
   release.set();result=await task
  return result
 async def test_profile_list_database_wait_yields(self):
  slow,entered,release=self.blocking(self.response)
  with patch.object(c.requests,'post',side_effect=slow):
   result=await self.responsive(c.list_calibrations('6'),entered,release)
  self.assertEqual(result,{'records':[],'audits':[]})
 async def test_latest_matrix_database_wait_yields(self):
  slow,entered,release=self.blocking(self.response)
  with patch.object(c.requests,'post',side_effect=slow),patch.object(c,'registered_ortho_grid',return_value=self.grid):
   result=await self.responsive(c.get_latest_homography('6','East_Bound'),entered,release)
  self.assertEqual(result['h_values'],self.old)
 async def test_latest_matrix_grid_lookup_yields(self):
  slow,entered,release=self.blocking(self.grid)
  with patch.object(c.requests,'post',return_value=self.response),patch.object(c,'registered_ortho_grid',side_effect=slow):
   result=await self.responsive(c.get_latest_homography('6','East_Bound'),entered,release)
  self.assertEqual(result['ortho_grid'],self.grid)
 async def test_save_grid_lookup_yields(self):
  slow,entered,release=self.blocking(self.grid)
  with patch.object(c,'compute_homography',AsyncMock(return_value=self.computed)),patch.object(c,'registered_ortho_grid',side_effect=slow),patch.object(c,'insert_clickhouse_json',return_value=Mock(ok=True)):
   result=await self.responsive(c.save_homography(self.request()),entered,release)
  self.assertEqual(result['h_values'],self.new)
 async def test_save_database_wait_yields(self):
  slow,entered,release=self.blocking(Mock(ok=True))
  with patch.object(c,'compute_homography',AsyncMock(return_value=self.computed)),patch.object(c,'registered_ortho_grid',return_value=self.grid),patch.object(c,'insert_clickhouse_json',side_effect=slow):
   result=await self.responsive(c.save_homography(self.request()),entered,release)
  self.assertEqual(result['status'],'success')
 async def test_overlay_metadata_wait_yields(self):
  source='a'*32;(self.root/'camera_previews').mkdir();(self.root/'camera_previews'/f'{source}.png').write_bytes(b'not decoded in this test')
  slow,entered,release=self.blocking(Mock(ok=True,text='/mnt/orthos/missing-fixture-map.tif'))
  request=c.CalibrationOverlayRequest(intersection_id='6',approach_id='East_Bound',h_values=self.old,camera_source_id=source,ortho_grid=self.grid)
  with patch.object(c.requests,'post',side_effect=slow):
   result=await self.responsive(c.calibration_overlay(request),entered,release)
  self.assertIsInstance(result,HTTPException);self.assertEqual(result.status_code,404)
 async def test_binding_write_failure_cannot_publish_new_matrix(self):
  with patch.object(c,'compute_homography',AsyncMock(return_value=self.computed)),patch.object(c,'registered_ortho_grid',return_value=self.grid),patch.object(c,'save_binding',side_effect=OSError('Disk full')),patch.object(c,'insert_clickhouse_json',return_value=Mock(ok=True)) as insert:
   with self.assertRaises(OSError):await c.save_homography(self.request())
  insert.assert_not_called()
  require_binding(self.root,'6','East_Bound','cam_to_map',self.old,self.grid)
 async def test_both_bindings_exist_before_database_publication(self):
  def insert(*args):
   require_binding(self.root,'6','East_Bound','cam_to_map',self.new,self.grid)
   require_binding(self.root,'6','East_Bound','cam_to_map',self.old,self.grid)
   return Mock(ok=True)
  with patch.object(c,'compute_homography',AsyncMock(return_value=self.computed)),patch.object(c,'registered_ortho_grid',return_value=self.grid),patch.object(c,'insert_clickhouse_json',side_effect=insert):
   result=await c.save_homography(self.request())
  self.assertEqual(result['h_values'],self.new)
 async def test_database_failure_keeps_previous_binding_usable(self):
  with patch.object(c,'compute_homography',AsyncMock(return_value=self.computed)),patch.object(c,'registered_ortho_grid',return_value=self.grid),patch.object(c,'insert_clickhouse_json',side_effect=requests.ConnectionError('Unavailable')):
   with self.assertRaises(HTTPException) as error:await c.save_homography(self.request())
  self.assertEqual(error.exception.status_code,503)
  require_binding(self.root,'6','East_Bound','cam_to_map',self.old,self.grid)
if __name__=='__main__':unittest.main()
