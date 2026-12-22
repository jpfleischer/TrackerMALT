import asyncio,json,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import AsyncMock,Mock,patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
from routers import geometry as g,intersections as i
from services import clickhouse
from fastapi import HTTPException
import requests

class GeometryIOTests(unittest.IsolatedAsyncioTestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name);self.source=self.root/'fixture.tif'
  with rasterio.open(self.source,'w',driver='GTiff',width=100,height=80,count=1,dtype='uint8',crs='EPSG:32617',transform=from_origin(423000,2717000,.1,.1)) as dataset:
   dataset.write(np.zeros((80,100),dtype='uint8'),1)
  self.record=dict(intersection_id='6',approach_id='East_Bound',stopbar_points_px=[10,10,20,10],divider_points_px=[30,0,30,30],stopbar_points_m=[423001,2716999,423002,2716999],divider_points_m=[423003,2717000,423003,2716997],crs='EPSG:32617',note='')
  self.response=Mock(ok=True,text=json.dumps(self.record));self.response.json.return_value={'data':[self.record]}
  for name,value in [('get_source_path',Mock(return_value=self.source)),('registered_map_path',AsyncMock(return_value=self.source))]:
   p=patch.object(g,name,value);p.start();self.addCleanup(p.stop)
 def request(self):
  return g.GeometrySaveRequest(source_id='fixture',intersection_id='6',approach_id='East_Bound',stopbar_points_px=[[10,10],[20,10]],divider_points_px=[[30,0],[30,30]])
 def blocking(self,result):
  entered,release,finished=threading.Event(),threading.Event(),threading.Event()
  def wait(*args,**kwargs):
   entered.set();release.wait(timeout=2);finished.set();return result
  return wait,entered,release,finished
 async def responsive(self,coroutine,entered,release,finished):
  task=asyncio.create_task(coroutine)
  try:
   self.assertTrue(await asyncio.to_thread(entered.wait,2))
   self.assertFalse(finished.is_set(),'Event loop could not release the synchronous dependency before its timeout')
   self.assertFalse(task.done(),'Dependency blocked unrelated API work')
  finally:
   release.set();result=await task
  return result
 async def test_registered_intersection_lookup_yields(self):
  wait,*events=self.blocking([dict(ortho_path=str(self.source))])
  with patch.object(i,'query_json',side_effect=wait):
   result=await self.responsive(i.get_intersection('6','East_Bound'),*events)
  self.assertEqual(result['ortho_path'],str(self.source))
 async def test_load_geometry_database_yields(self):
  wait,*events=self.blocking(self.response)
  with patch.object(g.requests,'post',side_effect=wait):
   result=await self.responsive(g.load_geometry('6','East_Bound','fixture'),*events)
  self.assertEqual(result['stopbar_points_m'],[[423001,2716999],[423002,2716999]])
 async def test_save_geometry_database_yields(self):
  wait,*events=self.blocking(self.response)
  with patch.object(g,'insert_geometry',side_effect=wait),patch.object(g,'sync_desktop_geometry',return_value={'status':'success'}):
   result=await self.responsive(g.save_geometry(self.request()),*events)
  self.assertEqual(result['status'],'success')
 async def test_save_geometry_format_publication_yields(self):
  wait,*events=self.blocking({'status':'success'})
  with patch.object(g,'insert_geometry',return_value=self.response),patch.object(g,'sync_desktop_geometry',side_effect=wait):
   result=await self.responsive(g.save_geometry(self.request()),*events)
  self.assertEqual(result['stopbar_points_m'],[[423001,2716999],[423002,2716999]])
 async def test_saved_geometry_publication_lookup_yields(self):
  wait,*events=self.blocking(self.response)
  with patch.object(clickhouse,'clickhouse_query',side_effect=wait),patch.object(g,'sync_desktop_geometry',return_value={'status':'success'}):
   result=await self.responsive(g.publish_desktop_geometry('6','East_Bound'),*events)
  self.assertEqual(result['status'],'success')
 async def test_saved_geometry_format_publication_yields(self):
  wait,*events=self.blocking({'status':'success'})
  with patch.object(clickhouse,'clickhouse_query',return_value=self.response),patch.object(g,'sync_desktop_geometry',side_effect=wait):
   result=await self.responsive(g.publish_desktop_geometry('6','East_Bound'),*events)
  self.assertEqual(result['status'],'success')
 async def test_load_database_failure_keeps_service_error(self):
  with patch.object(g.requests,'post',side_effect=requests.ConnectionError('Unavailable')):
   with self.assertRaises(HTTPException) as error:await g.load_geometry('6','East_Bound','fixture')
  self.assertEqual(error.exception.status_code,503)
 async def test_failed_save_does_not_publish_format(self):
  with patch.object(g,'insert_geometry',side_effect=requests.ConnectionError('Unavailable')),patch.object(g,'sync_desktop_geometry') as publish:
   with self.assertRaises(HTTPException) as error:await g.save_geometry(self.request())
  self.assertEqual(error.exception.status_code,503);publish.assert_not_called()
 async def test_publication_failure_preserves_saved_geometry_response(self):
  with patch.object(g,'insert_geometry',return_value=self.response) as insert,patch.object(g,'sync_desktop_geometry',side_effect=RuntimeError('Unavailable')):
   with self.assertRaises(HTTPException) as error:await g.save_geometry(self.request())
  self.assertEqual(error.exception.status_code,502);insert.assert_called_once()
  self.assertEqual(insert.call_args.args[0]['stopbar_points_m'],self.record['stopbar_points_m'])

if __name__=='__main__':unittest.main()
