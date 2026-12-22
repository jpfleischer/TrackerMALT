import asyncio,json,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from fastapi import FastAPI,HTTPException
from routers import intersections as i

class IntersectionRouteSchedulingTests(unittest.IsolatedAsyncioTestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name);self.image=self.root/'camera.png';self.image.write_bytes(b'camera fixture bytes')
  p=patch.object(i,'CAMERA_DIR',self.root);p.start();self.addCleanup(p.stop)
  self.record=dict(intersection_id='6',approach_id='East_Bound',image_path=str(self.image),image_filename='camera.png',image_width=100,image_height=80)
  self.app=FastAPI();self.app.include_router(i.router)
 async def request(self,path,method='GET',body=b''):
  route,_,query=path.partition('?');messages=[];received=False
  async def receive():
   nonlocal received
   if not received:
    received=True;return dict(type='http.request',body=body,more_body=False)
   await asyncio.Event().wait()
  async def send(message):messages.append(message)
  scope=dict(type='http',asgi=dict(version='3.0',spec_version='2.4'),http_version='1.1',method=method,scheme='http',path=route,raw_path=route.encode(),query_string=query.encode(),root_path='',headers=[(b'content-type',b'application/x-www-form-urlencoded')],client=('127.0.0.1',1),server=('test',80))
  await self.app(scope,receive,send)
  return next(m['status'] for m in messages if m['type']=='http.response.start'),b''.join(m.get('body',b'') for m in messages if m['type']=='http.response.body')
 async def test_synchronous_route_waits_do_not_block_other_requests(self):
  cases=[('/api/intersections','query_json',[{'intersection_id':'6'}],'GET',b''),
         ('/api/intersections/options','query_json',[{'intersection_id':'6','approach_id':'East_Bound'}],'GET',b''),
         ('/api/intersections/6/camera-info?approach_id=East_Bound','get_camera_record',self.record,'GET',b''),
         ('/api/intersections/6/camera?approach_id=East_Bound','get_camera_record',self.record,'GET',b''),
         ('/api/intersections/6/name','clickhouse_query',Mock(ok=True),'PUT',b'name=Renamed')]
  for path,target,value,method,body in cases:
   with self.subTest(path=path):
    entered,release,finished=threading.Event(),threading.Event(),threading.Event()
    def slow(*args,**kwargs):
     entered.set();release.wait(timeout=2);finished.set();return value
    with patch.object(i,'query_json',return_value=[{'count':1}]),patch.object(i,target,side_effect=slow):
     task=asyncio.create_task(self.request(path,method,body))
     try:
      self.assertTrue(await asyncio.to_thread(entered.wait,2))
      self.assertFalse(finished.is_set(),'Route held the API loop until the dependency timed out')
      self.assertFalse(task.done())
     finally:
      release.set();status,data=await task
    self.assertEqual(status,200)
    if '/camera?' in path:self.assertEqual(data,self.image.read_bytes())
    elif '/camera-info?' in path:self.assertEqual(json.loads(data),{key:value for key,value in self.record.items() if key!='image_path'})
    elif method=='PUT':self.assertEqual(json.loads(data),{'intersection_id':'6','name':'Renamed'})
    else:self.assertEqual(json.loads(data),value)
 async def test_existing_http_errors_and_path_guards_are_preserved(self):
  with patch.object(i,'query_json',side_effect=HTTPException(502,'Database unavailable')):
   for path in ['/api/intersections','/api/intersections/options']:
    self.assertEqual((await self.request(path))[0],502)
  with patch.object(i,'get_camera_record',side_effect=HTTPException(404,'Not found')):
   for path in ['/api/intersections/6/camera-info?approach_id=East_Bound','/api/intersections/6/camera?approach_id=East_Bound']:
    self.assertEqual((await self.request(path))[0],404)
  with patch.object(i,'get_camera_record',return_value={**self.record,'image_path':str(self.root.parent/'outside.png')}):
   self.assertEqual((await self.request('/api/intersections/6/camera?approach_id=East_Bound'))[0],404)
  with patch.object(i,'query_json',return_value=[]):
   self.assertEqual((await self.request('/api/intersections/6/name','PUT',b'name=Renamed'))[0],404)

if __name__=='__main__':unittest.main()
