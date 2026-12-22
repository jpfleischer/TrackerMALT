import asyncio,io,json,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import cv2,numpy as np,rasterio,requests
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from fastapi import HTTPException,UploadFile
from routers import intersections as i

class RegisteredInputPreservationTests(unittest.IsolatedAsyncioTestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name)
  for name,value in [('ORTHO_DIR',self.root/'maps'),('CAMERA_DIR',self.root/'images')]:
   p=patch.object(i,name,value);p.start();self.addCleanup(p.stop)
  self.old={};self.new={};self.dest={}
  for kind in ('map','camera'):
   root=i.ORTHO_DIR if kind=='map' else i.CAMERA_DIR
   name='example.tif' if kind=='map' else 'example.png'
   path=root/'intersection_6/approach_East_Bound'/name;path.parent.mkdir(parents=True)
   self.old[kind]=self.payload(kind,5);self.new[kind]=self.payload(kind,42)
   path.write_bytes(self.old[kind]);self.dest[kind]=path
 def payload(self,kind,value):
  data=np.full((8,10),value,dtype='uint8')
  if kind=='camera':return cv2.imencode('.png',data)[1].tobytes()
  with MemoryFile() as memory:
   with memory.open(driver='GTiff',width=10,height=8,count=1,dtype='uint8',crs='EPSG:32617',transform=from_origin(423000,2717000,.1,.1)) as dataset:dataset.write(data,1)
   return memory.read()
 async def upload(self,kind,data):
  upload=UploadFile(file=io.BytesIO(data),filename=self.dest[kind].name)
  if kind=='map':return await i.create_intersection('6','Intersection 6','East_Bound',upload)
  return await i.register_camera_image('6','East_Bound',upload)
 def path(self,kind,record):return Path(record['ortho_path' if kind=='map' else 'image_path'])
 def assert_old(self,kind):
  self.assertTrue(self.dest[kind].is_file(),'Previous registered input was deleted')
  self.assertEqual(self.dest[kind].read_bytes(),self.old[kind],'Previous registered input was overwritten')
 async def test_invalid_replacement_preserves_previous_input(self):
  for kind in ('map','camera'):
   with self.subTest(kind=kind),patch.object(i,'clickhouse_query') as insert:
    with self.assertRaises(HTTPException) as error:await self.upload(kind,b'invalid')
    self.assertEqual(error.exception.status_code,400);insert.assert_not_called();self.assert_old(kind)
 async def test_interrupted_upload_preserves_previous_input(self):
  for kind in ('map','camera'):
   with self.subTest(kind=kind),patch.object(i,'clickhouse_query') as insert:
    upload=UploadFile(file=io.BytesIO(b''),filename=self.dest[kind].name)
    reads=0
    async def read(*args):
     nonlocal reads
     reads+=1
     if reads==1:return b'partial upload'
     raise OSError('Upload interrupted')
    upload.read=read
    with self.assertRaises(HTTPException):
     if kind=='map':await i.create_intersection('6','Intersection 6','East_Bound',upload)
     else:await i.register_camera_image('6','East_Bound',upload)
    insert.assert_not_called();self.assert_old(kind)
 async def test_success_keeps_previous_file_and_exact_new_bytes(self):
  for kind in ('map','camera'):
   with self.subTest(kind=kind),patch.object(i,'clickhouse_query',return_value=Mock(ok=True)) as insert:
    record=await self.upload(kind,self.new[kind])
    self.assert_old(kind);path=self.path(kind,record)
    self.assertNotEqual(path,self.dest[kind]);self.assertEqual(path.read_bytes(),self.new[kind])
    self.assertEqual(record['ortho_filename' if kind=='map' else 'image_filename'],self.dest[kind].name)
    self.assertEqual(record['ortho_width' if kind=='map' else 'image_width'],10)
    self.assertEqual(record['ortho_height' if kind=='map' else 'image_height'],8)
    inserted=json.loads(insert.call_args.args[0].split('\n',1)[1])
    self.assertEqual(inserted,record)
 async def test_uncertain_database_outcome_retains_published_input(self):
  for kind in ('map','camera'):
   for failure in ('response','lost_ack'):
    with self.subTest(kind=kind,failure=failure):
     published=[]
     def insert(sql,**kwargs):
      published.append(json.loads(sql.split('\n',1)[1]))
      if failure=='lost_ack':raise requests.ConnectionError('Lost insert acknowledgement')
      return Mock(ok=False,text='Insert failed')
     with patch.object(i,'clickhouse_query',side_effect=insert) as query:
      with self.assertRaises((HTTPException,requests.ConnectionError)):await self.upload(kind,self.new[kind])
     self.assert_old(kind);self.assertEqual(query.call_count,1)
     self.assertEqual(self.path(kind,published[0]).read_bytes(),self.new[kind])
 async def test_repeated_filename_gets_distinct_preserved_versions(self):
  for kind in ('map','camera'):
   with self.subTest(kind=kind),patch.object(i,'clickhouse_query',return_value=Mock(ok=True)):
    first=await self.upload(kind,self.new[kind]);second=await self.upload(kind,self.old[kind])
    self.assertNotEqual(self.path(kind,first),self.path(kind,second))
    self.assertEqual(self.path(kind,first).read_bytes(),self.new[kind])
    self.assertEqual(self.path(kind,second).read_bytes(),self.old[kind]);self.assert_old(kind)

 async def test_registration_database_wait_yields(self):
  for kind in ('map','camera'):
   with self.subTest(kind=kind):
    entered,release,finished=threading.Event(),threading.Event(),threading.Event()
    def insert(*args,**kwargs):
     entered.set();release.wait(timeout=2);finished.set();return Mock(ok=True)
    with patch.object(i,'clickhouse_query',side_effect=insert):
     task=asyncio.create_task(self.upload(kind,self.new[kind]))
     try:
      self.assertTrue(await asyncio.to_thread(entered.wait,2))
      self.assertFalse(finished.is_set(),'Registration database wait blocked the event loop')
      self.assertFalse(task.done())
     finally:
      release.set();await task

if __name__=='__main__':unittest.main()
