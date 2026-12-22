import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
from fastapi import HTTPException
from routers import geotiff as g

class GeoTIFFCropPublicationTests(unittest.IsolatedAsyncioTestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name);self.source=self.root/'source.tif'
  self.data=np.arange(80*100,dtype='uint16').reshape(80,100)
  self.transform=from_origin(423000,2717000,.1,.1)
  with rasterio.open(self.source,'w',driver='GTiff',width=100,height=80,count=1,dtype='uint16',crs='EPSG:32617',transform=self.transform) as dataset:dataset.write(self.data,1)
  self.output=self.root/'orthos/intersection_6/cropped.tif';self.output.parent.mkdir(parents=True)
  self.output.write_bytes(self.source.read_bytes());self.original=self.output.read_bytes()
  for name,value in [('ORTHO_DIR',self.root/'orthos'),('source_path_for_id',lambda *args:self.source)]:
   p=patch.object(g,name,value);p.start();self.addCleanup(p.stop)
  self.open=rasterio.open
 async def crop(self,**kwargs):
  return await g.crop_geotiff('fixture','6',kwargs.get('x_min',10),10,kwargs.get('x_max',30),30,'cropped.tif')
 def writers(self,fail=False,stages=None):
  original=self.open;output=self.output;before=self.original
  def open_file(path,*args,**kwargs):
   dataset=original(path,*args,**kwargs)
   mode=args[0] if args else kwargs.get('mode','r')
   if mode!='w':return dataset
   class Writer:
    def __enter__(self):dataset.__enter__();return self
    def __exit__(self,*args):
     result=dataset.__exit__(*args)
     if stages is not None:stages.append(output.read_bytes()==before)
     return result
    def write(self,data):
     dataset.write(data)
     if stages is not None:stages.append(output.read_bytes()==before)
     if fail:raise RuntimeError('Injected partial crop write failure')
   return Writer()
  return open_file
 def assert_no_partial_files(self):
  self.assertEqual(sorted(p.name for p in self.output.parent.iterdir()),['cropped.tif'] if self.output.exists() else [])
 async def test_write_failure_preserves_existing_map(self):
  with patch.object(g.rasterio,'open',side_effect=self.writers(fail=True)):
   with self.assertRaises(HTTPException) as error:await self.crop()
  self.assertEqual(error.exception.status_code,400)
  self.assertTrue(self.output.exists(),'Crop failure deleted the old map')
  self.assertEqual(self.output.read_bytes(),self.original);self.assert_no_partial_files()
 async def test_failure_without_previous_output_leaves_no_partial_map(self):
  self.output.unlink()
  with patch.object(g.rasterio,'open',side_effect=self.writers(fail=True)):
   with self.assertRaises(HTTPException):await self.crop()
  self.assertFalse(self.output.exists());self.assert_no_partial_files()
 async def test_success_publishes_only_after_writer_closes(self):
  stages=[]
  with patch.object(g.rasterio,'open',side_effect=self.writers(stages=stages)):
   result=await self.crop()
  self.assertEqual(stages,[True,True],'Old map changed before the replacement writer closed')
  self.assertEqual(result['status'],'success');self.assertEqual(result['path'],str(self.output))
  with self.open(self.output) as dataset:
   self.assertEqual((dataset.width,dataset.height),(20,20))
   self.assertEqual(dataset.crs.to_epsg(),32617)
   self.assertEqual(dataset.transform,self.transform*rasterio.Affine.translation(10,10))
   np.testing.assert_array_equal(dataset.read(1),self.data[10:30,10:30])
  self.assert_no_partial_files()
 async def test_invalid_crop_does_not_touch_existing_map(self):
  with self.assertRaises(HTTPException) as error:await self.crop(x_max=101)
  self.assertEqual(error.exception.status_code,400);self.assertEqual(self.output.read_bytes(),self.original)
  self.assert_no_partial_files()
 async def test_failed_publication_preserves_existing_map(self):
  with patch.object(g.os,'replace',side_effect=PermissionError('Injected publication failure')):
   with self.assertRaises(HTTPException):await self.crop()
  self.assertTrue(self.output.exists(),'Publication failure deleted the old map')
  self.assertEqual(self.output.read_bytes(),self.original);self.assert_no_partial_files()

if __name__=='__main__':unittest.main()
