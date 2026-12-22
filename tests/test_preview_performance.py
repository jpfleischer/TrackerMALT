import asyncio,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock,AsyncMock
from routers import tracksviewer,intersections
class PreviewPerformanceTests(unittest.TestCase):
 def test_file_revision_changes_on_same_path_replacement(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);p=root/'view.tif';p.write_bytes(b'original map')
   with patch.object(tracksviewer,'ORTHO_DIR',root),patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,text=json.dumps({'ortho_path':str(p)}))):
    first=tracksviewer.get_orthophoto_info('6','East');self.assertEqual(first['revision'],tracksviewer.get_orthophoto_info('6','East')['revision'])
    replacement=root/'replacement.tif';replacement.write_bytes(b'changed map!');replacement.replace(p)
    self.assertNotEqual(first['revision'],tracksviewer.get_orthophoto_info('6','East')['revision'])
 def test_preview_generation_is_offloaded_without_changing_response(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);p=root/'view.tif';p.touch();response=object()
   with patch.object(intersections,'ORTHO_DIR',root),patch.object(intersections,'get_intersection',new=AsyncMock(return_value={'ortho_path':str(p)})),patch.object(intersections,'run_in_threadpool',new=AsyncMock(return_value=response)) as run,patch('routers.geotiff.preview_response_for_path') as preview:
    self.assertIs(asyncio.run(intersections.preview_intersection_ortho('6','East')),response);run.assert_awaited_once_with(preview,p,'6-East')
 def test_encoded_png_is_sent_as_one_response(self):
  import numpy as np
  from fastapi.responses import Response,StreamingResponse
  from routers import geotiff
  dataset=Mock(width=10,height=10,count=3,crs='EPSG:32617');dataset.read.return_value=np.zeros((3,10,10),dtype=np.uint8)
  manager=Mock();manager.__enter__=Mock(return_value=dataset);manager.__exit__=Mock(return_value=False)
  with patch.object(geotiff.rasterio,'open',return_value=manager):response=geotiff.preview_response_for_path(Path('view.tif'),'source')
  self.assertIsInstance(response,Response);self.assertNotIsInstance(response,StreamingResponse)
  self.assertTrue(response.body.startswith(b'\x89PNG'));self.assertEqual(int(response.headers['content-length']),len(response.body))

if __name__=='__main__':unittest.main()
