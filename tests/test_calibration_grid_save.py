import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from affine import Affine
import rasterio

from fastapi import HTTPException
from routers import calibration
from services.calibration_grid import ortho_grid, require_binding, save_binding


class CalibrationGridSaveTests(unittest.TestCase):
    def test_loading_saved_calibration_checks_its_map_grid_binding(self):
        grid = dict(size=[1000,800],transform=[.1,0,423000.,0,-.1,2717000.],
                    crs='EPSG:32617',unit_scale=1.)
        matrix = np.eye(3).ravel().tolist()
        record = dict(intersection_id='6',approach_id='East_Bound',tag='cam_to_map',h_values=matrix)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(calibration,'CALIBRATION_DIR',Path(directory)), \
             patch.object(calibration.requests,'post',return_value=Mock(ok=True,text=json.dumps(record))), \
             patch.object(calibration,'registered_ortho_grid',return_value=grid) as current:
            save_binding(directory,'6','East_Bound','cam_to_map',matrix,grid)
            result = asyncio.run(calibration.get_latest_homography('6','East_Bound'))
            self.assertEqual(result['h_values'],matrix)
            self.assertEqual(result['ortho_grid'],grid)
            current.return_value = dict(grid,transform=[.1,0,423001.,0,-.1,2717000.])
            with self.assertRaises(HTTPException) as error:
                asyncio.run(calibration.get_latest_homography('6','East_Bound'))
            self.assertEqual(error.exception.status_code,409)

    def test_save_rejects_another_grid_and_binds_valid_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'map.tif'
            with rasterio.open(path,'w',driver='GTiff',width=1000,height=800,
                    count=1,dtype='uint8',crs='EPSG:32617',
                    transform=Affine(.1,0,423000.,0,-.1,2717000.)) as dataset:
                grid=ortho_grid(dataset)
            points=[[10,10],[500,10],[10,500],[500,500],[250,10],[10,250]]
            request=calibration.SaveHomographyRequest(intersection_id='6',approach_id='East_Bound',
                h_values=np.eye(3).ravel().tolist(),camera_points=points,ortho_points=points,
                ortho_size=[1000,800],ortho_grid=grid)
            result={'quality':'pass','h_values':np.eye(3).ravel().tolist()}
            with patch.object(calibration,'compute_homography',AsyncMock(return_value=result)), \
                 patch.object(calibration,'clickhouse_query',return_value=Mock(ok=True,text=json.dumps({'ortho_path':str(path)}))), \
                 patch.object(calibration,'insert_clickhouse_json',return_value=Mock(ok=True)) as insert, \
                 patch.object(calibration,'CALIBRATION_DIR',Path(directory)):
                for invalid in ({},dict(grid,size=[2000,1600]),
                                dict(grid,transform=[.1,0,423001.,0,-.1,2717000.])):
                    request.ortho_grid=invalid
                    with self.assertRaises(HTTPException) as error:
                        asyncio.run(calibration.save_homography(request))
                    self.assertEqual(error.exception.status_code,409)
                    insert.assert_not_called()
                request.ortho_grid=grid
                request.camera_source_id='a'*32
                previews=Path(directory)/'camera_previews'
                previews.mkdir()
                (previews/(request.camera_source_id+'.png')).write_bytes(b'preview')
                asyncio.run(calibration.save_homography(request))
                audit=json.loads(next((Path(directory)/'metadata'/'6').glob('*.json')).read_text())
                self.assertEqual(audit['camera_source_id'],request.camera_source_id)
                insert.assert_called_once()
                require_binding(directory,'6','East_Bound','cam_to_map',np.eye(3),grid)


if __name__ == '__main__':
    unittest.main()
