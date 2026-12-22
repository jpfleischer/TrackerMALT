import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi import HTTPException
from routers import calibration


class CalibrationOverlayTests(unittest.TestCase):
    def test_overlay_uses_loaded_preview_and_rejects_another_map_grid(self):
        grid=dict(size=[100,100],transform=[1.,0.,0.,0.,-1.,100.],crs='EPSG:32617',unit_scale=1.)
        source='a'*32
        async def collect(response):
            return b''.join([chunk async for chunk in response.body_iterator])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'camera_previews').mkdir()
            red=np.zeros((720,1280,3),np.uint8);red[:,:,2]=255
            blue=np.zeros_like(red);blue[:,:,0]=255
            cv2.imwrite(str(root/'camera_previews'/f'{source}.png'),red)
            registered=root/'registered.png';cv2.imwrite(str(registered),blue)
            def lookup(*args,**kwargs):
                sql=kwargs['data'].decode()
                return Mock(ok=True,text=str(registered) if 'intersection_images' in sql else '/mnt/orthos/test.tif')
            request=calibration.CalibrationOverlayRequest(intersection_id='6',approach_id='East_Bound',
                h_values=np.eye(3).ravel().tolist(),camera_source_id=source,ortho_grid=grid)
            with patch.object(calibration,'CALIBRATION_DIR',root), \
                 patch.object(calibration.requests,'post',side_effect=lookup) as query, \
                 patch.object(Path,'is_file',return_value=True), \
                 patch.object(calibration,'load_ortho_bgr',return_value=np.zeros((100,100,3),np.uint8)), \
                 patch.object(calibration.rasterio,'open'), \
                 patch.object(calibration,'ortho_grid',return_value=grid):
                response=asyncio.run(calibration.calibration_overlay(request))
                data=asyncio.run(collect(response));image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                self.assertGreater(int(image[50,50,2]),150,'Overlay must use the loaded red preview, not the registered blue camera')
                self.assertLess(int(image[50,50,0]),10)
                self.assertFalse(any('intersection_images' in call.kwargs['data'].decode() for call in query.call_args_list))
                request.ortho_grid=dict(grid,transform=[1.,0.,10.,0.,-1.,100.])
                with patch.object(calibration.cv2,'warpPerspective') as warp:
                    with self.assertRaises(HTTPException) as error:
                        asyncio.run(calibration.calibration_overlay(request))
                    self.assertEqual(error.exception.status_code,409)
                    warp.assert_not_called()
