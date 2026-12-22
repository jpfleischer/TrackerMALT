import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock, Mock

import rasterio
import numpy as np
from rasterio.transform import from_origin
from fastapi import HTTPException
from routers import geometry, geotiff


class GeometryValidationTests(unittest.TestCase):
    def test_camera_preview_receives_the_exact_loaded_map_grid(self):
        import io
        from fastapi import UploadFile
        from services.calibration_grid import ortho_grid
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'map.tif'
            with rasterio.open(path,'w',driver='GTiff',width=30,height=20,count=1,dtype='uint8',
                    crs='EPSG:6438',transform=from_origin(1000,2000,2,2)) as dataset:
                dataset.write(np.ones((1,20,30),dtype=np.uint8))
                expected = ortho_grid(dataset)
            upload = UploadFile(filename='map.tif',file=io.BytesIO(path.read_bytes()))
            with patch.object(geometry,'GEOMETRY_DIR',Path(directory)):
                response = asyncio.run(geometry.preview_geometry_orthophoto(upload))
            self.assertEqual(json.loads(response.headers['X-Ortho-Grid']),expected)
            self.assertIn('X-Ortho-Grid',response.headers['Access-Control-Expose-Headers'])

    def test_viewer_metadata_affine_uses_metres_for_foot_based_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'feet.tif'
            with rasterio.open(path,'w',driver='GTiff',width=10,height=10,count=1,dtype='uint8',
                               crs='+proj=utm +zone=17 +datum=WGS84 +units=ft +no_defs',
                               transform=from_origin(100,200,2,2)):
                pass
            with patch.object(geotiff,'ORTHO_DIR',Path(directory)):
                metadata=asyncio.run(geotiff.get_geotiff_metadata('feet.tif'))
            self.assertEqual(metadata['transform'][:6],[2.,0.,100.,0.,-2.,200.])
            expected=[v*.3048 for v in metadata['transform'][:6]]
            for actual,wanted in zip(metadata['transform_m'],expected):
                self.assertAlmostEqual(actual,wanted)

    def test_geometry_uses_the_same_affine_coordinates_and_units_as_tracks(self):
        from rasterio.io import MemoryFile
        for crs in ('EPSG:32617','EPSG:6438','+proj=utm +zone=17 +datum=WGS84 +units=ft +no_defs'):
            with self.subTest(crs=crs), MemoryFile() as memory:
                with memory.open(driver='GTiff',width=100,height=100,count=1,dtype='uint8',
                                 crs=crs,transform=from_origin(1234,9876,.5,.5)) as dataset:
                    points=[[20.25,40.75],[50.5,60.25]]
                    expected=[[v*dataset.crs.linear_units_factor[1] for v in dataset.transform*tuple(point)] for point in points]
                    self.assertEqual(geometry.pixel_to_map_coordinates(dataset,points),expected)

    def test_invalid_geometry_never_replaces_saved_geometry(self):
        cases = [
            ('EPSG:32617', [[10,10],[10,10]], [[50,0],[50,90]]),
            ('EPSG:32617', [[10,10],[30,10]], [[50,0],[50,0]]),
            ('EPSG:32617', [[10,10],[30,10]], [[20,0],[20,90]]),
            ('EPSG:4326', [[10,10],[30,10]], [[50,0],[50,90]]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ortho.tif'
            for crs, stopbar, divider in cases:
                with self.subTest(crs=crs, stopbar=stopbar, divider=divider):
                    with rasterio.open(path,'w',driver='GTiff',width=100,height=100,count=1,
                                       dtype='uint8',crs=crs,transform=from_origin(0,100,.1,.1)):
                        pass
                    request = geometry.GeometrySaveRequest(source_id='test',intersection_id='6',
                        approach_id='East_Bound',stopbar_points_px=stopbar,divider_points_px=divider)
                    with patch.object(geometry,'get_source_path',return_value=path), patch.object(geometry,'insert_geometry') as insert:
                        with self.assertRaises(HTTPException) as error:
                            asyncio.run(geometry.save_geometry(request))
                    self.assertEqual(error.exception.status_code,400)
                    insert.assert_not_called()

    def test_another_grid_cannot_be_saved_even_when_dimensions_and_crs_match(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ('preview.tif', 'registered.tif')]
            for path, origin in zip(paths, (0., 50.)):
                with rasterio.open(path,'w',driver='GTiff',width=100,height=100,count=1,
                        dtype='uint8',crs='EPSG:32617',transform=from_origin(origin,100,.1,.1)):
                    pass
            request = geometry.GeometrySaveRequest(source_id='preview',intersection_id='6',
                approach_id='East_Bound',stopbar_points_px=[[10,10],[30,10]],
                divider_points_px=[[50,0],[50,90]])
            with patch.object(geometry,'get_source_path',return_value=paths[0]), \
                 patch.object(geometry,'registered_map_path',AsyncMock(return_value=paths[1])), \
                 patch.object(geometry,'insert_geometry') as insert:
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(geometry.save_geometry(request))
            self.assertEqual(error.exception.status_code,409)
            insert.assert_not_called()

    def test_saved_ground_geometry_is_displayed_on_the_current_map_grid(self):
        for crs in ('EPSG:32617', 'EPSG:6438'):
            with self.subTest(crs=crs), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'map.tif'
                with rasterio.open(path,'w',driver='GTiff',width=100,height=100,count=1,
                        dtype='uint8',crs=crs,transform=from_origin(1234.,9876.,.5,.5)) as dataset:
                    stopbar = [[20.,30.],[40.,30.]]
                    divider = [[60.,10.],[60.,90.]]
                    world = lambda points: [v for point in geometry.pixel_to_map_coordinates(dataset,points) for v in point]
                    row = dict(intersection_id='6',approach_id='East_Bound',crs=crs,
                        stopbar_points_px=[1.,1.,2.,2.],divider_points_px=[3.,3.,4.,4.],
                        stopbar_points_m=world(stopbar),divider_points_m=world(divider))
                response = Mock(ok=True,text=json.dumps(row))
                with patch.object(geometry.requests,'post',return_value=response), \
                     patch.object(geometry,'registered_map_path',AsyncMock(return_value=path)):
                    result = asyncio.run(geometry.load_geometry('6','East_Bound',None))
                np.testing.assert_allclose(result['stopbar_points_px'],stopbar,atol=1e-8)
                np.testing.assert_allclose(result['divider_points_px'],divider,atol=1e-8)

    def test_valid_projected_geometry_can_be_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ortho.tif'
            with rasterio.open(path,'w',driver='GTiff',width=100,height=100,count=1,
                               dtype='uint8',crs='EPSG:32617',transform=from_origin(0,100,.1,.1)):
                pass
            request = geometry.GeometrySaveRequest(source_id='test',intersection_id='6',
                approach_id='East_Bound',stopbar_points_px=[[10,10],[30,10]],
                divider_points_px=[[50,0],[50,90]])
            with patch.object(geometry,'get_source_path',return_value=path), \
                 patch.object(geometry,'registered_map_path',AsyncMock(return_value=path)), \
                 patch.object(geometry,'insert_geometry') as insert, \
                 patch.object(geometry,'sync_desktop_geometry',return_value={'status':'synced'}):
                insert.return_value.ok = True
                result = asyncio.run(geometry.save_geometry(request))
                self.assertEqual(result['status'],'success')
                insert.assert_called_once()


if __name__ == '__main__':
    unittest.main()
