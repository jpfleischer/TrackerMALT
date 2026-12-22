import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import AsyncMock

import numpy as np
import rasterio
from fastapi import UploadFile
from fastapi import HTTPException
from rasterio.io import MemoryFile
from routers import calibration


class CalibrationPreviewTests(unittest.TestCase):
    def test_saved_calibration_keeps_its_normalized_camera_preview(self):
        import cv2
        import json
        image = np.full((90,160,3),127,dtype=np.uint8)
        encoded = cv2.imencode('.png',image)[1].tobytes()
        with tempfile.TemporaryDirectory() as directory, patch.object(calibration,'CALIBRATION_DIR',Path(directory)):
            response = asyncio.run(calibration.preview_camera_image(UploadFile(file=io.BytesIO(encoded),filename='camera.png')))
            source_id = response.headers['X-Source-ID']
            path = calibration.saved_camera_preview(source_id)
            self.assertEqual(cv2.imread(str(path)).shape[:2],(720,1280))
            metadata = Path(directory)/'metadata'/'6'
            metadata.mkdir(parents=True)
            matrix = np.eye(3).ravel().tolist()
            (metadata/'audit.json').write_text(json.dumps(dict(approach_id='East_Bound',tag='cam_to_map',h_values=matrix,camera_source_id=source_id)))
            with patch.object(calibration,'get_latest_homography',AsyncMock(return_value=dict(h_values=matrix))):
                saved = asyncio.run(calibration.get_saved_camera_image('6','East_Bound','cam_to_map'))
                self.assertEqual(Path(saved.path),path)
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(calibration.get_saved_camera_image('6','East_Bound','cam_to_map_shifted'))
                self.assertEqual(error.exception.status_code,404)
            from routers import intersections
            legacy = Path(directory)/'registered.png'
            legacy.write_bytes(encoded)
            (metadata/'audit.json').write_text(json.dumps(dict(approach_id='East_Bound',tag='cam_to_map',h_values=matrix,camera_filename='registered.png')))
            with patch.object(calibration,'get_latest_homography',AsyncMock(return_value=dict(h_values=matrix,created_at='2026-10-19 12:00:00'))), \
                 patch.object(intersections,'CAMERA_DIR',Path(directory)), \
                 patch.object(intersections,'query_json',return_value=[dict(image_path=str(legacy))]) as query:
                saved = asyncio.run(calibration.get_saved_camera_image('6','East_Bound','cam_to_map'))
                self.assertEqual(Path(saved.path),legacy)
                self.assertIn("image_filename = 'registered.png'",query.call_args.args[0])
                self.assertIn("created_at <= toDateTime('2026-10-19 12:00:00')",query.call_args.args[0])
            with self.assertRaises(HTTPException):
                calibration.saved_camera_preview('../camera')

    def test_invalid_or_horizon_crossing_solver_output_is_rejected(self):
        points = [[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]]
        request = calibration.HomographyRequest(camera_points=points,ortho_points=points,
            ortho_size=[2000,2000])
        for matrix in (np.diag([1.,0.,1.]),
                       np.array([[1.,0.,0.],[0.,1.,0.],[.02,0.,-1.]])):
            with self.subTest(matrix=matrix), patch.object(calibration.cv2,'findHomography',
                    return_value=(matrix,np.ones((6,1),np.uint8))):
                with self.assertRaises(HTTPException) as error:
                    asyncio.run(calibration.compute_homography(request))
                self.assertEqual(error.exception.status_code,400)

    def test_reported_rmse_is_not_the_mean_reprojection_distance(self):
        points = np.array([[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]],float)
        targets = points + np.column_stack((np.arange(6),np.zeros(6)))
        request = calibration.HomographyRequest(camera_points=points.tolist(),
            ortho_points=targets.tolist(),ortho_size=[2000,2000])
        with patch.object(calibration.cv2,'findHomography',
                return_value=(np.eye(3),np.ones((6,1),np.uint8))):
            result = asyncio.run(calibration.compute_homography(request))
        self.assertAlmostEqual(result['mean_reprojection_error'],2.5)
        self.assertAlmostEqual(result['rmse_reprojection_error'],np.sqrt(55./6))

    def test_robust_solver_uses_desktop_fallback_when_first_method_has_no_model(self):
        points = [[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]]
        request = calibration.HomographyRequest(camera_points=points,ortho_points=points,
            ortho_size=[2000,2000])
        mask = np.ones((6,1),np.uint8)
        with patch.object(calibration.cv2,'findHomography',side_effect=[(None,None),(np.eye(3),mask),(np.eye(3),None)]) as solve:
            result = asyncio.run(calibration.compute_homography(request))
        self.assertEqual(solve.call_args_list[1].kwargs['method'],calibration.cv2.USAC_ACCURATE)
        self.assertEqual(result['method'],'USAC_ACCURATE')
        self.assertEqual(result['h_values'],np.eye(3).ravel().tolist())

    def test_robust_solver_supports_desktop_positional_signature(self):
        points = [[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]]
        request = calibration.HomographyRequest(camera_points=points,ortho_points=points,
            ortho_size=[2000,2000])
        with patch.object(calibration.cv2,'findHomography',side_effect=[TypeError('old signature'),
                (np.eye(3),np.ones((6,1),np.uint8)),(np.eye(3),None)]) as solve:
            result = asyncio.run(calibration.compute_homography(request))
        self.assertEqual(solve.call_args_list[1].args[3],15.)
        self.assertEqual(result['inlier_count'],6)

    def test_robust_solve_refits_accepted_points_before_reporting_quality(self):
        points = [[0,0],[100,0],[0,100],[100,100],[50,0],[0,50],[150,150]]
        mask = np.array([[1],[1],[1],[1],[1],[1],[0]],np.uint8)
        robust = np.array([[1.,0.,3.],[0.,1.,2.],[0.,0.,1.]])
        request = calibration.HomographyRequest(camera_points=points,ortho_points=points,
            camera_size=[1280,720],ortho_size=[2000,2000])
        with patch.object(calibration.cv2,'findHomography',side_effect=[(robust,mask),(np.eye(3),None)]) as solve:
            result = asyncio.run(calibration.compute_homography(request))
        self.assertEqual(solve.call_count,2)
        np.testing.assert_array_equal(solve.call_args.args[0],np.array(points[:6]))
        self.assertEqual(solve.call_args.args[2],0)
        self.assertEqual(result['h_values'],np.eye(3).ravel().tolist())
        self.assertEqual(result['inlier_count'],6)
        self.assertEqual(result['inlier_mask'],[True]*6+[False])

    def test_wrong_coordinate_space_or_outside_points_cannot_be_saved(self):
        points = [[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]]
        for camera_size, ortho_size, camera_points in (
                ([1920,1080],[1800,900],points),
                ([1280,720],[],points),
                ([1280,720],[1800,900],points[:-1]+[[1300,100]])):
            with self.subTest(camera_size=camera_size,ortho_size=ortho_size):
                request = calibration.SaveHomographyRequest(intersection_id='6',approach_id='East_Bound',
                    h_values=np.eye(3).ravel().tolist(),camera_points=camera_points,ortho_points=points,
                    camera_size=camera_size,ortho_size=ortho_size)
                with patch.object(calibration,'compute_homography',AsyncMock()) as compute, patch.object(calibration,'insert_clickhouse_json') as insert:
                    with self.assertRaises(HTTPException) as error:
                        asyncio.run(calibration.save_homography(request))
                self.assertEqual(error.exception.status_code,400)
                compute.assert_not_called()
                insert.assert_not_called()

    def test_failed_calibration_quality_cannot_replace_active_matrix(self):
        request = calibration.SaveHomographyRequest(
            intersection_id='6', approach_id='East_Bound', h_values=np.eye(3).ravel().tolist(),
            camera_points=[[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]],
            ortho_points=[[0,0],[100,0],[0,100],[100,100],[50,0],[0,50]],
            ortho_size=[1800,900],
        )
        failed = {'quality': 'review', 'quality_issues': ['95th-percentile reprojection error exceeds 8 pixels']}
        with patch.object(calibration, 'compute_homography', AsyncMock(return_value=failed)), patch.object(calibration, 'insert_clickhouse_json') as insert:
            with self.assertRaises(HTTPException) as error:
                asyncio.run(calibration.save_homography(request))
        self.assertEqual(error.exception.status_code,400)
        insert.assert_not_called()

    def test_orthophoto_preview_reports_original_pixel_scale(self):
        width, height = 1800, 900
        with MemoryFile() as memory:
            with memory.open(driver='GTiff', width=width, height=height, count=3,
                             dtype='uint8') as dataset:
                pixels = np.zeros((height, width), dtype='uint8')
                pixels[:, 300:900] = 180
                for band in range(1, 4):
                    dataset.write(pixels, band)
            with tempfile.TemporaryDirectory() as directory, patch.object(calibration, 'CALIBRATION_DIR', Path(directory)):
                upload = UploadFile(file=io.BytesIO(memory.read()), filename='ortho.tif')
                response = asyncio.run(calibration.preview_orthophoto(upload))
        self.assertAlmostEqual(float(response.headers['X-Scale-X']), 1280 / width)
        self.assertAlmostEqual(float(response.headers['X-Scale-Y']), 640 / height)


if __name__ == '__main__':
    unittest.main()
