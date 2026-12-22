import unittest
import tempfile
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from services.calibration_grid import save_binding, ortho_grid
from unittest.mock import Mock, patch
from fastapi import HTTPException
from routers import jobs


class CalibrationProfileTests(unittest.TestCase):
    def readiness(self, directory, *, geometry_count=1, matrix=None, binding=True, stale=False, video=None, geometry_record=None, geometry_ok=True):
        matrix = np.eye(3) if matrix is None else matrix
        path = Path(directory)/'map.tif'
        with rasterio.open(path,'w',driver='GTiff',width=100,height=100,count=1,dtype='uint8',
                crs='EPSG:32617',transform=from_origin(0.,100.,.1,.1)) as dataset:
            grid = ortho_grid(dataset)
        tag = 'cam_to_map_shifted' if video=='hiv00428.mp4' else 'cam_to_map'
        if binding:
            saved_grid = dict(grid,transform=[.1,0,10.,0,-.1,100.]) if stale else grid
            save_binding(directory,'6','East_Bound',tag,matrix,saved_grid)
        registered = Mock(ok=True);registered.json.return_value={'data':[{'approach_id':'East_Bound','ortho_path':str(path)}]}
        status = Mock(ok=True);status.json.return_value={'data':[{'calibration_count':1,'geometry_count':geometry_count}]}
        profile = Mock(ok=True);profile.json.return_value={'data':[{'h_values':matrix.reshape(-1).tolist()}]}
        geometry=Mock(ok=geometry_ok);geometry.json.return_value={'data':[geometry_record or dict(crs='EPSG:32617',stopbar_points_m=[1.,99.,3.,99.],divider_points_m=[5.,100.,5.,91.])]}
        with patch.object(jobs,'clickhouse_query',side_effect=[registered,status,profile,geometry]) as query, patch.dict('os.environ',{'CALIBRATION_DIR':directory}):
            result = jobs.get_intersection_readiness('6','East_Bound',None,video)
        if video:
            self.assertTrue(any("tag='cam_to_map_shifted'" in call.args[0] for call in query.call_args_list if "SELECT h_values" in call.args[0]))
        return result

    def test_braking_upload_is_not_ready_without_saved_geometry(self):
        for count,expected in ((0,False),(1,True)):
            with tempfile.TemporaryDirectory() as directory:
                result = self.readiness(directory,geometry_count=count)
            self.assertEqual(result['ready'],expected)
            self.assertTrue(result['geometry_required'])

    def test_calibration_must_be_valid_and_bound_to_the_current_grid(self):
        for options in ({'matrix':np.zeros((3,3))},{'binding':False},{'stale':True}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                result = self.readiness(directory,**options)
                self.assertFalse(result['ready'])
                self.assertFalse(result['calibration'])
                self.assertTrue(result['calibration_issue'])
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(self.readiness(directory,video='hiv00428.mp4')['ready'])

    def test_present_but_invalid_geometry_is_not_ready_for_tracking(self):
        valid=dict(crs='EPSG:32617',stopbar_points_m=[1.,99.,3.,99.],divider_points_m=[5.,100.,5.,91.])
        changes=[{'crs':'EPSG:32618'},{'crs':'invalid-crs'}, {'stopbar_points_m':[20.,99.,22.,99.]}, {'divider_points_m':[5.,100.,5.,89.]}, {'stopbar_points_m':[1.,99.]}, {'stopbar_points_m':[1.,99.,1.2,99.]}, {'stopbar_points_m':[float('nan'),99.,3.,99.]}, {'divider_points_m':[5.,100.,5.,100.]}, {'stopbar_points_m':[4.,99.,6.,99.]}]
        for change in changes:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as directory:
                result=self.readiness(directory,geometry_record={**valid,**change})
                self.assertFalse(result['ready']);self.assertFalse(result['geometry']);self.assertTrue(result['geometry_issue']);self.assertTrue(result['calibration'])
    def test_equivalent_geometry_crs_and_half_metre_stop_line_are_ready(self):
        record=dict(crs='urn:ogc:def:crs:EPSG::32617',stopbar_points_m=[1.,99.,1.5,99.],divider_points_m=[5.,100.,5.,91.])
        with tempfile.TemporaryDirectory() as directory:result=self.readiness(directory,geometry_record=record)
        self.assertTrue(result['ready']);self.assertIsNone(result['geometry_issue'])
    def test_geometry_query_failure_cannot_claim_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(HTTPException) as error:self.readiness(directory,geometry_ok=False)
        self.assertEqual(error.exception.status_code,502)

    def test_profile_selection_is_scoped_and_queue_failure_restores_previous_mapping(self):
        job = {'id':'job','status':'done','path':'source.mp4','intersection_id':'6',
               'approach_id':'East_Bound','message':'done','calibration':{'tag':'old','fingerprint':'old-version'}}
        response = Mock(ok=True)
        response.json.return_value = {'data':[{'count':1}]}
        with patch.object(jobs,'get_job',return_value=job), patch.object(jobs,'safe_upload_path') as source, \
             patch.object(jobs,'cancel_marker'), patch.object(jobs,'clickhouse_query',return_value=response) as query, \
             patch.object(jobs,'update_job') as update, patch.object(jobs,'publish_job',side_effect=RuntimeError('queue unavailable')):
            source.return_value.is_file.return_value=True
            with self.assertRaises(HTTPException) as error:
                jobs.recalculate_braking('job',.25,.6,'new_view')
        self.assertEqual(error.exception.status_code,503)
        self.assertIn("approach_id='East_Bound'",query.call_args.args[0])
        self.assertEqual(update.call_args_list[0].kwargs['calibration']['selected_tag'],'new_view')
        self.assertEqual(update.call_args.kwargs['calibration'],job['calibration'])


if __name__ == '__main__':
    unittest.main()
