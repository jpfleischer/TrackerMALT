import unittest
from unittest.mock import Mock,patch
from fastapi import HTTPException
from services import event_freshness as freshness
from routers import tracksviewer

H=[1.,0.,0.,0.,1.,0.,0.,0.,1.]
class EventFreshnessTests(unittest.TestCase):
    def job(self,tag='used',**extra):
        return dict(filename='clip.mp4',intersection_id='6',approach_id='East',
                    status='done',updated_at='2026-10-20',calibration=dict(tag=tag,h_values=H.copy()),**extra)
    def event(self,**extra):
        return dict(video='clip.mp4',approach_id='East',needs_recalculation=False,**extra)
    def apply(self,events,jobs,rows):
        response=Mock(ok=True);response.json.return_value={'data':rows}
        with patch.object(freshness,'list_jobs',return_value=jobs),patch.object(freshness,'clickhouse_query',return_value=response) as query:
            freshness.mark_calibration_staleness(events,'6')
        return query
    def test_only_the_profile_actually_used_affects_a_video(self):
        events=[self.event()]
        self.apply(events,[self.job()],[dict(approach_id='East',tag='used',h_values=H),dict(approach_id='East',tag='another',h_values=[2.]*9)])
        self.assertFalse(events[0]['needs_recalculation'])
        self.apply(events,[self.job()],[dict(approach_id='East',tag='used',h_values=[2.]*9)])
        self.assertTrue(events[0]['needs_recalculation'])
    def test_identical_matrix_resave_is_not_stale(self):
        events=[self.event()];self.apply(events,[self.job()],[dict(approach_id='East',tag='used',h_values=[int(x) for x in H])]);self.assertFalse(events[0]['needs_recalculation'])
    def test_missing_profile_or_incomplete_analysis_is_not_current(self):
        for rows,status in [([], 'done'),([dict(approach_id='East',tag='used',h_values=H)],'processing')]:
            job=self.job();job['status']=status;events=[self.event()];self.apply(events,[job],rows);self.assertTrue(events[0]['needs_recalculation'])
    def test_preserves_geometry_warning_and_unknown_legacy_mapping(self):
        events=[self.event()];events[0]['needs_recalculation']=True
        self.apply(events,[self.job()],[dict(approach_id='East',tag='used',h_values=H)]);self.assertTrue(events[0]['needs_recalculation'])
        legacy=[self.event()];job=self.job();job['calibration']=None
        query=self.apply(legacy,[job],[]);self.assertFalse(legacy[0]['needs_recalculation']);query.assert_not_called()
    def test_hash_identity_and_latest_job_are_respected(self):
        old=self.job();old['updated_at']='2026-10-19';old['calibration']['h_values']=[2.]*9
        current=self.job(content_sha256='a'*64);events=[self.event()];events[0]['video']='a'*16+'__clip.mp4'
        wrong=self.job(content_sha256='b'*64);wrong['calibration']['h_values']=[2.]*9
        self.apply(events,[old,wrong,current],[dict(approach_id='East',tag='used',h_values=H)]);self.assertFalse(events[0]['needs_recalculation'])
        newest=self.job();latest=[self.event()];self.apply(latest,[old,newest],[dict(approach_id='East',tag='used',h_values=H)]);self.assertFalse(latest[0]['needs_recalculation'])
    def test_failed_verification_does_not_silently_claim_current(self):
        with patch.object(freshness,'list_jobs',return_value=[self.job()]),patch.object(freshness,'clickhouse_query',return_value=Mock(ok=False)):
            with self.assertRaises(HTTPException):freshness.mark_calibration_staleness([self.event()],'6')
    def test_event_list_applies_calibration_check(self):
        import json
        row=self.event();row.update(intersection_id='6')
        response=Mock(ok=True,text=json.dumps(row))
        def mark(events,intersection):self.assertEqual(intersection,'6');events[0]['needs_recalculation']=True
        with patch.object(tracksviewer,'ch_query',return_value=response),patch.object(tracksviewer,'mark_calibration_staleness',side_effect=mark):
            page=tracksviewer.list_braking_events('6','East',None,limit=500,offset=0)
        self.assertTrue(page['events'][0]['needs_recalculation'])

class EventMapFreshnessTests(unittest.TestCase):
    job=EventFreshnessTests.job
    event=EventFreshnessTests.event
    apply=EventFreshnessTests.apply
    # Exercise map checks using the same saved mapping fields as processing.
    def grid_job(self):
        job=self.job();job['calibration'].update(ortho_size=[100,80],transform=[1.,0.,1000.,0.,-1.,2000.],unit_scale=1.,crs='EPSG:32617')
        return job
    def grid(self):
        return dict(size=[100,80],transform=[1.,0.,1000.,0.,-1.,2000.],unit_scale=1.,crs='EPSG:32617')
    def check_grid(self,grid):
        events=[self.event(),self.event()]
        with patch.object(freshness,'current_map_grids',return_value={} if grid is None else {'East':grid}) as maps:
            self.apply(events,[self.grid_job()],[dict(approach_id='East',tag='used',h_values=H)])
            maps.assert_called_once_with('6',{'East'})
        return events
    def test_matching_map_and_equivalent_crs_remain_current(self):
        grid=self.grid();grid['crs']='urn:ogc:def:crs:EPSG::32617'
        self.assertFalse(any(e['needs_recalculation'] for e in self.check_grid(grid)))
    def test_crop_scale_dimensions_units_and_crs_changes_are_stale(self):
        changes=[{'transform':[1.,0.,1001.,0.,-1.,2000.]}, {'transform':[2.,0.,1000.,0.,-2.,2000.]}, {'size':[101,80]}, {'unit_scale':.3048}, {'crs':'EPSG:32618'}]
        for change in changes:
            with self.subTest(change=change):
                grid={**self.grid(),**change};self.assertTrue(all(e['needs_recalculation'] for e in self.check_grid(grid)))
    def test_missing_or_unreadable_map_cannot_verify_ground_coordinates(self):
        self.assertTrue(all(e['needs_recalculation'] for e in self.check_grid(None)))
    def test_map_reader_rejects_escape_and_skips_unselected_approaches(self):
        from pathlib import Path
        response=Mock(ok=True);response.json.return_value={'data':[dict(approach_id='East',ortho_path='/outside/map.tif'),dict(approach_id='Other',ortho_path='/maps/other.tif')]}
        with patch.object(freshness,'ORTHO_DIR',Path('/maps')),patch.object(freshness,'clickhouse_query',return_value=response),patch.object(freshness.rasterio,'open') as opening:
            self.assertEqual(freshness.current_map_grids('6',{'East'}),{});opening.assert_not_called()
    def test_map_reader_uses_metadata_without_reading_raster_pixels(self):
        from pathlib import Path
        from affine import Affine
        from rasterio.crs import CRS
        response=Mock(ok=True);response.json.return_value={'data':[dict(approach_id='East',ortho_path='/maps/map.tif')]}
        dataset=Mock(width=100,height=80,transform=Affine(1.,0.,1000.,0.,-1.,2000.),crs=CRS.from_epsg(32617))
        context=Mock();context.__enter__=Mock(return_value=dataset);context.__exit__=Mock(return_value=False)
        with patch.object(freshness,'ORTHO_DIR',Path('/maps')),patch.object(freshness,'clickhouse_query',return_value=response),patch.object(freshness.rasterio,'open',return_value=context) as opening:
            self.assertEqual(freshness.current_map_grids('6',{'East'}),{'East':self.grid()});opening.assert_called_once();dataset.read.assert_not_called()

class ActualGeometryFreshnessTests(unittest.TestCase):
    def run_check(self, points=None, failed_query=False, status="done"):
        job=EventFreshnessTests().job();job['calibration']=None;job['status']=status
        job['processing']={'braking':{'geometry':{'stopbar_center':[2.,0.],'divider_p1':[0.,-10.],'divider_p2':[0.,10.],'crs':'EPSG:32617'}}}
        # Geometry changed at 10:00:05 during a calculation published at 10:00:10.
        # The old publication-time comparison has already returned false.
        event=EventFreshnessTests().event(created_at='2026-10-22 10:00:10')
        row=dict(intersection_id='6',approach_id='East',stopbar_points_m=points or [1.,0.,3.,0.],divider_points_m=[0.,-10.,0.,10.],crs='EPSG:32617',created_at='2026-10-22 10:00:05')
        response=Mock(ok=not failed_query);response.json.return_value={'data':[] if points==[] else [row]}
        with patch.object(freshness,'list_jobs',return_value=[job]),patch.object(freshness,'clickhouse_query',return_value=response):freshness.mark_calibration_staleness([event],'6')
        return event
    def test_geometry_edit_during_calculation_is_stale_despite_newer_publication(self):
        self.assertTrue(self.run_check([2.,0.,4.,0.])['needs_recalculation'])
    def test_incomplete_geometry_run_cannot_claim_current(self):
        self.assertTrue(self.run_check(status='failed')['needs_recalculation'])
    def test_actual_matching_inputs_remain_current(self):
        self.assertFalse(self.run_check()['needs_recalculation'])
    def test_missing_geometry_cannot_claim_current(self):
        self.assertTrue(self.run_check([])['needs_recalculation'])
    def test_failed_geometry_verification_does_not_claim_current(self):
        with self.assertRaises(HTTPException):self.run_check(failed_query=True)


if __name__=='__main__':unittest.main()
