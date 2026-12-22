import unittest
from unittest.mock import Mock,patch
from affine import Affine
from rasterio.crs import CRS
from services.desktop_compat import desktop_geometry_record,sync_desktop_geometry
from routers import desktop
from fastapi import HTTPException

class DesktopCompatibilityTests(unittest.TestCase):
    def test_geometry_roundtrips_native_units_and_reprojects_pixels(self):
        for crs in ('EPSG:32617','EPSG:6438'):
            factor=CRS.from_string(crs).linear_units_factor[1]
            transform=Affine(.5,0,1000,0,-.5,2000)
            grid=dict(crs=crs,unit_scale=factor,transform=list(transform)[:6],size=[100,100])
            pixel=dict(stopbar=[(10.,10.),(30.,10.)],divider=[(50.,0.),(50.,90.)])
            record=dict(intersection_id='6',approach_id='East_Bound',crs=crs)
            for kind,points in pixel.items():record[kind+'_points_m']=[v*factor for p in points for v in transform*p]
            row=desktop_geometry_record(record,grid)
            for kind,points in pixel.items():
                for index,point in enumerate(points,1):
                    self.assertAlmostEqual(row[f'{kind}_px_x{index}'],point[0])
                    self.assertAlmostEqual(row[f'{kind}_px_y{index}'],point[1])
                    self.assertAlmostEqual(row[f'{kind}_u_x{index}']*factor,record[kind+'_points_m'][(index-1)*2])
            self.assertAlmostEqual(row['braking_window_u']*factor,80.)
            response=Mock(ok=True);response.json.return_value={'data':[row]}
            with patch('services.desktop_compat.clickhouse_query',return_value=response) as query:
                self.assertEqual(sync_desktop_geometry(record,grid)['status'],'unchanged')
                self.assertEqual(query.call_count,2,'Do not append duplicate compatibility rows')

    def test_export_refuses_stale_mapping_before_loading_or_archiving_data(self):
        def mark(rows,intersection):
            self.assertEqual(intersection,'6');self.assertEqual(rows,[{'video':'clip','approach_id':'East_Bound'}])
            rows[0]['needs_recalculation']=True
        with patch.object(desktop,'query',return_value=[{'video':'clip','n':10}]) as query,patch.object(desktop,'scope_jobs',return_value={}),patch.object(desktop,'mark_calibration_staleness',side_effect=mark),patch.object(desktop.tempfile,'TemporaryFile') as output:
            with self.assertRaises(HTTPException) as error:desktop.export_desktop('6','East_Bound',None)
            self.assertEqual(error.exception.status_code,409);query.assert_called_once();output.assert_not_called()

    def test_export_discards_snapshot_if_mapping_changes_while_building(self):
        import io,tempfile
        from pathlib import Path
        output=io.BytesIO();calls=[]
        def mark(rows,intersection):
            calls.append(intersection)
            if len(calls)==2:rows[0]['needs_recalculation']=True
        with tempfile.TemporaryDirectory() as directory:
            ortho=Path(directory)/'ortho.tif';ortho.write_bytes(b'test-only archive member')
            def query(sql,parquet=False):
                if parquet:return b'PAR1test'
                if 'SELECT video,count()' in sql:return [{'video':'clip','n':10}]
                if 'SELECT ortho_path' in sql:return [{'ortho_path':str(ortho)}]
                if 'SELECT * FROM' in sql and 'geometry_metadata' in sql:return [{'created_at':'2026-10-20 00:00:00'}]
                if 'SELECT count()' in sql:return [{'n':0}]
                return []
            with patch.object(desktop,'query',side_effect=query),patch.object(desktop,'scope_jobs',return_value={'job':'same'}),patch.object(desktop,'mark_calibration_staleness',side_effect=mark),patch.object(desktop.rasterio,'open'),patch.object(desktop,'ortho_grid',return_value={}),patch.object(desktop,'desktop_geometry_record',return_value={}),patch.object(desktop.tempfile,'TemporaryFile',return_value=output):
                with self.assertRaises(HTTPException) as error:desktop.export_desktop('6','East_Bound',None)
            self.assertEqual(error.exception.status_code,409);self.assertEqual(len(calls),2);self.assertTrue(output.closed)

    def test_video_download_preserves_content_identity_in_the_filename(self):
        with patch.object(desktop,'get_processed_video',return_value=Mock(path='/output/clip_track_smooth.mp4')):
            response=desktop.download_desktop_video('0123456789abcdef__clip.mp4')
        self.assertIn('0123456789abcdef__clip_track_smooth.mp4',response.headers['content-disposition'])

    def test_export_refuses_incomplete_recordings(self):
        job=dict(id='job',filename='clip.mp4',intersection_id='6',approach_id='East_Bound',status='processing',updated_at='now')
        with patch.object(desktop,'list_jobs',return_value=[job]):
            with self.assertRaises(HTTPException) as error:desktop.scope_jobs('6','East_Bound',{'clip.mp4'})
        self.assertEqual(error.exception.status_code,409)

    def test_export_rejects_empty_or_oversized_scope_before_creating_an_archive(self):
        for inventory,status in (([],404),([{'video':'clip','n':desktop.MAX_ROWS+1}],413)):
            with patch.object(desktop,'query',return_value=inventory):
                with self.assertRaises(HTTPException) as error:desktop.export_desktop('6','East_Bound',None)
            self.assertEqual(error.exception.status_code,status)
