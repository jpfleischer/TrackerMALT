import io,tempfile,unittest,uuid
from pathlib import Path
from unittest.mock import patch
from fastapi import UploadFile,HTTPException
from routers import jobs

READY=dict(registered=True,orthophoto=True,calibration=True,geometry=True,ready=True)
class UploadGeometryTests(unittest.IsolatedAsyncioTestCase):
    async def check_upload(self,chunked=False,missing=True):
        valid=dict(READY);invalid=dict(READY,geometry=False,ready=False)
        with tempfile.TemporaryDirectory() as directory,patch.object(jobs,'UPLOAD_DIR',Path(directory)),patch.object(jobs,'get_intersection_readiness',side_effect=([valid,invalid] if chunked else [invalid if missing else valid])),patch.object(jobs,'find_duplicate_job',return_value=None),patch.object(jobs,'create_job',return_value={}) as created,patch.object(jobs,'update_job'),patch.object(jobs,'get_job',return_value={'id':'test'}),patch.object(jobs,'publish_job') as published:
            file=UploadFile(file=io.BytesIO(b'video'),filename='test.mp4')
            async def request():
                if chunked:return await jobs.upload_video_chunk(file=file,upload_id=str(uuid.uuid4()),offset=0,total=5,filename='test.mp4',intersection_id='6',approach_id='East_Bound',accel_g=.25,speed_drop=.6,calibration_tag=None)
                return await jobs.upload_video(file,'6','East_Bound',.25,.6,None)
            if missing:
                with self.assertRaises(HTTPException) as error:await request()
                self.assertEqual(error.exception.status_code,409);self.assertIn('geometry',error.exception.detail)
                created.assert_not_called();published.assert_not_called();self.assertFalse((Path(directory)/'intersection_6').exists())
            else:
                result=await request();self.assertEqual(result['status'],'success');created.assert_called_once();published.assert_called_once()
    async def test_direct_upload_requires_geometry_before_saving_video_or_queueing(self):
        await self.check_upload()
    async def test_final_chunk_rechecks_geometry_if_setup_changed_during_transfer(self):
        await self.check_upload(chunked=True)
    async def test_ready_intersection_still_accepts_upload(self):
        await self.check_upload(missing=False)

if __name__=='__main__':unittest.main()
