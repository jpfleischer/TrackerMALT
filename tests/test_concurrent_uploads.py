"""Run in the API environment: python -m unittest discover -s tests -p test_concurrent_uploads.py."""
import asyncio
import io
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi import UploadFile
from routers import jobs


class ConcurrentUploads(unittest.IsolatedAsyncioTestCase):
    async def test_profile_is_retained_and_cannot_change_mid_upload(self):
        identifier = str(uuid.uuid4())
        async def chunk(data, offset, tag):
            return await jobs.upload_video_chunk(file=UploadFile(file=io.BytesIO(data), filename="renamed.mp4"),
                upload_id=identifier, offset=offset, total=9, filename="renamed.mp4",
                intersection_id="6", approach_id="East_Bound", accel_g=.25, speed_drop=.6,
                calibration_tag=tag)
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "UPLOAD_DIR", Path(directory)), \
             patch.object(jobs, "get_intersection_readiness", return_value={"ready":True}) as readiness, \
             patch.object(jobs, "upload_video", return_value={"job_id":"one"}) as finalize:
            await chunk(b"first", 0, "alternate_view")
            with self.assertRaises(jobs.HTTPException) as error:
                await chunk(b"last", 5, "wrong_view")
            self.assertEqual(error.exception.status_code, 409)
            await chunk(b"last", 5, "alternate_view")
            self.assertEqual(finalize.call_args.args[-1], "alternate_view")
            readiness.assert_called_once_with("6", "East_Bound", "alternate_view", "renamed.mp4")

    async def test_retry_replays_received_chunks_without_duplicate_bytes(self):
        identifier = str(uuid.uuid4())
        async def finalize(file, intersection, approach, accel_g, speed_drop, calibration_tag):
            self.assertEqual(await file.read(), b"firstlast")
            return {"job_id": "one"}
        async def chunk(data, offset):
            return await jobs.upload_video_chunk(file=UploadFile(file=io.BytesIO(data), filename="test.mp4"),
                upload_id=identifier, offset=offset, total=9, filename="test.mp4",
                intersection_id="1", approach_id="camera", accel_g=.25, speed_drop=.6)
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "UPLOAD_DIR", Path(directory)), patch.object(jobs, "get_intersection_readiness", return_value={"ready": True}), patch.object(jobs, "upload_video", side_effect=finalize) as finalizer:
            await chunk(b"first", 0)
            await chunk(b"first", 0)
            result = await chunk(b"last", 5)
            self.assertTrue(result["complete"])
            self.assertEqual(await chunk(b"first", 0), result)
            self.assertEqual(finalizer.call_count, 1)

    async def test_two_uploads_finalize_together_and_retry_is_idempotent(self):
        entered = 0
        both_entered = asyncio.Event()

        async def finalize(file, intersection, approach, accel_g, speed_drop, calibration_tag):
            self.assertEqual((accel_g, speed_drop), (0.3, 0.8))
            nonlocal entered
            entered += 1
            if entered == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2)
            return {"job_id": str(entered)}

        async def upload(identifier):
            return await jobs.upload_video_chunk(
                file=UploadFile(file=io.BytesIO(b"video"), filename="same.mp4"),
                upload_id=identifier, offset=0, total=5, filename="same.mp4",
                intersection_id="1", approach_id="toward_cam_main",
                accel_g=0.3, speed_drop=0.8,
            )

        first, second = str(uuid.uuid4()), str(uuid.uuid4())
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(jobs, "UPLOAD_DIR", Path(directory)), \
                patch.object(jobs, "get_intersection_readiness", return_value={"ready": True}), \
                patch.object(jobs, "upload_video", side_effect=finalize):
            results = await asyncio.gather(upload(first), upload(second))
            self.assertTrue(all(result["complete"] for result in results))
            self.assertEqual(await upload(first), results[0])
            self.assertEqual(entered, 2)
