import asyncio
import json
import unittest
from unittest.mock import Mock, patch
from routers import jobs


class TrackingRetryTests(unittest.TestCase):
    def test_recalculation_carries_exact_motion_evidence_metadata(self):
        metadata={'motion_quality':{'path':'/tracking/exact-attempt-quality.jsonl','experimental':True}}
        job=dict(id='protected-job',path='source.mp4',filename='source.mp4',intersection_id='6',
                 approach_id='East_Bound',content_sha256='a'*64,braking_only=1,processing=metadata)
        connection,channel=Mock(),Mock()
        with patch.object(jobs,'get_rabbitmq_channel',return_value=(connection,channel)):
            jobs.publish_job(job)
        payload=json.loads(channel.basic_publish.call_args.kwargs['body'])
        self.assertEqual(payload['processing'],metadata)
        self.assertTrue(payload['braking_only'])
        self.assertFalse(payload['force_tracking'])

    def test_published_new_full_job_cannot_reuse_an_older_jobs_tracks(self):
        job = {'id':'new-job','path':'source.mp4','filename':'source.mp4',
               'intersection_id':'6','content_sha256':'same-video-content'}
        for saved, expected in (
            ({}, True),
            ({'calibration':{'selected_tag':'camera'}}, True),
            ({'calibration':{'fingerprint':'completed-tracking'}}, False),
            ({'braking_only':1}, False),
            ({'calibration':{'fingerprint':'completed-tracking'},'force_tracking':True}, True),
        ):
            with self.subTest(saved=saved):
                connection, channel = Mock(), Mock()
                with patch.object(jobs,'get_rabbitmq_channel',return_value=(connection,channel)):
                    jobs.publish_job({**job, **saved})
                message=json.loads(channel.basic_publish.call_args.kwargs['body'])
                self.assertEqual(message['force_tracking'],expected)
                self.assertEqual(message['content_sha256'],job['content_sha256'])

    def test_retry_reruns_partial_tracking_but_preserves_completed_or_braking_only_data(self):
        for calibration, braking_only, expected in (
            (None,0,True), ({'tag':'view'},0,True),
            ({'tag':'view','fingerprint':'complete'},0,False), (None,1,False)):
            with self.subTest(calibration=calibration,braking_only=braking_only):
                job={'id':'job','status':'failed','path':'source.mp4',
                     'calibration':calibration,'braking_only':braking_only}
                with patch.object(jobs,'get_job',return_value=job),patch.object(jobs,'safe_upload_path') as source, \
                     patch.object(jobs,'cancel_marker'),patch.object(jobs,'retry_job',return_value=job.copy()), \
                     patch.object(jobs,'publish_job') as publish:
                    source.return_value.is_file.return_value=True
                    asyncio.run(jobs.retry_failed_job('job'))
                self.assertEqual(publish.call_args.args[0]['force_tracking'],expected)
