"""Exercise actual queue callbacks without loading models or modifying stored data."""
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
from affine import Affine
from rasterio.crs import CRS
import app
from braking.geometry import Geometry


class WorkerBrakingReuseTests(unittest.TestCase):
    def test_cpu_jobs_reuse_listener_refresh_inputs_and_full_jobs_still_recycle(self):
        for mode in ('braking', 'existing', 'failed', 'ack_failed', 'tracking',
                     'old_cancel', 'current_cancel', 'mid_cancel', 'stale', 'state_unavailable', 'skip_check_unavailable',
                     'protected_braking','protected_tracking','protected_missing','protected_invalid'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                root=Path(folder);video=root/'source.mp4';video.touch();digest='a'*64
                cache=root/'state/timestamps'/((digest[:16]+'__source.mp4')+'.json')
                cache.parent.mkdir(parents=True)
                cache.write_text(json.dumps({'content_sha256':digest,'start_time':'2025-02-13T08:49:47'}))
                stack.enter_context(patch.dict('os.environ',{'RBBT_USR':'test','RBBT_PSW':'test','RBBT_IP':'test','qname':'test','CH_ENABLED':'1'},clear=True))
                if mode.startswith('protected_'):
                    stack.enter_context(patch.dict('os.environ',{'BRAKING_REJECT_BOX_JUMPS':'true'}))
                quality_loader=stack.enter_context(patch('braking.quality.load_quality',return_value={42:[(1.,2.)]}))
                if mode=='protected_invalid':quality_loader.side_effect=ValueError('Malformed motion-quality evidence')
                stack.enter_context(patch.object(app,'VIDEO_BASE',root));stack.enter_context(patch.object(app,'CONTROL_DIR',root/'control'))
                control=root/'control';control.mkdir()
                if mode in ('old_cancel','current_cancel'):
                    attempt=6 if mode=='old_cancel' else 7
                    (control/f'job0.attempt-{attempt}.cancel').touch()
                active=stack.enter_context(patch.object(app,'job_attempt_is_active',create=True,return_value=mode!='stale'))
                if mode=='state_unavailable':active.side_effect=OSError('State database unavailable')
                model=stack.enter_context(patch.object(app,'YOLO'));stack.enter_context(patch.object(app,'tracking_provenance',return_value={}))
                client=stack.enter_context(patch.object(app,'ClickHouseHTTP')).return_value
                client.db='trajectories';client._post_sql.return_value.text='/registered/map.tif'
                client.video_already_ingested.return_value=mode=='existing'
                if mode=='skip_check_unavailable':client.video_already_ingested.side_effect=RuntimeError('Lookup unavailable')
                connection=stack.enter_context(patch.object(app.pika,'BlockingConnection')).return_value
                channel=connection.channel.return_value;channel.is_open=True
                dataset=Mock(width=200,height=200,transform=Affine.identity(),crs=CRS.from_epsg(32617))
                opened=stack.enter_context(patch.object(app.rio,'open',return_value=dataset))
                matrices=[np.eye(3),np.array([[1.,0.,10.],[0.,1.,0.],[0.,0.,1.]])]
                homography=stack.enter_context(patch.object(app,'load_latest_homography_from_clickhouse',side_effect=matrices))
                stack.enter_context(patch.object(app,'require_binding'))
                stack.enter_context(patch.object(app,'source_video_metadata',return_value=(15.,1920,1080)))
                sync=stack.enter_context(patch.object(app,'synchronize_trajectories',return_value=False))
                stack.enter_context(patch.object(app,'repair_unmapped_trajectories',return_value=False))
                tracking=stack.enter_context(patch.object(app,'process_video_smoothed',return_value=root/'processed.mp4'))
                stack.enter_context(patch.object(app,'get_video_duration_seconds',return_value=60.))
                stack.enter_context(patch.object(app,'publish_log'))
                statuses=stack.enter_context(patch.object(app,'publish_job_status'))
                geometries=[Geometry('6','East_Bound',(2.,0.),80.,(0.,-10.),(0.,10.)),
                            Geometry('6','East_Bound',(3.,0.),80.,(0.,-10.),(0.,10.))]
                def detect(*args, **kwargs):
                    if mode=='failed':raise RuntimeError('calculation failed')
                    if mode=='mid_cancel':
                        (control/'job0.attempt-7.cancel').touch()
                        kwargs['should_cancel']()
                        raise AssertionError('Matching generation cancellation was ignored')
                    kwargs['on_geometry'](geometries[detect_mock.call_count-1])
                    return 15
                detect_mock=stack.enter_context(patch.object(app,'detect_and_store_braking_events',side_effect=detect))
                if mode=='ack_failed':channel.basic_ack.side_effect=RuntimeError('ack failed')
                reusable=mode in ('braking','existing','old_cancel','protected_braking')
                count=2 if reusable or mode=='current_cancel' else 1
                def consume():
                    callback=channel.basic_consume.call_args.kwargs['on_message_callback']
                    for i in range(count):
                        index=0 if mode=='current_cancel' else i
                        message={'type':'trackermalt.job','job_id':'job'+str(index),'attempt':7+index,'path':str(video),
                            'content_sha256':digest,'intersection_id':'6','approach_id':'East_Bound',
                            'force_tracking':mode in ('tracking','protected_tracking'),'braking_only':mode not in ('existing','tracking','skip_check_unavailable','protected_tracking'),
                            'braking_settings':{'accel_g':.25+i*.01,'speed_drop':.6}}
                        if mode in ('protected_braking','protected_invalid'):
                            message['processing']={'motion_quality':{'path':str(root/'completed-quality.jsonl')}}
                        callback(channel,Mock(delivery_tag=i+1),None,json.dumps(message).encode())
                channel.start_consuming.side_effect=consume
                app.main()
                measured=0 if mode in ('current_cancel','stale','state_unavailable') else count
                self.assertEqual(channel.stop_consuming.call_count,0 if reusable or mode=='stale' else count)
                self.assertEqual(homography.call_count,measured)
                self.assertEqual(opened.call_count,measured)
                self.assertEqual(detect_mock.call_count,0 if mode in ('skip_check_unavailable','protected_missing','protected_invalid') else measured)
                if mode in ('protected_braking','protected_tracking'):
                    self.assertEqual(quality_loader.call_count,measured)
                    self.assertTrue(all(c.kwargs['motion_quality']=={42:[(1.,2.)]} for c in detect_mock.call_args_list))
                elif mode=='protected_missing':
                    quality_loader.assert_not_called();detect_mock.assert_not_called();tracking.assert_not_called()
                elif mode=='protected_invalid':
                    quality_loader.assert_called_once();detect_mock.assert_not_called();tracking.assert_not_called()
                if mode=='stale':
                    active.assert_called_once()
                    tracking.assert_not_called();statuses.assert_not_called()
                    self.assertEqual(channel.basic_ack.call_count,1)
                    channel.basic_nack.assert_not_called()
                elif reusable:
                    if mode=='old_cancel':self.assertTrue((control/'job0.attempt-6.cancel').exists())
                    tracking.assert_not_called()
                    self.assertEqual(channel.basic_ack.call_count,2)
                    channel.basic_nack.assert_not_called()
                    self.assertEqual([c.kwargs['settings']['accel_g'] for c in detect_mock.call_args_list],[.25,.26])
                    np.testing.assert_array_equal(sync.call_args_list[1].kwargs['H'],matrices[1])
                    recorded={c.args[2]:c.kwargs['processing']['braking']['geometry'] for c in statuses.call_args_list
                              if c.kwargs.get('processing',{}).get('braking',{}).get('geometry')}
                    self.assertEqual([v['stopbar_center'] for v in recorded.values()],[[2.,0.],[3.,0.]])
                elif mode in ('tracking','protected_tracking'):
                    tracking.assert_called_once()
                    channel.basic_ack.assert_called_once()
                    channel.basic_nack.assert_not_called()
                    self.assertTrue(any(c.args[3]=='done' for c in statuses.call_args_list))
                    if mode=='protected_tracking':
                        self.assertEqual(str(tracking.call_args.kwargs['motion_quality_path']),quality_loader.call_args.args[0])
                elif mode in ('current_cancel','mid_cancel'):
                    tracking.assert_not_called()
                    self.assertEqual(channel.basic_ack.call_count,count)
                    channel.basic_nack.assert_not_called()
                    self.assertTrue(all(c.args[3]=='cancelled' for c in statuses.call_args_list
                                        if c.args[3]!='processing'))
                    self.assertTrue((control/'job0.attempt-7.cancel').exists())
                else:
                    if mode=='skip_check_unavailable':tracking.assert_not_called()
                    channel.basic_nack.assert_called_once()
                    self.assertTrue(any(c.args[3]=='failed' for c in statuses.call_args_list))
                for call in statuses.call_args_list:
                    self.assertEqual(call.kwargs['attempt'], 7+int(call.args[2][-1]))
                model.return_value.track.assert_not_called()
                channel.close.assert_called_once();connection.close.assert_called_once()
                self.assertEqual(dataset.close.call_count,measured)


if __name__=='__main__':unittest.main()
