"""Verify the position callback receives smoothed boxes with float precision."""
import tempfile
import unittest
from pathlib import Path
from tracking_fixtures import tracking_model
from unittest.mock import Mock, patch
import cv2
import numpy as np
from app import process_video_smoothed


class TrackingMeasurementTests(unittest.TestCase):
    def test_position_callback_uses_smoothed_float_boxes_clipped_to_frame(self):
        results=[]
        for box in ([.5,.5,10.5,10.5],[10.5,10.5,30.5,30.5],[-5.5,30.5,14.5,50.5]):
            boxes=Mock()
            for name,values in [('id',[42]),('cls',[2]),('conf',[.9]),('xyxy',[box])]:
                getattr(boxes,name).cpu.return_value.numpy.return_value=np.asarray(values)
            boxes.__len__=Mock(return_value=1)
            results.append(Mock(orig_img=np.zeros((40,40,3),np.uint8),boxes=boxes))
        model=tracking_model();model.track.return_value=iter(results)
        capture=Mock();capture.get.side_effect=lambda prop:15. if prop==cv2.CAP_PROP_FPS else 40.
        writer=Mock();writer.isOpened.return_value=True
        measured=[]
        with tempfile.TemporaryDirectory() as folder, patch('app.cv2.VideoCapture',return_value=capture), patch('app.cv2.VideoWriter',return_value=writer), patch('app.ffmpeg_compress'):
            video=Path(folder)/'source.mp4';video.touch()
            process_video_smoothed(model,video,Path(folder),'tracker',960,.1,.5,[2],'cpu',.2,2.,.02,.4,1,1,
                on_detections=lambda frame,fps,ids,clss,confs,boxes,*args:measured.append(boxes.copy()))
        np.testing.assert_allclose(measured[1],[[14.5,14.5,26.5,26.5]])
        np.testing.assert_allclose(measured[2],[[0.,33.7,11.3,39.]],atol=1e-5)

    def test_progress_counts_decoded_frames_even_without_vehicles(self):
        model = tracking_model()
        model.track.return_value = iter([Mock(orig_img=np.zeros((40, 40, 3), np.uint8), boxes=None)
                                         for _ in range(3)])
        capture = Mock()
        capture.get.side_effect = lambda prop: 15. if prop == cv2.CAP_PROP_FPS else 40.
        writer = Mock()
        writer.isOpened.return_value = True
        updates = []
        with tempfile.TemporaryDirectory() as folder, patch('app.cv2.VideoCapture', return_value=capture), \
                patch('app.cv2.VideoWriter', return_value=writer), patch('app.ffmpeg_compress'), \
                patch('app.time.monotonic', side_effect=[0, 6, 6, 12, 12, 18, 18]):
            video = Path(folder)/'source.mp4'
            video.touch()
            process_video_smoothed(model, video, Path(folder), 'tracker', 960, .1, .5, [2], 'cpu', .2, 2., .02, .4, 1, 1,
                on_progress=lambda stage, frames: updates.append((stage, frames)))
        self.assertEqual(updates, [('tracking', 0), ('tracking', 1), ('tracking', 2), ('tracking', 3), ('encoding', 3)])
        self.assertEqual(writer.write.call_count, 3)

    def test_feature_recovery_receives_unmodified_detector_result(self):
        frame = np.zeros((40,40,3), np.uint8)
        boxes = Mock()
        for name, values in [('id',[1]), ('cls',[2]), ('conf',[.9]), ('xyxy',[[1.,2.,11.,12.]])]:
            getattr(boxes,name).cpu.return_value.numpy.return_value=np.asarray(values)
        boxes.__len__=Mock(return_value=1)
        raw = Mock(orig_img=frame, boxes=boxes, feats=None)
        model=tracking_model(task='segment')
        original_callbacks = list(model.callbacks["on_predict_postprocess_end"])
        def track(**kwargs):
            for callback in model.callbacks['on_predict_postprocess_end']:
                callback(Mock(results=[raw], dataset=Mock(mode='video'), args=Mock(task='segment'),
                              trackers=[Mock(args=Mock(with_reid=False))]))
            yield Mock(orig_img=frame, boxes=boxes)
        model.track.side_effect=track
        capture=Mock();capture.get.side_effect=lambda prop:15. if prop==cv2.CAP_PROP_FPS else 40.
        writer=Mock();writer.isOpened.return_value=True;recovery=Mock()
        with tempfile.TemporaryDirectory() as folder, patch('app.cv2.VideoCapture',return_value=capture), \
                patch('app.cv2.VideoWriter',return_value=writer), patch('app.ffmpeg_compress'):
            video=Path(folder)/'source.mp4';video.touch()
            process_video_smoothed(model,video,Path(folder),'tracker',960,.1,.5,[2],'cpu',.2,2.,.02,.4,1,1,
                                   feature_recovery=recovery)
        self.assertIs(recovery.observe.call_args.kwargs['prediction'],raw)
        self.assertEqual(model.callbacks['on_predict_postprocess_end'], original_callbacks)

    def test_invalid_or_fully_clipped_boxes_are_not_measured_or_drawn(self):
        boxes=Mock()
        raw=[[1.,2.,11.,12.], [float('nan'),1.,10.,10.],
             [1.,1.,float('inf'),10.], [15.,2.,5.,12.],
             [-20.,1.,-10.,10.], [41.,2.,50.,12.], [2.,5.,12.,5.]]
        for name,values in [('id',list(range(10,17))),('cls',list(range(7))),
                            ('conf',np.arange(7)/10.),('xyxy',raw)]:
            getattr(boxes,name).cpu.return_value.numpy.return_value=np.asarray(values)
        boxes.__len__=Mock(return_value=7)
        model=tracking_model();model.track.return_value=iter([Mock(orig_img=np.zeros((40,40,3),np.uint8),boxes=boxes)])
        capture=Mock();capture.get.side_effect=lambda prop:15. if prop==cv2.CAP_PROP_FPS else 40.
        writer=Mock();writer.isOpened.return_value=True
        measured=Mock()
        with tempfile.TemporaryDirectory() as folder, patch('app.cv2.VideoCapture',return_value=capture), patch('app.cv2.VideoWriter',return_value=writer), patch('app.ffmpeg_compress'), patch('app.cv2.rectangle') as rectangle:
            video=Path(folder)/'source.mp4';video.touch()
            process_video_smoothed(model,video,Path(folder),'tracker',960,.1,.5,[2],'cpu',.2,2.,.02,.4,1,1,on_detections=measured)
        args=measured.call_args.args
        np.testing.assert_array_equal(args[2],[10])
        np.testing.assert_array_equal(args[3],[0])
        np.testing.assert_allclose(args[4],[0.])
        np.testing.assert_allclose(args[5],[[1.,2.,11.,12.]])
        self.assertEqual(rectangle.call_count,2)
        writer.write.assert_called_once()


class SourcePreflightTests(unittest.TestCase):
    def test_invalid_source_metadata_never_starts_tracking_or_output(self):
        for fps,width,height in [(0.,40.,40.),(float('nan'),40.,40.),(float('inf'),40.,40.),
                                  (15.,0.,40.),(15.,40.,40.5)]:
            capture=Mock();capture.get.side_effect=lambda prop:{cv2.CAP_PROP_FPS:fps,cv2.CAP_PROP_FRAME_WIDTH:width,cv2.CAP_PROP_FRAME_HEIGHT:height}[prop]
            with self.subTest(fps=fps,width=width,height=height), tempfile.TemporaryDirectory() as folder, patch('app.cv2.VideoCapture',return_value=capture), patch('app.cv2.VideoWriter') as writer:
                model=tracking_model();video=Path(folder)/'source.mp4';video.touch()
                with self.assertRaises(RuntimeError):
                    process_video_smoothed(model,video,Path(folder),'tracker',960,.35,.5,[2],'cpu',.2,2.,.02,.4,1,1)
                model.track.assert_not_called();writer.assert_not_called();capture.release.assert_called_once()

    def test_inconsistent_decoded_frame_cannot_be_measured_or_written(self):
        for frame in [None,np.zeros((39,40,3),np.uint8)]:
            capture=Mock();capture.get.side_effect=lambda prop:15. if prop==cv2.CAP_PROP_FPS else 40.
            model=tracking_model();model.track.return_value=iter([Mock(orig_img=frame,boxes=None)])
            writer=Mock();writer.isOpened.return_value=True;measured=Mock()
            with self.subTest(frame_is_none=frame is None),tempfile.TemporaryDirectory() as folder,patch('app.cv2.VideoCapture',return_value=capture),patch('app.cv2.VideoWriter',return_value=writer),patch('app.ffmpeg_compress') as compress:
                video=Path(folder)/'source.mp4';video.touch()
                with self.assertRaises(RuntimeError):
                    process_video_smoothed(model,video,Path(folder),'tracker',960,.35,.5,[2],'cpu',.2,2.,.02,.4,1,1,on_detections=measured)
                measured.assert_not_called();writer.write.assert_not_called();compress.assert_not_called();writer.release.assert_called_once()

    def test_bad_source_clock_preserves_existing_tracks_and_mapping_in_both_job_modes(self):
        import app,json,datetime as dt
        from affine import Affine
        from rasterio.crs import CRS
        from contextlib import ExitStack
        for braking_only in [False,True]:
            with self.subTest(braking_only=braking_only), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                root=Path(folder);video=root/'source.mp4';video.touch();digest='a'*64
                cache=root/'state/timestamps'/((digest[:16]+'__source.mp4')+'.json');cache.parent.mkdir(parents=True);cache.write_text(json.dumps({'content_sha256':digest,'start_time':'2025-02-13T08:49:47'}))
                stack.enter_context(patch.dict('os.environ',{'RBBT_USR':'test','RBBT_PSW':'test','RBBT_IP':'test','qname':'test','CH_ENABLED':'1'},clear=True))
                stack.enter_context(patch.object(app,'VIDEO_BASE',root));stack.enter_context(patch.object(app,'CONTROL_DIR',root/'control'))
                stack.enter_context(patch.object(app,'YOLO'));stack.enter_context(patch.object(app,'tracking_provenance',return_value={}))
                client=stack.enter_context(patch.object(app,'ClickHouseHTTP')).return_value;client.db='trajectories';client._post_sql.return_value.text='/registered/map.tif'
                connection=stack.enter_context(patch.object(app.pika,'BlockingConnection')).return_value;channel=connection.channel.return_value
                dataset=Mock(width=200,height=200,transform=Affine.identity(),crs=CRS.from_epsg(32617));stack.enter_context(patch.object(app.rio,'open',return_value=dataset))
                stack.enter_context(patch.object(app,'load_latest_homography_from_clickhouse',return_value=np.eye(3)));stack.enter_context(patch.object(app,'require_binding'))
                capture=Mock();capture.get.side_effect=lambda prop:0. if prop==cv2.CAP_PROP_FPS else 1920.;stack.enter_context(patch.object(app.cv2,'VideoCapture',return_value=capture))
                sync=stack.enter_context(patch.object(app,'synchronize_trajectories'));repair=stack.enter_context(patch.object(app,'repair_unmapped_trajectories'));detect=stack.enter_context(patch.object(app,'detect_and_store_braking_events'))
                tracking=stack.enter_context(patch.object(app,'process_video_smoothed',side_effect=RuntimeError('stop test before real tracking')))
                stack.enter_context(patch.object(app,'get_video_duration_seconds',return_value=60.));stack.enter_context(patch.object(app,'publish_log'));statuses=stack.enter_context(patch.object(app,'publish_job_status'))
                stack.enter_context(patch.object(app,'job_attempt_is_active',return_value=True))
                app.main();callback=channel.basic_consume.call_args.kwargs['on_message_callback']
                callback(channel,Mock(delivery_tag=1),None,json.dumps({'type':'trackermalt.job','job_id':'preflight-test','path':str(video),'content_sha256':digest,'intersection_id':'6','approach_id':'East_Bound','force_tracking':True,'braking_only':braking_only}).encode())
                self.assertFalse(any('ALTER TABLE' in c.args[0] and '.raw' in c.args[0] for c in client._post_sql.call_args_list),'Existing observations were deleted before the invalid source clock was checked')
                sync.assert_not_called();repair.assert_not_called();detect.assert_not_called();tracking.assert_not_called()
                self.assertTrue(any(c.args[3]=='failed' for c in statuses.call_args_list))


class VideoEncodingTests(unittest.TestCase):
    def test_h264_gop_and_thread_limit_keep_the_original_clock(self):
        import app
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'out.mp4'
            def encode(command, **kwargs):Path(command[-1]).write_bytes(b'encoded fixture')
            with patch.object(app.subprocess,'run',side_effect=encode) as run:
                app.ffmpeg_compress(Path('in.mp4'),output,use_nvenc=False,threads=4,gop_frames=30)
            self.assertEqual(output.read_bytes(),b'encoded fixture')
        command=run.call_args.args[0]
        self.assertEqual(command[command.index('-g')+1],'30')
        self.assertEqual(command[command.index('-threads')+1],'4')
        self.assertLess(command.index('-threads'),len(command)-1)
        self.assertEqual(command[command.index('-c:v')+1],'libx264')
        self.assertNotIn('-r',command);self.assertNotIn('-vsync',command)
        with patch.object(app.subprocess,'run') as run:
            with self.assertRaises(ValueError):app.ffmpeg_compress(Path('in.mp4'),Path('out.mp4'),use_nvenc=False,gop_frames=0)
            run.assert_not_called()


if __name__=='__main__':
    unittest.main()
