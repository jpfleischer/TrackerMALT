"""Experimental motion-quality observer: meaningful motion and gap checks."""
import unittest
import json
import tempfile
from pathlib import Path
from tracking_fixtures import tracking_model
from unittest.mock import Mock
from unittest.mock import patch

import cv2
import numpy as np

from tracking_motion import MotionQualityMonitor, flow, _body_corners


class MotionQualityTests(unittest.TestCase):
    def test_cropped_body_corners_match_full_image_including_borders(self):
        image = np.random.default_rng(41).integers(0,256,(241,321),dtype=np.uint8)
        for x,y,right,bottom in [(0,0,321,241),(0,0,80,60),(240,180,321,241),
                                 (80,60,160,120),(0,60,160,180),(0,0,0,0)]:
            mask = np.zeros(image.shape,np.uint8)
            mask[y:bottom,x:right] = 255
            expected = cv2.goodFeaturesToTrack(image,160,.02,5,mask=mask)
            actual = _body_corners(image,mask)
            if expected is None:
                self.assertIsNone(actual)
            else:
                np.testing.assert_array_equal(actual,expected)

    def test_actual_image_translation_and_missing_visibility(self):
        image=np.random.default_rng(12).integers(0,256,(240,320),dtype=np.uint8)
        mask=np.full(image.shape,255,np.uint8)
        shifted=cv2.warpAffine(image,np.float32([[1,0,3],[0,1,2]]),(320,240))
        measured,_=flow(image,shifted,mask,mask,background=True)
        self.assertEqual(measured['status'],'measured')
        np.testing.assert_allclose(measured['delta_px'],[3,2],atol=.15)
        self.assertEqual(flow(image,shifted,mask*0,mask)[0]['status'],'unknown')

    def test_box_shift_body_movement_camera_motion_and_gap(self):
        # Isolate monitor decisions from optical-flow estimation, tested above.
        def measurement(a,b,am,bm,background=False):
            delta=([2,1] if background else body_delta)
            return dict(status='measured',delta_px=delta,features=30),None
        frame=np.zeros((120,160,3),np.uint8)
        for body_delta,expected in [([2,1],'suspected_box_jump'),([7,1],'body_motion_measured')]:
            with self.subTest(body_delta=body_delta),patch('tracking_motion.flow',side_effect=measurement):
                monitor=MotionQualityMonitor(15)
                before=np.array([[40.,30.,80.,90.]])
                original=before.copy()
                for index in range(16):
                    boxes=before+([0,5,0,5] if index==15 else [0,0,0,0])
                    records=monitor.update(index,frame,[42],boxes)
                self.assertEqual(records[-1]['status'],expected)
                np.testing.assert_array_equal(before,original)
                self.assertFalse(frame.any(),'Observer must not annotate source images')
                monitor.update(16,frame,[],[])
                records=monitor.update(17,frame,[42],before)
                self.assertEqual(records[0]['status'],'reacquired')
                self.assertEqual(records[0]['missing_frames'],1)
                for index in range(18,21):records=monitor.update(index,frame,[42],before)
                self.assertEqual(records[-1]['status'],'body_motion_measured','A missing frame alone is not a box jump')

    def test_camera_translation_is_not_mistaken_for_a_box_shift(self):
        frame=np.zeros((120,160,3),np.uint8);box=np.array([[40.,30.,80.,90.]])
        measured=dict(status='measured',delta_px=[4.,1.],features=30)
        with patch('tracking_motion.flow',return_value=(measured,None)):
            monitor=MotionQualityMonitor(15)
            for index in range(16):
                records=monitor.update(index,frame,[42],box+([4,1,4,1] if index==15 else [0,0,0,0]))
        self.assertEqual(records[-1]['status'],'body_motion_measured')
        np.testing.assert_array_equal(records[-1]['camera_relative_point_delta_px'],[0.,0.])

    def test_visible_endpoint_features_can_confirm_a_jump_across_a_gap(self):
        frame=np.zeros((120,160,3),np.uint8);box=np.array([[40.,30.,80.,90.]])
        measured=dict(status='measured',delta_px=[0.,0.],features=30)
        with patch('tracking_motion.flow',return_value=(measured,None)):
            monitor=MotionQualityMonitor(15)
            for index in range(16):
                ids=[] if index==12 else [42]
                boxes=[] if index==12 else box+([0,5,0,5] if index>=13 else [0,0,0,0])
                records=monitor.update(index,frame,ids,boxes)
        self.assertEqual(records[-1]['status'],'suspected_box_jump')

    def test_reject_unverified_clock_and_skipped_frames(self):
        for fps in [0,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):MotionQualityMonitor(fps)
        monitor=MotionQualityMonitor(15)
        with self.assertRaises(ValueError):monitor.update(1,np.zeros((8,8,3),np.uint8),[],[])

    def test_pipeline_records_gap_without_changing_measurements_or_video(self):
        import app
        outputs=[]
        for enabled in ('0','1'):
            results=[]
            for index in range(3):
                boxes=Mock()
                for name,value in [('id',[42]),('cls',[2]),('conf',[.9]),('xyxy',[[10.5,10.5,30.5,30.5]])]:
                    getattr(boxes,name).cpu.return_value.numpy.return_value=np.asarray(value)
                boxes.__len__=Mock(return_value=1)
                results.append(Mock(orig_img=np.zeros((40,40,3),np.uint8),boxes=None if index==1 else boxes))
            model=tracking_model();model.track.return_value=iter(results)
            capture=Mock();capture.get.side_effect=lambda prop:15. if prop==cv2.CAP_PROP_FPS else 40.
            writer=Mock();writer.isOpened.return_value=True
            frames=[];writer.write.side_effect=lambda frame:frames.append(frame.copy())
            measured=[]
            with tempfile.TemporaryDirectory() as folder,patch.dict('os.environ',{'TRACK_MOTION_QUALITY_ENABLED':enabled}),patch('app.cv2.VideoCapture',return_value=capture),patch('app.cv2.VideoWriter',return_value=writer),patch('app.ffmpeg_compress'):
                video=Path(folder)/'source.mp4';video.touch()
                app.process_video_smoothed(model,video,Path(folder),'tracker',960,.35,.5,[2],'cpu',.2,2.,.02,.4,1,1,
                    on_detections=lambda frame,fps,ids,classes,confs,boxes,*rest:measured.append((frame,boxes.copy())))
                files=list(Path(folder).rglob('*motion_quality*.jsonl'))
                self.assertEqual(len(files),int(enabled))
                if files:
                    records=[json.loads(line) for line in files[0].read_text().splitlines()]
                    self.assertEqual(records[-1],dict(type='footer',complete=True))
                    gap=next(r for r in records if r.get('status')=='reacquired')
                    self.assertEqual((gap['frame'],gap['track_id'],gap['missing_frames']),(2,42,1))
            outputs.append((measured,frames))
        for actual,expected in zip(outputs[0][0],outputs[1][0]):
            self.assertEqual(actual[0],expected[0]);np.testing.assert_array_equal(actual[1],expected[1])
        for actual,expected in zip(outputs[0][1],outputs[1][1]):np.testing.assert_array_equal(actual,expected)

    def test_explicit_worker_evidence_is_consumable_by_braking(self):
        import app
        from braking.quality import load_quality
        boxes=Mock()
        for name,value in [('id',[42]),('cls',[2]),('conf',[.9]),('xyxy',[[10.,10.,30.,30.]])]:
            getattr(boxes,name).cpu.return_value.numpy.return_value=np.asarray(value)
        boxes.__len__=Mock(return_value=1)
        model=tracking_model();model.track.return_value=iter([Mock(orig_img=np.zeros((40,40,3),np.uint8),boxes=boxes)])
        capture=Mock();capture.get.side_effect=lambda prop:15. if prop==cv2.CAP_PROP_FPS else 40.
        writer=Mock();writer.isOpened.return_value=True
        with tempfile.TemporaryDirectory() as folder,patch.dict('os.environ',{'TRACK_MOTION_QUALITY_ENABLED':'0'}),patch('app.cv2.VideoCapture',return_value=capture),patch('app.cv2.VideoWriter',return_value=writer),patch('app.ffmpeg_compress'):
            video=Path(folder)/'source.mp4';video.touch()
            evidence=Path(folder)/'run'/'quality.jsonl'
            app.process_video_smoothed(model,video,Path(folder),'tracker',960,.35,.5,[2],'cpu',.2,2.,.02,.4,1,1,
                motion_quality_path=evidence,motion_quality_video='exact-video-key')
            self.assertEqual(load_quality(evidence,video='exact-video-key',source=video,
                fps=15,frame_width=40,frame_height=40),{})


if __name__=='__main__':
    unittest.main()
