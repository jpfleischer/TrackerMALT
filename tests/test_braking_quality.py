import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from braking.quality import jump_intervals, load_quality, motion_evidence_overlaps, jump_protection_enabled
from braking.track import Sample
from braking.detect import compute_braking_for_track
from braking.config import DetectorConfig,EdgeVetoConfig,G_STD
from braking.geometry import Geometry,approach_side_sign


class BrakingQualityTests(unittest.TestCase):
    def test_two_separate_brakes_survive_a_gap_and_later_stationary_box_shift(self):
        t=np.arange(196)/15
        speed=np.select([t<2,t<3,t<6,t<7,t<8,t<9],
                        [3.,3.*(3-t),0.,3.*(t-6),3.,3.*(9-t)],default=0.)
        distance=np.r_[0.,np.cumsum((speed[:-1]+speed[1:])/30)]
        samples=[Sample(float(s),float(24-d),0.,'2',i,float(500+2*d),500.) for i,(s,d) in enumerate(zip(t,distance))]
        # One lost observation during the stop is not another braking action.
        samples=[s for s in samples if s.frame!=65]
        geom=Geometry('6','East_Bound',(2.,0.),80.,(0.,-10.),(0.,10.))
        kwargs=dict(geom=geom,
            video='two-real-shaped-slowdowns',track_id=42,samples=samples,min_entry_speed=.5,min_delta_v=.6,
            accel_trigger=.25*G_STD,mild_thresh=.15*G_STD,moderate_thresh=.25*G_STD,severe_thresh=.4*G_STD,
            side_sign=approach_side_sign(geom),det_cfg=DetectorConfig(min_duration=.1,fps=15),edge_cfg=EdgeVetoConfig(frame_w=1920,frame_h=1080))
        before=compute_braking_for_track(**kwargs)
        after=compute_braking_for_track(**kwargs,unreliable_intervals=[(4.2,4.6)])
        self.assertEqual(len(before),2)
        self.assertEqual(before,after)
        self.assertTrue(any(e.t_start<3 for e in after))
        self.assertTrue(any(e.t_start>7 for e in after))

    def test_malformed_records_never_silently_disable_protection(self):
        header=dict(type='header',schema_version=1,algorithm='visible_body_translation_v2',
                    video='video',source='/source/a.mp4',fps=15,frame_size=[1920,1080])
        footer=dict(type='footer',complete=True)
        row=dict(status='suspected_box_jump',frame=30,seconds=2.,lag_frames=15,track_id=4)
        invalid=[[],[None],[header,[] ,footer],
                 [header,dict(row,status='suspected_box_jmp'),footer],
                 [header,dict(row,seconds=2.1),footer],
                 [header,row,dict(row,frame=15,seconds=1.),footer],
                 [header,row,dict(type='footer',complete=False)],
                 [header,row,footer,row],
                 [header,{k:v for k,v in row.items() if k!='lag_frames'},footer]]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'quality.jsonl'
            for records in invalid:
                with self.subTest(records=records):
                    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
                    with self.assertRaises(ValueError):load_quality(path,video='video',source='/source/a.mp4',fps=15,frame_width=1920,frame_height=1080)
            path.write_text(''.join(json.dumps(r)+'\n' for r in [header,row,footer]))
            self.assertEqual(load_quality(path,video='video',source='/source/a.mp4',fps=15,frame_width=1920,frame_height=1080),{4:[(1.,2.)]})
    def test_invalid_protection_configuration_is_not_silently_disabled(self):
        with patch.dict('os.environ',{'BRAKING_REJECT_BOX_JUMPS':'ture'}):
            with self.assertRaises(ValueError):jump_protection_enabled()
    def test_unknown_does_not_cut_and_jump_uses_verified_clock(self):
        rows=[dict(status='unknown'),dict(status='suspected_box_jump',frame=30,seconds=2.,lag_frames=15,track_id=4)]
        self.assertEqual(jump_intervals(rows,15),{4:[(1.,2.)]})
        rows[-1]['seconds']=2.1
        with self.assertRaises(ValueError):jump_intervals(rows,15)

    def test_later_blockage_does_not_truncate_braking_context(self):
        samples=[Sample(t/15,t,0,'2') for t in range(60)]
        with patch('braking.detect._compute_braking_for_track',return_value=[]) as detect:
            compute_braking_for_track(samples=samples,unreliable_intervals=[(2.,3.)])
        self.assertIs(detect.call_args.kwargs['samples'],samples)

    def test_guard_includes_smoothing_support_but_not_unrelated_later_motion(self):
        times=[n/15 for n in range(60)]
        self.assertTrue(motion_evidence_overlaps(times,15,20,3,[(1.2,1.4)]))
        self.assertTrue(motion_evidence_overlaps(times,15,20,3,[(.7,.8)]))
        self.assertFalse(motion_evidence_overlaps(times,15,20,3,[(2.,3.)]))

    def test_reappearance_alone_does_not_reject_an_event(self):
        self.assertEqual(jump_intervals([dict(status='reacquired',frame=30,seconds=2.,missing_frames=1,track_id=4)],15),{})

    def test_unfinished_or_other_recording_evidence_is_not_used(self):
        header=dict(type='header',schema_version=1,algorithm='visible_body_translation_v2',
                    video='video',source='/source/a.mp4',fps=15,frame_size=[1920,1080])
        args=dict(video='video',source='/source/a.mp4',fps=15,frame_width=1920,frame_height=1080)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'quality.jsonl'
            path.write_text(json.dumps(header)+'\n')
            with self.assertRaises(ValueError):load_quality(path,**args)
            path.write_text(json.dumps(header)+'\n'+json.dumps(dict(type='footer',complete=True))+'\n')
            self.assertEqual(load_quality(path,**args),{})
            header['algorithm']='visible_body_translation_v1'
            path.write_text(json.dumps(header)+'\n'+json.dumps(dict(type='footer',complete=True))+'\n')
            with self.assertRaises(ValueError):load_quality(path,**args)
            args['video']='another'
            with self.assertRaises(ValueError):load_quality(path,**args)


if __name__=='__main__':unittest.main()
