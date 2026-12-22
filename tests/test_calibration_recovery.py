"""Run in the worker environment with PYTHONPATH=. python3 tests/test_calibration_recovery.py."""
import unittest
from unittest.mock import Mock
from affine import Affine
import numpy as np
from app import calibration_tag, H_TAG_DEFAULT, H_TAG_SHIFTED
from homography_store import repair_unmapped_trajectories, mapping_version, synchronize_trajectories, project_camera_point


class CalibrationRecoveryTests(unittest.TestCase):
    def test_projectively_equivalent_calibration_scales_are_valid(self):
        # Multiplying all nine coefficients by any nonzero constant leaves
        # projected ground points unchanged. Absolute determinant thresholds
        # rejected these valid calibrations although the API accepted them.
        H = np.array([[1.2,.1,120.],[-.05,.9,80.],[.0001,.0002,1.]])
        kwargs = dict(cam_x=640.,cam_y=360.,frame_width=1920,frame_height=1080,
                      transform=Affine(.1,0.,423000.,0.,-.1,2717000.))
        expected = project_camera_point(H, **kwargs)
        for scale in (1.,1e-8,-1e-8,1e80):
            with self.subTest(scale=scale):
                ch = Mock(db='trajectories');ch._post_sql.return_value.text='100\t0\n'
                self.assertTrue(repair_unmapped_trajectories(ch,video='video',intersection_id=6,
                    H=H*scale,frame_width=1920,frame_height=1080,
                    ortho_width=2000,ortho_height=2000,transform=kwargs['transform']))
                np.testing.assert_allclose(project_camera_point(H*scale,**kwargs),expected,rtol=0,atol=1e-8)

    def test_cropping_the_map_preserves_ground_motion_outside_the_image(self):
        transform = Affine(.1, 0., 423000., 0., -.1, 2717000.)
        crop = Affine.translation(100, 50)
        cropped_H = np.array([[1., 0., -100.], [0., 1., -50.], [0., 0., 1.]])
        original, cropped = [], []
        for x in (30., 60., 90.):
            kwargs = dict(cam_x=x * 1.5, cam_y=30., frame_width=1920, frame_height=1080)
            original.append(project_camera_point(np.eye(3), transform=transform, **kwargs))
            cropped.append(project_camera_point(cropped_H, transform=transform * crop, **kwargs))
        # Every point lies outside the cropped image. Its ground trajectory
        # and measured speed must still be the same as in the original map.
        self.assertTrue(all(point[0] < 0 and point[1] < 0 for point in cropped))
        np.testing.assert_allclose(np.asarray(original)[:, 2:], np.asarray(cropped)[:, 2:])
        np.testing.assert_allclose(np.diff(np.asarray(cropped)[:, 2]), [3., 3.])

    def test_nonfinite_or_infinite_projection_is_not_a_ground_observation(self):
        kwargs = dict(cam_x=100., cam_y=30., frame_width=1280, frame_height=720,
                      transform=Affine.identity())
        pole = np.array([[1., 0., 0.], [0., 1., 0.], [-.01, 0., 1.]])
        self.assertIsNone(project_camera_point(pole, **kwargs))
        self.assertIsNone(project_camera_point(np.eye(3), **(kwargs | {'cam_x':float('nan')})))

    def test_mapping_versions_detect_changed_calibration_crop_units_and_camera_space(self):
        args = dict(H=np.eye(3), tag='camera', approach_id='East_Bound', frame_width=1920,
                    frame_height=1080, ortho_width=2000, ortho_height=2000,
                    transform=Affine.identity(), unit_scale=1., crs='EPSG:32617')
        version = mapping_version(**args)
        ch = Mock(db='trajectories')
        ch._post_sql.return_value.text = '100\t100\n'
        self.assertFalse(synchronize_trajectories(ch, previous_version=version, version=version,
            video='video', intersection_id=6, H=args['H'], transform=args['transform']))
        ch._post_sql.assert_not_called()
        for change in ({'H':np.diag([2.,2.,1.])}, {'tag':'other_camera'},
                       {'frame_width':1280}, {'ortho_width':2500},
                       {'transform':Affine.rotation(15)}, {'unit_scale':.30480060960121924}):
            with self.subTest(change=change):
                current = mapping_version(**(args | change))
                self.assertNotEqual(version['fingerprint'],current['fingerprint'])
                ch.reset_mock()
                self.assertTrue(synchronize_trajectories(ch, previous_version=version, version=current,
                    video='video', intersection_id=6, H=(args | change)['H'], transform=(args | change)['transform']))
                mutation = ch._post_sql.call_args
                self.assertIn('UPDATE',mutation.args[0])
                self.assertEqual(mutation.kwargs['params'],{'video':'video','intersection_id':6})
                self.assertNotIn('cam_x =',mutation.args[0])
        self.assertTrue(synchronize_trajectories(ch, previous_version=None, version=version,
            video='video', intersection_id=6, H=args['H'], transform=args['transform']))

    def test_registered_approach_does_not_use_legacy_filename_override(self):
        self.assertEqual(calibration_tag('renamed.mp4','camera','3',{'tag':'verified_view'}),'verified_view')
        self.assertEqual(calibration_tag('hiv00429.mp4','East_Bound','6',
            {'tag':H_TAG_SHIFTED,'selected_tag':'reviewed_new_view'}),'reviewed_new_view')
        self.assertEqual(calibration_tag('hash__hiv00427.mp4', 'East_Bound'), H_TAG_DEFAULT)
        self.assertEqual(calibration_tag('hiv00427.mp4', None), H_TAG_SHIFTED)
        self.assertEqual(calibration_tag('custom-name.mp4', 'East_Bound'), H_TAG_DEFAULT)
        self.assertEqual(calibration_tag('hiv00428.mp4', 'East_Bound', '6'), H_TAG_SHIFTED)
        self.assertEqual(calibration_tag('hiv00427.mp4', 'East_Bound', '6'), H_TAG_DEFAULT)
        for number in range(90,101):
            video=f'hash__hiv{number:05d}.mp4'
            self.assertEqual(calibration_tag(video, 'East_Bound', '6'), H_TAG_SHIFTED)
            self.assertEqual(calibration_tag(video, 'East_Bound', '2'), H_TAG_DEFAULT)
        for number in (89,101):
            self.assertEqual(calibration_tag(f'hiv{number:05d}.mp4', 'East_Bound', '6'), H_TAG_DEFAULT)
        for number in (420,421,422):
            self.assertEqual(calibration_tag(f'hiv{number:05d}.mp4', 'East_Bound', '6'), H_TAG_SHIFTED)
            self.assertEqual(calibration_tag(f'hiv{number:05d}.mp4', 'East_Bound', '2'), H_TAG_DEFAULT)

    def test_existing_mapped_tracks_are_preserved(self):
        ch = Mock(db='trajectories')
        ch._post_sql.return_value.text = '100\t80\n'
        self.assertFalse(repair_unmapped_trajectories(ch, video='video', intersection_id=6,
            H=np.eye(3), frame_width=1920, frame_height=1080,
            ortho_width=2000, ortho_height=2000, transform=Affine.identity()))
        self.assertEqual(ch._post_sql.call_count, 1)

    def test_missing_mapping_requires_valid_calibration_before_mutation(self):
        ch = Mock(db='trajectories')
        ch._post_sql.return_value.text = '100\t0\n'
        with self.assertRaises(ValueError):
            repair_unmapped_trajectories(ch, video='video', intersection_id=6,
                H=np.zeros((3, 3)), frame_width=1920, frame_height=1080,
                ortho_width=2000, ortho_height=2000, transform=Affine.identity())
        self.assertEqual(ch._post_sql.call_count, 1)


if __name__ == '__main__':
    unittest.main()
