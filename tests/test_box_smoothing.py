import unittest
import numpy as np
from box_smoothing import BoxSmootherEMA, xyxy_to_cxcywh


class BoxSmoothingTests(unittest.TestCase):
    def test_reacquired_box_does_not_reuse_old_dimensions(self):
        smoother=BoxSmootherEMA(alpha=.2)
        smoother.update_many(0,np.array([1]),np.array([[0.,0.,10.,10.]]))
        box=np.array([[100.,100.,200.,300.]])
        np.testing.assert_allclose(smoother.update_many(10,np.array([1]),box),box)

    def test_continuous_motion_keeps_current_center_and_smooths_size(self):
        smoother=BoxSmootherEMA(alpha=.2)
        smoother.update_many(0,np.array([1]),np.array([[0.,0.,10.,10.]]))
        box=np.array([[10.,10.,30.,30.]])
        output=smoother.update_many(1,np.array([1]),box)[0]
        cx,cy,width,height=xyxy_to_cxcywh(output)
        self.assertEqual((cx,cy),(20.,20.))
        self.assertAlmostEqual(width,12.)
        self.assertAlmostEqual(height,12.)


if __name__=='__main__':
    unittest.main()
