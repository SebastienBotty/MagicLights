import unittest

import numpy as np

from room_depth import recover_camera


class DepthEstimationTest(unittest.TestCase):
    def test_recover_focal_length_and_apply_metric_depth(self):
        height,width = 180,320
        y,x = np.mgrid[:height,:width]
        focal = 240.
        lens_depth = 2.+x/width+y/height
        shift,scale = .4,1.2
        points = np.stack(((x+.5-width/2)*lens_depth/focal,
                           (y+.5-height/2)*lens_depth/focal,lens_depth-shift),axis=-1)
        mask = np.ones((height,width))
        mask[0,0] = 0
        camera,depth_mm = recover_camera(points,mask,scale,(1280,720))
        self.assertAlmostEqual(camera[0][0],960.,places=3)
        self.assertAlmostEqual(camera[1][1],960.,places=3)
        self.assertEqual(depth_mm[0,0],0)
        self.assertEqual(depth_mm[90,160],3600)

    def test_missing_depth_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"reliable depth"):
            recover_camera(np.zeros((40,64,3)),np.zeros((40,64)),1.,(640,400))
