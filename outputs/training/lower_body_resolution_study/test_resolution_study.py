import unittest

import numpy as np
import torch

from resolution_study import paired_calibration


class CalibrationPairTests(unittest.TestCase):
    def setUp(self):
        self.low = dict(id='front', split='train', width=256, height=192,
                        K=[[245., 0., 128.], [0., 245., 96.], [0., 0., 1.]],
                        R=np.eye(3).tolist(), t=[.1, .2, 2.])
        self.high = dict(self.low, width=768, height=576,
                         K=(np.diag([3, 3, 1]) @ np.asarray(self.low['K'])).tolist())

    def test_crop_maps_to_same_world_rays(self):
        low_bounds, high_bounds, crop_camera = paired_calibration(self.low, self.high)
        self.assertEqual(tuple(3 * n for n in low_bounds), high_bounds)
        from appearance_study import lift
        torch.testing.assert_close(crop_camera, lift.calibrated_crop(self.high, high_bounds))

    def test_detects_pose_change(self):
        self.high['t'] = [.3, .2, 2.]
        with self.assertRaises(ValueError):
            paired_calibration(self.low, self.high)


if __name__ == '__main__':
    unittest.main()
