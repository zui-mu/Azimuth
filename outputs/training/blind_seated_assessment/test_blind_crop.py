"""Checks that image-space crops agree with calibrated rays."""

import unittest

import numpy as np

from crop_blind_cases import crop_calibration, find_common_crop, project


class CropTests(unittest.TestCase):
    def test_crop_offsets_projected_pixels_without_changing_view(self):
        camera = {'width': 256, 'height': 192, 'K': [[225., 0., 128.], [0., 201., 96.], [0., 0., 1.]],
                  'R': np.eye(3).tolist(), 't': [0., 0., 2.]}
        points = np.array([[.02, -.4, .5], [.7, .08, 0.], [-.1, -.2, 2.]])
        box = (16, 8, 208, 152)
        shifted = crop_calibration(camera, box)
        self.assertEqual((shifted['width'], shifted['height']), (192, 144))
        self.assertEqual(shifted['R'], camera['R'])
        self.assertEqual(shifted['t'], camera['t'])
        np.testing.assert_allclose(project(shifted, points), project(camera, points) - [16., 8.], rtol=0., atol=1e-10)

    def test_shared_crop_cuts_an_ankle_for_each_pose_and_keeps_upper_points(self):
        upper = np.array([[35., 24.], [205., 112.], [99., 130.]])
        ankles = np.array([[[135., 153.], [125., 160.]], [[121., 161.], [136., 145.]]])
        left, top, right, bottom = find_common_crop(256, 192, upper, ankles)
        self.assertEqual((right - left) * 3, (bottom - top) * 4)
        self.assertTrue(((upper >= [left, top]) & (upper < [right, bottom])).all())
        self.assertTrue((ankles[:, :, 1] >= bottom).any(axis=1).all())


if __name__ == '__main__':
    unittest.main()
