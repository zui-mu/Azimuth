import unittest

import numpy as np

from azimuth.head import HEAD_VERTICES, head_direction, head_angles


class HeadTests(unittest.TestCase):
    def test_facing_angles_use_positive_y_forward_and_positive_z_up(self):
        vertices = np.zeros((10475, 3))
        vertices[HEAD_VERTICES["left_ear"]] = [-.1, 0, 0]
        vertices[HEAD_VERTICES["right_ear"]] = [.1, 0, 0]
        vertices[HEAD_VERTICES["nose"]] = [0, 1, 1]
        np.testing.assert_allclose(head_direction(vertices), [0, 2**-.5, 2**-.5])
        result = head_angles(vertices)
        self.assertAlmostEqual(result["pitch_deg"], 45)
        self.assertAlmostEqual(result["yaw_deg"], 0)

    def test_rejects_undefined_direction(self):
        with self.assertRaises(ValueError):
            head_direction(np.zeros((10475, 3)))

