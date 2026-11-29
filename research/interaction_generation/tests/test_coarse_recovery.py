import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from interaction_generation.coarse_recovery import soften_twist


class CoarseRecoveryTests(unittest.TestCase):
    def test_extreme_twist_is_limited_without_changing_bone_direction(self):
        axis = np.array([0., 1., 0.])
        swing = Rotation.from_rotvec([.43, 0., -.31])
        before = swing * Rotation.from_rotvec(axis * np.deg2rad(94))
        after = Rotation.from_rotvec(soften_twist(before.as_rotvec(), axis))
        np.testing.assert_allclose(after.apply(axis), before.apply(axis), atol=1e-12)
        self.assertAlmostEqual(np.rad2deg((before.inv() * after).magnitude()), 16.)

    def test_small_twist_is_left_bitwise_intact(self):
        small = np.array([.1, -.28, .45], np.float32)
        self.assertIs(soften_twist(small, [0., 1., 0.]), small)


if __name__ == "__main__":
    unittest.main()
