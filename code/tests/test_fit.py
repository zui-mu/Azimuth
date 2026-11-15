import unittest
import numpy as np
from azimuth.fit import image_targets

class ImageTargetTests(unittest.TestCase):
    def test_lowers_hip_weight_and_ignores_invalid_or_rejected_view(self):
        views = {
            "front": {"left_hip": {"pixel": [100., 40.], "visibility": .8, "valid": True},
                      "left_knee": {"pixel": [80., 60.], "visibility": .8, "valid": True}},
            "left": {"left_hip": {"pixel": [100., 40.], "visibility": .8, "valid": False},
                     "left_knee": {"pixel": [80., 60.], "visibility": .8, "valid": True}},
        }
        joint_map = {"left_hip": 1, "left_knee": 4}
        rows = image_targets(["front", "left"], views, {"left_knee":{"support":["front"]}}, joint_map)
        self.assertEqual([(row[0], row[1]) for row in rows], [(0,1),(0,4)])
        self.assertLess(rows[0][3], rows[1][3])
        np.testing.assert_allclose(rows[1][2], [80.,60.])

    def test_preserves_single_view_as_2d(self):
        views = {"right": {"left_knee": {"pixel": [80., 60.], "visibility": .8, "valid": True}}}
        rows = image_targets(["right"], views, {"left_knee":{"support":[]}}, {"left_knee":4})
        self.assertEqual(len(rows), 1)


    def test_learned_weights_change_the_image_objective(self):
        views = {"right": {"left_knee": {"pixel": [80., 60.], "visibility": .8, "valid": True}}}
        result = image_targets(["right"], views, {}, {"left_knee": 4},
                               joint_weights={"left_knee": {"right": .25}})
        self.assertAlmostEqual(result[0][3], .25)
