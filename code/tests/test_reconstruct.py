import unittest

from azimuth.detect import JOINT_NAMES
from azimuth.reconstruct import triangulate_observations
from azimuth.geometry import look_at


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.cameras = [
            look_at("front", (0, 3, 1), (0, 0, 0)),
            look_at("left", (-2, 2, 1), (0, 0, 0)),
            look_at("right", (2, 2, 1), (0, 0, 0)),
        ]
        self.point = [-0.1, 0.3, 0.02]
        self.views = {}
        for camera in self.cameras:
            image_point, _ = camera.project(self.point)
            self.views[camera.id] = {
                name: {"pixel": image_point.tolist(), "valid": True}
                for name in JOINT_NAMES
            }

    def test_reconstructs_with_two_supporting_inputs(self):
        self.views["left"]["left_knee"]["valid"] = False
        result = triangulate_observations(self.cameras, {"views": self.views})
        self.assertEqual(len(result), 12)
        self.assertEqual(result["left_knee"]["status"], "observed")
        self.assertEqual(result["left_knee"]["support"], ["front", "right"])
        for value, expected in zip(result["left_knee"]["point_m"], self.point):
            self.assertAlmostEqual(value, expected, places=9)

    def test_never_estimates_depth_from_a_single_valid_observation(self):
        for view in ("left", "right"):
            self.views[view]["right_ankle"]["valid"] = False
        result = triangulate_observations(self.cameras, {"views": self.views})
        self.assertEqual(result["right_ankle"]["status"], "insufficient_views")
        self.assertIsNone(result["right_ankle"]["point_m"])

    def test_reference_view_is_never_used_to_fill_a_missing_input(self):
        self.views["left"]["left_knee"]["valid"] = False
        self.views["right"]["left_knee"]["valid"] = False
        self.views["side"] = self.views["front"]
        with self.assertRaises(ValueError):
            triangulate_observations(self.cameras, {"views": self.views})

