import unittest

import numpy as np

from video_guided_pose.geometry.distal import blocked_by_cad, hand_frame
from video_guided_pose.video.ingest import compare_timeline


class HandoffTests(unittest.TestCase):
    def test_table_occlusion_uses_segment_not_infinite_ray(self):
        triangles = np.array([[[-1, -1, 1], [1, -1, 1], [0, 1, 1]]], dtype=float)
        self.assertTrue(blocked_by_cad(np.zeros(3), np.array([0, 0, 2.]), triangles))
        self.assertFalse(blocked_by_cad(np.zeros(3), np.array([0, 0, .5]), triangles))
        self.assertFalse(blocked_by_cad(np.zeros(3), np.array([3, 0, 2.]), triangles))

    def test_palm_requires_noncollinear_points_with_shared_support(self):
        def sample(point, frames=("a", "b")):
            return {"point_m": point, "support": frames}
        wrist = sample([0, 0, 0])
        index = sample([.06, -.02, 0])
        pinky = sample([.06, .02, 0])
        self.assertEqual(hand_frame(wrist, index, pinky)["status"], "observed")
        self.assertEqual(hand_frame(wrist, index, sample([.12, -.04, 0]))["status"], "degenerate")
        self.assertEqual(hand_frame(wrist, index, sample([.06, .02, 0], ("b", "c")))["status"],
                         "insufficient_common_views")

    def test_matched_pts_check_preserves_exact_fraction(self):
        source = {"width": 1280, "height": 720, "pts": [0, 1000], "time_base": "1/24000",
                  "rotation": 0, "pixel_aspect": "1:1"}
        candidate = {**source, "pts": [0, 2000], "time_base": "1/48000"}
        self.assertTrue(compare_timeline(source, candidate)["same_timestamps"])
        result = compare_timeline(source, {**source, "pts": [0, 1001], "rotation": 90})
        self.assertFalse(result["same_timestamps"])
        self.assertFalse(result["same_dimensions_and_orientation"])
