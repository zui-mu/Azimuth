"""Meaningful intersection cases for the pose-quality surface audit."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "audit_pose_surfaces", Path(__file__).resolve().parents[1] / "blender/audit_pose_surfaces.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class TriangleIntersectionTests(unittest.TestCase):
    def test_transverse_crossing_and_plane_separation(self):
        first = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        crossing = np.array([[.4, .4, -1.], [.4, .4, 1.], [.8, .4, 0.]])
        separated = crossing + [0., 0., 2.]
        result = audit.triangle_pairs_intersect(np.stack([first, first]), np.stack([crossing, separated]))
        self.assertEqual(result.tolist(), [True, False])

    def test_coplanar_disjoint_triangles_with_overlapping_boxes(self):
        first = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        disjoint = np.array([[2., 2., 0.], [2., .4, 0.], [.4, 2., 0.]])
        overlapping = first + [.2, .2, 0.]
        result = audit.triangle_pairs_intersect(np.stack([first, first]), np.stack([disjoint, overlapping]))
        self.assertEqual(result.tolist(), [False, True])

    def test_does_not_turn_small_air_gap_into_intersection(self):
        first = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        self.assertFalse(audit.triangle_pairs_intersect(first[None], (first + [0., 0., 0.0001])[None])[0])


if __name__ == "__main__":
    unittest.main()
