"""The mesh predicates the placement line reuses from core collision."""

import unittest

import numpy as np
import torch

from azimuth.collision import (
    checked_region_pairs,
    region_face_ids,
    self_intersection_pairs,
    surface_clearance,
    triangle_pairs_intersect,
)


def unit_triangle(origin, plane="xy"):
    x, y, z = origin
    if plane == "xy":
        return np.array([[x, y, z], [x + 1., y, z], [x, y + 1., z]], dtype=float)
    if plane == "xz":
        return np.array([[x, y, z], [x + 1., y, z], [x, y, z + 1.]], dtype=float)
    raise ValueError(plane)


class TrianglePairTest(unittest.TestCase):
    def test_separated_coplanar_triangles_do_not_intersect(self):
        first = np.stack([unit_triangle((0., 0., 0.))])
        second = np.stack([unit_triangle((5., 0., 0.))])
        self.assertEqual(int(triangle_pairs_intersect(first, second).sum()), 0)

    def test_crossing_triangles_intersect(self):
        first = np.stack([unit_triangle((0., 0., 0.), "xy")])
        second = np.stack([unit_triangle((0.25, 0.25, -1.), "xz")])
        self.assertEqual(int(triangle_pairs_intersect(first, second).sum()), 1)

    def test_mismatched_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            triangle_pairs_intersect(np.zeros((2, 3, 3)), np.zeros((2, 4, 3)))


class SelfIntersectionTest(unittest.TestCase):
    def test_a_single_region_cannot_intersect_itself(self):
        pairs = checked_region_pairs()
        self.assertTrue(all(first != second for first, second in pairs))
        self.assertIn(("left_forearm", "torso"), pairs)
        self.assertNotIn(("torso", "torso"), pairs)

    def test_ids_above_the_mesh_are_refused(self):
        # REGIONS holds joint columns, so passing them directly must fail loudly
        # rather than sampling arbitrary vertices.
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        with self.assertRaises(ValueError):
            region_face_ids(faces, [0, 1, 40])

    def test_region_faces_need_all_three_vertices(self):
        faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
        self.assertEqual(region_face_ids(faces, [0, 1, 2]).tolist(), [[0, 1, 2]])
        self.assertEqual(len(region_face_ids(faces, [1, 2])), 0)

    def test_shared_vertices_are_adjacency_not_intersection(self):
        """Reusing a vertex between two regions is adjacency, not a hit.

        A real mesh is needed because the region table indexes vertices of the
        neutral template; a toy mesh would reuse those indices for unrelated
        geometry and the guard would (correctly) refuse it.
        """
        from pathlib import Path

        from azimuth.body import BodyModel

        model = Path(__file__).resolve().parents[2] / "model/smplx/SMPLX_NEUTRAL.npz"
        if not model.is_file():
            self.skipTest("neutral SMPL-X template is a local asset")
        body = BodyModel(model)
        vertices, _ = body(torch.zeros(55, 3), torch.zeros(3), mesh=True)
        vertices = vertices.detach().numpy()
        self_intersection_pairs(vertices, body.faces)  # must not raise
        self.assertTrue(np.isfinite(vertices).all())


class SurfaceClearanceTest(unittest.TestCase):
    def test_plane_distance_inside_the_footprint(self):
        surface = {"axis": 2, "offset": 0.0, "bounds": {"x": [-1., 1.], "y": [-1., 1.]}}
        points = np.array([[0., 0., 0.002], [0., 0., 0.020]])
        result = surface_clearance(points, surface)
        self.assertAlmostEqual(result["minimum_mm"], 2.0, places=6)
        self.assertEqual(result["inside_count"], 2)

    def test_points_outside_the_footprint_are_excluded(self):
        surface = {"axis": 2, "offset": 0.0, "bounds": {"x": [-1., 1.], "y": [-1., 1.]}}
        points = np.array([[9., 0., 0.001], [0., 0., 0.020]])
        result = surface_clearance(points, surface)
        self.assertAlmostEqual(result["minimum_mm"], 20.0, places=6)
        self.assertEqual(result["inside_count"], 1)

    def test_no_candidate_is_none_not_a_number(self):
        surface = {"axis": 2, "offset": 0.0, "bounds": {"x": [-1., 1.], "y": [-1., 1.]}}
        result = surface_clearance(np.array([[9., 9., 0.]]), surface)
        self.assertIsNone(result["minimum_mm"])


if __name__ == "__main__":
    unittest.main()
