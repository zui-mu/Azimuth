import unittest

import numpy as np

from azimuth.collision import assess_mesh, triangle_box_hits


class MeshContactTests(unittest.TestCase):
    def test_triangle_crossing_box_is_detected_without_vertices_inside(self):
        triangle = np.array([[[-0.2, 0, -0.01], [0.2, 0, -0.01], [0, 0.2, -0.01]]])
        count = triangle_box_hits(triangle, [-0.1, -0.1, -0.03], [0.1, 0.1, 0])
        self.assertEqual(count, 1)

    def test_triangle_on_seat_surface_is_contact(self):
        triangle = np.array([[[-0.2, 0, 0], [0.2, 0, 0], [0, 0.2, 0]]])
        count = triangle_box_hits(triangle, [-0.1, -0.1, -0.03], [0.1, 0.1, 0])
        self.assertEqual(count, 0)

    def test_reports_signed_seat_sole_and_ground_gaps(self):
        chair = {
            "collision_boxes": [{"name": "seat", "min": [-0.2, -0.2, -0.03], "max": [0.2, 0.2, 0]}],
            "seat_contact": {"x": [-0.2, 0.2], "y": [-0.2, 0.2], "z": 0},
            "floor_z": -0.45,
        }
        template = np.array([
            [0.1, -0.6, -0.09], [-0.1, -0.6, -0.09], 
            [0.1, -1.26, -0.075], [0.1, -1.27, 0.035],
            [-0.1, -1.26, -0.075], [-0.1, -1.27, 0.035],
        ])
        vertices = np.array([
            [-0.1, -0.1, -0.01], [0.1, -0.1, 0.005],
            [-0.1, 0.35, -0.452], [-0.1, 0.45, -0.450],
            [0.1, 0.35, -0.447], [0.1, 0.45, -0.445],
        ])
        faces = np.array([[0, 1, 2], [1, 4, 5]])
        summary = assess_mesh(vertices, faces, chair, template)
        self.assertAlmostEqual(summary["seat_gap_mm"]["left"], -10.)
        self.assertAlmostEqual(summary["seat_gap_mm"]["right"], 5.)
        self.assertAlmostEqual(summary["feet_gap_mm"]["left"]["heel"], -2.)
        self.assertAlmostEqual(summary["floor_minimum_gap_mm"], -2.)
        self.assertGreater(summary["intersecting_triangles_by_component"]["seat"], 0)

