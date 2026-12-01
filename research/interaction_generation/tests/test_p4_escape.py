import unittest

import numpy as np

from interaction_generation.p4_escape import Penetration, bearing_lift, cad_violation, passes_transition, self_violation


class EscapeGateTest(unittest.TestCase):
    def test_depth_and_extent_both_must_improve_within_resolution(self):
        initial = Penetration(True, .004, 8e-8)
        self.assertTrue(passes_transition(initial, Penetration(True, .003, 6e-8)))
        self.assertFalse(passes_transition(initial, Penetration(True, .003, 9e-8)))
        self.assertFalse(passes_transition(initial, Penetration(True, .005, 6e-8)))
        self.assertFalse(passes_transition(initial, initial))

    def test_clear_constraint_cannot_be_traded_for_another_recovery(self):
        clear = Penetration(False)
        contact = Penetration(True)
        self.assertFalse(passes_transition(clear, contact))
        self.assertTrue(passes_transition(contact, clear))
        self.assertTrue(passes_transition(clear, clear))

    def test_exact_crossing_without_inside_vertices_has_continuous_measure(self):
        class Cad:
            triangles = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
            normals = np.array([[0., 0., 1.]])

        vertices = np.array([[.2, .2, -.01], [.6, .2, .02], [.2, .6, -.01]])
        faces = np.array([[0, 1, 2]])
        receipt = dict(status="fail", inside_body_ids=[], inside_cad_ids=[],
                       surface_pairs=[[0, 0]], transverse_pairs=[[0, 0]])
        measured = cad_violation(vertices, faces, Cad(), receipt)
        self.assertTrue(measured.blocked)
        self.assertAlmostEqual(measured.depth, .01)
        self.assertGreater(measured.extent, 0.)
        vertices[vertices[:, 2] < 0, 2] /= 2
        improved = cad_violation(vertices, faces, Cad(), receipt)
        self.assertTrue(passes_transition(measured, improved))

    def test_self_pairs_can_migrate_inside_already_involved_region(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                             [.2, .2, -.01], [.6, .2, .02], [.2, .6, -.01]])
        measure = self_violation(vertices, np.array([[0, 1, 2], [3, 4, 5]]), [(0, 1)])
        self.assertGreater(measure.depth, 0.)
        self.assertGreater(measure.extent, 0.)
        self.assertFalse(self_violation(vertices, np.empty((0, 3), dtype=int), []).blocked)

    def test_bearing_lift_targets_same_support_plane_without_reposing(self):
        from types import SimpleNamespace

        class Cad:
            def nearest(self, points, region):
                closest = points.copy()
                closest[:, 2] = {"top": .45, "other": .35}[region]
                return SimpleNamespace(closest_m=closest, normal=np.tile([0., 0., 1.], (len(points), 1)))

        vertices = np.array([[0., 0., .430], [.05, 0., .440], [0., .05, .448]])
        contacts = [dict(surface="top", role="support", samples=[0]), dict(surface="top", role="support", samples=[1, 2])]
        np.testing.assert_allclose(bearing_lift(vertices, Cad(), contacts), [0., 0., .022])
        contacts[-1]["surface"] = "other"
        self.assertIsNone(bearing_lift(vertices, Cad(), contacts))
