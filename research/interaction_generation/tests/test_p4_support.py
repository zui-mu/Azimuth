import unittest

import numpy as np

from interaction_generation.acceptance import support_equilibrium
from interaction_generation.p4_support import Margin, SupportGate, contact_hull


class P4SupportTest(unittest.TestCase):
    def test_low_margin_state_does_not_accumulate_tolerance(self):
        gate = SupportGate()
        gate.record(Margin(True, 2.54))
        self.assertTrue(gate.accepts(Margin(True, 2.45)))
        gate.record(Margin(True, 2.45))
        self.assertFalse(gate.accepts(Margin(True, 2.40)))
        self.assertFalse(gate.accepts(Margin(False, None)))
        self.assertTrue(gate.accepts(Margin(True, 3.)))

    def test_establishment_and_high_margin(self):
        gate = SupportGate()
        self.assertTrue(gate.accepts(Margin(False, None)))
        gate.record(Margin(True, 12.))
        self.assertFalse(gate.accepts(Margin(True, 9.8)))
        self.assertTrue(gate.accepts(Margin(True, 10.3)))
        gate.record(Margin(True, 51.1))
        self.assertFalse(gate.accepts(Margin(True, 35.)))

    def test_compact_hull_preserves_frozen_wrench_feasibility(self):
        square = np.array([[x, y, z] for x in (-.1, 0., .1)
                           for y in (-.1, 0., .1) for z in (0.,)])
        for z, dy in ((0., .12), (.44, -.12)):
            points = np.vstack([square, square+[0., dy, z]])
            normals = np.tile([0., 0., 1.], (len(points), 1))
            groups = np.repeat(["a", "b"], len(square))
            keep = np.r_[contact_hull(square, normals[:len(square)]),
                         contact_hull(points[len(square):], normals[len(square):])+len(square)]
            self.assertEqual(len(keep), 8)
            for com in ([0., dy/2, .7], [-.1, -.1, .7], [.11, dy/2, .7]):
                full = support_equilibrium(com, points, normals, groups=groups)
                compact = support_equilibrium(com, points[keep], normals[keep], groups=groups[keep])
                self.assertEqual(compact["status"], full["status"])

    def test_nonparallel_normals_are_never_subsampled(self):
        points = np.eye(3)
        np.testing.assert_array_equal(contact_hull(points, points), np.arange(3))
