"""Independent checks of r3's real-grid derivative oracle."""

import unittest

import numpy as np
import torch

from interaction_generation.p9a_diff_retarget import sample_sdf
from interaction_generation.p9a_v3a_r3_sdf_probe import (
    cad_reference,
    derivatives_match,
    grid_reference,
)


class SdfOracleTests(unittest.TestCase):
    def test_xyz_zyx_affine_gradient_with_border(self):
        z, y, x = np.indices((3, 4, 5))
        field = torch.tensor(3*x + 7*y + 11*z, dtype=torch.float32)[None, None]
        low = np.array([0, 0, 0], dtype=np.float32)
        high = np.array([2, 3, 4], dtype=np.float32)
        inside = grid_reference(field, [0.25, 1.5, 1], low, high)
        self.assertEqual(inside.cell_xyz, (0, 1, 0))
        self.assertAlmostEqual(inside.value_m, 17.5)
        np.testing.assert_allclose(inside.gradient, [6, 7, 5.5])
        outside = grid_reference(field, [-0.25, 1.5, 1], low, high)
        self.assertEqual(outside.border_xyz, (-1, 0, 0))
        self.assertAlmostEqual(outside.value_m, 16)
        np.testing.assert_allclose(outside.gradient, [0, 7, 5.5])

    def test_grid_knot_selects_floor_side_and_rejects_wrong_side_or_sign(self):
        field = torch.tensor([[[-1., -1., 1.]]], dtype=torch.float32).expand(2, 2, 3)[None, None]
        low = [0, 0, 0]
        high = [2, 1, 1]
        left = grid_reference(field, [0.875, 0.5, 0.5], low, high)
        knot = grid_reference(field, [1.0, 0.5, 0.5], low, high)
        right = grid_reference(field, [1.125, 0.5, 0.5], low, high)
        self.assertEqual((left.cell_xyz[0], knot.cell_xyz[0], right.cell_xyz[0]), (0, 1, 1))
        self.assertEqual(knot.corners_zyx[0, 0].tolist(), [-1., 1.])
        q = torch.tensor([1., 0.5, 0.5], requires_grad=True)
        measured, = torch.autograd.grad(sample_sdf(field, q, torch.tensor(low, dtype=q.dtype),
                                                     torch.tensor(high, dtype=q.dtype)), q)
        np.testing.assert_allclose(knot.gradient, [2, 0, 0])
        wrong_cell = grid_reference(field, q.detach(), low, high, control_cell_xyz=left.cell_xyz)
        self.assertAlmostEqual(wrong_cell.value_m, knot.value_m)
        for candidate, expected in ((measured, True), (-measured, False), (wrong_cell.gradient, False)):
            self.assertEqual(derivatives_match(candidate, knot.gradient, atol=1e-6, rtol=1e-5), expected)

    def test_additive_barrier_chain_rule_and_max_tie(self):
        field = torch.full((1, 1, 2, 2, 2), -.001, dtype=torch.float32)
        point = np.array([.0125, 0, -.001])
        grid = grid_reference(field, point, [-1, -1, -1], [1, 1, 1])
        origin = np.zeros((2, 3))
        normal = np.repeat([[0., 0., 1.]], 2, axis=0)
        tangents = np.repeat([[[1., 0., 0.], [0., 1., 0.]]], 2, axis=0)
        polygon = np.array([[-.01, -.01], [.01, -.01], [.01, .01], [-.01, .01]])
        result = cad_reference(point, grid, margin_m=.001,
                               origin=origin, normal=normal, tangents=tangents,
                               polygons=(polygon, polygon), active=[True, True],
                               floor_m=[.001, .001], barrier_weight=2.,
                               pad_extra_m=.0005, taper_m=.004)
        self.assertAlmostEqual(result.sdf_m2, 4e-6)
        self.assertAlmostEqual(result.barrier_m2, 6.75e-6)
        np.testing.assert_allclose(result.barrier_gradient_m, [-.00225, 0, -.00675])
        self.assertEqual(result.winners, (0, 1))


if __name__ == "__main__":
    unittest.main()
