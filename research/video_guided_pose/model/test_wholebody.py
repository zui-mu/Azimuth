import unittest

import torch

from .wholebody import bounded_pose, rotation_mask


class WholeBodyTests(unittest.TestCase):
    def test_zero_delta_and_mask_identity(self):
        q, t = torch.randn(55, 3), torch.randn(3)
        mask = torch.zeros(22, dtype=torch.bool)
        model_q, model_t, _ = bounded_pose(q, t, torch.zeros(3), torch.zeros(22, 3), mask)
        torch.testing.assert_close(q, model_q, atol=0, rtol=0)
        torch.testing.assert_close(t, model_t, atol=0, rtol=0)
        model_q, model_t, delta = bounded_pose(q, t, torch.ones(3)*100., torch.ones(22, 3)*100., mask)
        torch.testing.assert_close(q, model_q, atol=0, rtol=0)
        self.assertEqual(float(delta.abs().max()), 0.)
        self.assertLessEqual(float((model_t-t).norm()), .081)

    def test_empty_and_noncollinear_evidence(self):
        points = torch.zeros(22, 3)
        support = torch.zeros(22, dtype=torch.bool)
        self.assertFalse(rotation_mask(points, support).any())
        points[1], points[4], points[7] = torch.tensor([[0., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
        support[[1, 4, 7]] = True
        mask = rotation_mask(points, support)
        self.assertTrue(mask[1] and mask[4])
        self.assertFalse(mask[0] or mask[7] or mask[2])

