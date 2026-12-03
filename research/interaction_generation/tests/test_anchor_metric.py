import unittest

import numpy as np
import torch

from interaction_generation.anchor_metric import metric_cost, metric_loss


class FiniteContactMetric(unittest.TestCase):
    def setUp(self):
        self.camera = dict(K=np.eye(3).tolist(), R=np.diag([1., -1., -1.]).tolist(),
                           t=[0., 0., 1.])
        self.face = np.array([[[0., -1., 0.], [0., 0., 0.], [1., 0., 0.]],
                              [[0., -1., 0.], [1., 0., 0.], [1., -1., 0.]]])

    def test_edge_preferred_over_interior_and_outside(self):
        pixels = np.array([[[0., .4], [.10, .4], [-.01, .4]]])
        cost, valid = metric_cost(self.camera, pixels, self.face, [[0., -.4, 0.]])
        self.assertTrue(valid)
        np.testing.assert_allclose(cost, [[0., 4.5, 7.5]])
        for chosen in (1, 2):
            raw = torch.full((1, 1, 3), -6.)
            raw[0, 0, chosen] = 6.
            raw.requires_grad_()
            loss = metric_loss(raw, torch.tensor(cost[None]), torch.tensor([True]))
            loss.backward()
            self.assertTrue(torch.isfinite(raw.grad).all())
            self.assertGreater(float(raw.grad[0, 0, chosen]), 0.)

    def test_center_same_surface_and_outside(self):
        pixels = np.array([[[.5, .5], [1.1, .5]]])
        cost, valid = metric_cost(self.camera, pixels, self.face, [[.5, -.5, 0.]])
        self.assertTrue(valid)
        np.testing.assert_array_equal(cost, [[0., 7.5]])

    def test_wrong_plane_outside_target_and_hidden_are_masked(self):
        pixels = np.array([[[.5, .5], [1.1, .5]]])
        for targets in ([[.5, -.5, .4]], [[1.1, -.5, 0.]], []):
            c, good = metric_cost(self.camera, pixels, self.face, targets)
            self.assertFalse(good)
            x = torch.zeros((1, 1, 2), requires_grad=True)
            loss = metric_loss(x, torch.tensor(c[None]), torch.tensor([good]))
            loss.backward()
            self.assertEqual(float(loss.detach()), 0.)
            torch.testing.assert_close(x.grad, torch.zeros_like(x))

    def test_grazing_is_masked(self):
        camera = dict(self.camera, t=[-20.,0.,1.])
        cost, valid = metric_cost(camera, np.array([[[-19.5, .5]]]), self.face, [[.5,-.5,0.]])
        self.assertFalse(valid)
