import unittest

import numpy as np
import torch

from interaction_generation.anchor_perception import (
    AnchorHead, finite_hits, localization_loss, placement,
)


class AnchorTests(unittest.TestCase):
    def test_finite_surface_and_pixel_center(self):
        camera = dict(K=np.eye(3), R=np.eye(3), t=[0, 0, 1])
        triangles = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        hits = finite_hits(camera, [[.25, .25], [1, 1]], triangles)
        np.testing.assert_allclose(hits[0], [.25, .25, 0])
        self.assertTrue(np.isnan(hits[1]).all())

    def test_placement_recovers_translation(self):
        points = np.eye(3)
        shift = np.array([.03, -.05, .02])
        result, yaw = placement(points, points + shift, np.ones(3), False)
        np.testing.assert_allclose(result, shift)
        self.assertEqual(yaw, 0.)

    def test_localization_masks_unknown_but_penalizes_hover(self):
        logits = torch.zeros(2, 4, 4, requires_grad=True)
        loss = localization_loss(logits, torch.zeros_like(logits), torch.tensor([False, True]))
        loss.backward()
        self.assertEqual(logits.grad[0].abs().max().item(), 0.)
        self.assertGreater(logits.grad[1].abs().max().item(), 0.)

    def test_head_keeps_per_pixel_surface_scores(self):
        model = AnchorHead(7, 11, 3)
        out = model(torch.zeros(2, 7, 32, 32), torch.zeros(2, 11), torch.zeros(2, dtype=torch.long))
        self.assertEqual(out['heat'].shape, (2, 32, 32))
        self.assertEqual(out['surface'].shape, (2, 3))
