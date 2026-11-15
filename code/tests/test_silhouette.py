import unittest

import numpy as np
import torch

from azimuth.geometry import Camera
from azimuth.silhouette import SilhouetteFitter


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera("front", np.array([[100., 0., 40.], [0., 100., 30.], [0., 0., 1.]]),
                             np.eye(3), np.zeros(3), 80, 60)
        self.vertices = np.array([[-0.4, -0.4, 2.], [0.4, -0.4, 2.],
                                  [0.4, 0.4, 2.], [-0.4, 0.4, 2.]])
        self.faces = np.array([[0, 1, 2], [0, 2, 3]])
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[10:50, 20:60] = 255
        self.masks = {"front": mask}

    def test_render_uses_pixel_centers_and_camera_depth(self):
        chair = {"collision_boxes": [
            {"min": [-0.20, -0.30, 1.3], "max": [-0.06, 0.30, 1.5]},
            {"min": [0.06, -0.30, 2.3], "max": [0.20, 0.30, 2.5]},
        ]}
        fit = SilhouetteFitter([self.camera], self.masks, self.faces, chair)
        mask = fit.render_masks(self.vertices, width=80)["front"]
        self.assertTrue(mask[11, 40])
        self.assertFalse(mask[30, 29])
        self.assertTrue(mask[30, 48])
        self.assertFalse(mask[9, 40])

    def test_alignment_provides_gradients_towards_the_reference(self):
        fit = SilhouetteFitter([self.camera], self.masks, self.faces, {"collision_boxes": []},
                               scaled_width=80)
        moved = self.vertices + [0.08, 0., 0.]
        fit.refresh(moved)
        verts = torch.tensor(moved, dtype=torch.float64, requires_grad=True)
        loss = fit.loss(verts)
        loss.backward()
        self.assertTrue(torch.isfinite(verts.grad).all())
        self.assertGreater(verts.grad[:, 0].sum().item(), 0)
        self.assertGreater(loss.item(), 0)
        self.assertAlmostEqual(fit.metrics(self.vertices, width=80)["front"]["iou"], 1.0)
