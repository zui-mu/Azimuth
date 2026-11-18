import unittest

import torch

from azimuth.training.geometry_pose_net import project_joints
from multiview_loss import multiview_loss


def scene():
    world = torch.tensor([[[.02 + .004 * j, -.03 + .006 * j, .04] for j in range(10)]])
    cameras = torch.tensor([[1., 0., 0., 0., 1., 0., 0., 0., 1., x, 0., 1.2, .65, .68, .5, .5]
                            for x in (-.4, 0., .4)])[None]
    support = torch.ones((1, 3, 10), dtype=torch.bool)
    return world, cameras, support


def heatmaps(pixels):
    coords = (torch.arange(56) + .5) / 56
    y, x = torch.meshgrid(coords, coords, indexing='ij')
    grid = torch.stack((x, y), dim=-1)
    distance_squared = (grid - pixels[..., None, None, :]).square().sum(-1)
    return -distance_squared / (2. * (.95 / 56) ** 2)


class MultiviewLossTests(unittest.TestCase):
    def test_perfect_projection_scores_lower_than_changed_view(self):
        world, cameras, support = scene()
        pixels, _ = project_joints(world, cameras)
        ideal, perfect_report = multiview_loss(heatmaps(pixels), cameras, world, support)
        pixels[:, 0, 6:] += torch.tensor([.065, -.035])
        changed, report = multiview_loss(heatmaps(pixels), cameras, world, support)
        self.assertLess(ideal.item(), .001)
        self.assertEqual(perfect_report['triangulated'].item(), 10)
        self.assertGreater(changed.item(), ideal.item() + .01)
        self.assertGreater(report['metric'].item(), perfect_report['metric'].item())
        self.assertGreater(report['reprojection'].item(), perfect_report['reprojection'].item())

    def test_has_finite_gradients_in_heatmap(self):
        world, cameras, support = scene()
        pixels, _ = project_joints(world, cameras)
        pixels[:, 1, 6:, 1] -= .02
        logits = heatmaps(pixels).requires_grad_()
        loss, _ = multiview_loss(logits, cameras, world, support)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), .001)

    def test_excludes_insufficient_geometry_even_when_predictions_diverge(self):
        world, cameras, support = scene()
        cameras[:, 1:] = cameras[:, :1]
        pixels, _ = project_joints(world, cameras)
        pixels[:, 1:] += .04
        logits = heatmaps(pixels).requires_grad_()
        loss, report = multiview_loss(logits, cameras, world, support)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(report['triangulated'].item(), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_does_not_train_from_an_unobserved_ray(self):
        world, cameras, support = scene()
        support[:, 1] = False
        pixels, _ = project_joints(world, cameras)
        base, _ = multiview_loss(heatmaps(pixels), cameras, world, support)
        pixels[:, 1] += .2
        other, _ = multiview_loss(heatmaps(pixels), cameras, world, support)
        torch.testing.assert_close(base, other)


if __name__ == '__main__':
    unittest.main()
