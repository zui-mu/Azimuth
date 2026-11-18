import unittest

import torch

from azimuth.training.geometry_pose_net import project_joints

try:
    from azimuth.training.arm_pose_fusion import ArmPoseFusion
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.arm_pose_fusion':
        raise
    from arm_pose_fusion import ArmPoseFusion


class ArmPoseFusionTests(unittest.TestCase):
    def setUp(self):
        self.mean = torch.tensor([[0.0, 0.0, 2.0]] * 6)
        self.actual = self.mean + torch.tensor([0.1, 0.03, 0.025])
        self.cameras = torch.stack([
            torch.cat((torch.eye(3).flatten(), torch.tensor([x, y, 0., .7, .7, .5, .5])))
            for x, y in ((.9, 0.), (-.9, 0.), (0., .9))
        ])[None]
        self.points, _ = project_joints(self.actual[None], self.cameras)
        self.confidence = torch.ones((1, 3, 6))

    def test_ray_fusion_recovers_direction_and_improves_prior(self):
        model = ArmPoseFusion(self.mean)
        result = model.evidence(self.points, self.confidence, self.cameras)
        actual = self.actual - self.mean
        distance = torch.linalg.vector_norm(result['delta_m'][0] - actual, dim=-1)
        self.assertTrue(torch.all(distance < torch.linalg.vector_norm(actual, dim=-1) * .4))

    def test_reordering_views_preserves_estimate(self):
        model = ArmPoseFusion(self.mean)
        confidence = self.confidence * torch.tensor([.4, .7, .9])[None, :, None]
        batch = (self.points, confidence, self.cameras)
        natural = model.evidence(*batch)
        shuffled = model.evidence(*(value[:, [2, 0, 1]] for value in batch))
        torch.testing.assert_close(natural['delta_m'], shuffled['delta_m'], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(natural['features'], shuffled['features'], rtol=1e-5, atol=1e-6)

    def test_inactive_observations_recover_mean_after_head_has_changed(self):
        model = ArmPoseFusion(self.mean)
        with torch.no_grad():
            model.head[-1].bias.fill_(.5)
        estimate = model(self.points, torch.zeros_like(self.confidence), self.cameras)
        torch.testing.assert_close(estimate, torch.zeros(1, 69))


if __name__ == '__main__':
    unittest.main()
