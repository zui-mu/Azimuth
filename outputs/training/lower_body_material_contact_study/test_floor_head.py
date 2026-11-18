import unittest

import torch

from azimuth.training.geometry_pose_net import project_joints

from floor_head import FloorHead, floor_agreement


FLOOR_Z = -.45


def observation(heights):
    prior = torch.zeros(10, 3)
    prior[6:, 0] = torch.tensor([-.12, -.12, .12, .12])
    prior[6:, 1] = torch.tensor([-.10, .10, -.10, .10])
    prior[6:, 2] = FLOOR_Z
    points = prior.clone()
    points[6:8, 2] += heights[0]
    points[8:10, 2] += heights[1]
    points = points.unsqueeze(0)
    cameras = torch.zeros(1, 3, 16)
    cameras[0, :, :9] = torch.eye(3).flatten()
    cameras[0, :, 9] = torch.tensor([-.55, .15, .38])
    cameras[0, :, 10] = torch.tensor([.00, .28, -.38])
    cameras[0, :, 11] = 2.
    cameras[0, :, 12:14] = .8
    cameras[0, :, 14:16] = .5
    pixels, _ = project_joints(points, cameras)
    confidence = torch.ones_like(pixels[..., 0])
    valid = torch.ones(1, 10, 1)
    leg = torch.cat(((points - prior) / .10, valid), dim=-1).flatten(1)
    ankle_valid = torch.ones(1, 2, dtype=torch.bool)
    return leg, ankle_valid, pixels, confidence, cameras, prior


class FloorHeadTests(unittest.TestCase):
    def test_rejects_lift_without_calibrated_support(self):
        leg, ankle_valid, pixels, confidence, cameras, prior = observation((.028, .002))
        logits = torch.tensor([[0., 4., -4.]])
        height = torch.tensor([[.56, .04]])
        confidence[:, 1:, 6:] = 0.
        result = floor_agreement(logits, height, leg, ankle_valid, pixels, confidence, cameras, prior, FLOOR_Z)
        self.assertFalse(result.item())

    def test_floor_evidence_supports_only_measured_side(self):
        data = observation((.028, .002))
        left = torch.tensor([[0., 4., -4.]])
        right = torch.tensor([[0., -4., 4.]])
        self.assertTrue(floor_agreement(left, torch.tensor([[.56, .04]]), *data, FLOOR_Z).item())
        self.assertFalse(floor_agreement(right, torch.tensor([[.04, .56]]), *data, FLOOR_Z).item())

    def test_ground_requires_observed_contact_and_ground_consistency(self):
        logits = torch.tensor([[0., -4., -4.]])
        low = torch.tensor([[.04, .02]])
        self.assertTrue(floor_agreement(logits, low, *observation((.002, .001)), FLOOR_Z).item())
        self.assertFalse(floor_agreement(logits, low, *observation((.032, .001)), FLOOR_Z).item())

    def test_training_provides_finite_per_foot_gradients(self):
        head = FloorHead(FLOOR_Z)
        leg, _, _, _, _, prior = observation((.014, .002))
        arm = torch.zeros(1, 48)
        logits, height = head(arm, leg, prior)
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertEqual(tuple(height.shape), (1, 2))
        loss = head.training_loss(arm, leg, prior, torch.tensor([1]), torch.tensor([[.014, .002]]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))


if __name__ == '__main__':
    unittest.main()
