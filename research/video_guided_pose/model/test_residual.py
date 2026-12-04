import math
import unittest

import torch

from azimuth.body import MODEL_TO_CHAIR, axis_angle_to_matrix
from .residual import ResidualPoseNet, compose_pose, rotation_6d


class PoseResidualTests(unittest.TestCase):
    def test_identity_and_native_frame(self):
        pose = torch.linspace(-.05, .05, 165).reshape(55, 3)
        t = torch.tensor([.1, .2, .3])
        zero = torch.zeros(22, 6)
        result, translation, _ = compose_pose(pose, t, torch.zeros(3), zero)
        self.assertTrue(torch.equal(result, pose))
        self.assertTrue(torch.equal(translation, t))
        rotations = zero.clone()
        rotations[16, 4] = .1
        result, translation, _ = compose_pose(pose, t, torch.tensor([.01, 0, 0]), rotations)
        torch.testing.assert_close(translation - t, torch.tensor([-.01, 0, 0]))
        self.assertTrue(torch.equal(result[22:], pose[22:]))
        self.assertTrue(torch.equal(result[20], pose[20]))
        self.assertFalse(torch.equal(result[16], pose[16]))

    def test_rotation_and_gradients(self):
        pose = torch.zeros(55, 3)
        pose[0, 1] = math.pi - .00001
        rot = torch.zeros(22, 6, requires_grad=True)
        dr = torch.tensor([.02, .01, .03], requires_grad=True)
        q, t, r = compose_pose(pose, torch.zeros(3), dr, rot, preserve_identity=False)
        torch.testing.assert_close(axis_angle_to_matrix(q[:22]), r, atol=2e-6, rtol=0)
        (q[:22].sum() + t.sum()).backward()
        self.assertTrue(torch.isfinite(rot.grad).all())
        self.assertGreater(rot.grad.norm().item(), 0.)
        self.assertGreater(dr.grad.norm().item(), 0.)
        d = torch.tensor([0., 0., 0., 0., 0., .4])
        expected = rotation_6d(d)
        frame = torch.from_numpy(MODEL_TO_CHAIR)
        full = torch.zeros(22, 6)
        full[0] = d
        _, _, r = compose_pose(pose, torch.zeros(3), torch.zeros(3), full)
        torch.testing.assert_close(r[0], frame.T @ expected @ frame @ axis_angle_to_matrix(pose[0]))

    def test_view_permutation_and_mask(self):
        from .features import VIEW_WIDTH, NODE_WIDTH
        network = ResidualPoseNet(list(range(21)))
        with torch.no_grad():
            network.root.bias.normal_()
            network.local.weight.normal_(std=.03)
        nodes = torch.randn(22, NODE_WIDTH)
        views = torch.randn(4, 22, VIEW_WIDTH)
        mask = torch.rand(4, 22) > .4
        mask[:, 1] = False
        order = [2, 0, 3, 1]
        a = network(nodes, views, mask)
        b = network(nodes, views[order], mask[order])
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
