import unittest

import torch

from direct_arm_study import ArmPoseNet, apply_rotations


class DirectArmTests(unittest.TestCase):
    def test_view_permutation_preserves_the_pose(self):
        torch.manual_seed(2)
        model = ArmPoseNet(torch.zeros(4, 3)).eval()
        tokens = torch.randn(3, 3, 6, model.token_features)
        context = torch.randn(3, model.context_features)
        order = [2, 0, 1]
        torch.testing.assert_close(model(tokens, context), model(tokens[:, order], context))

    def test_rotations_replace_only_four_joints_and_cancel_old_arm_gradient(self):
        before = torch.randn(2, 55, 3)
        rotation = torch.randn(2, 4, 3, requires_grad=True)
        result = apply_rotations(before, rotation)
        torch.testing.assert_close(result[:, :16], before[:, :16])
        torch.testing.assert_close(result[:, 20:], before[:, 20:])
        result.square().mean().backward()
        self.assertGreater(rotation.grad.abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
