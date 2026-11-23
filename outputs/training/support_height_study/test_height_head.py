import unittest

import torch

from height_head import HeightPoseHead, conditioning


class HeightHeadTests(unittest.TestCase):
    def test_missing_height_is_zero_and_inputs_are_ordered(self):
        roles = torch.tensor([[True, False]])
        initial = torch.tensor([[.010, .020, .030, .040]])
        desired = torch.tensor([[.021, .020, .030, .010]])
        valid = torch.tensor([[True, False, True, False]])
        a = conditioning(roles, initial, desired, use_height=False, valid=valid)
        b = conditioning(roles, initial, desired, use_height=True, valid=valid)
        torch.testing.assert_close(a[0, :2], torch.tensor([.5, -.5]))
        torch.testing.assert_close(a[0, 2:], torch.zeros(4))
        torch.testing.assert_close(b[0, 2:], torch.tensor([.22, 0., 0., 0.]))

    def test_initial_pose_offset_is_zero_for_all_valid_inputs(self):
        head = HeightPoseHead(20, 8, 30)
        values = head(torch.randn(4, 20), torch.randn(4, 6))
        torch.testing.assert_close(values, torch.zeros(4, 30), atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()
