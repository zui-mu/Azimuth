import unittest

import torch

from joint_loss import _bar_slack, _seat_slack, _sole_slack, reduce_violations


class JointContactLossTests(unittest.TestCase):
    def test_only_planted_foot_is_pulled_towards_floor(self):
        gaps = torch.tensor([[.010, .040], [.000, .020]], requires_grad=True)
        planted = torch.tensor([[True, False], [True, True]])
        losses = _sole_slack(gaps, planted)
        torch.testing.assert_close(losses, torch.tensor([.005, .015]))
        losses.sum().backward()
        torch.testing.assert_close(gaps.grad, torch.tensor([[1., 0.], [0., 1.]]))

    def test_in_footprint_nearest_signed_gap_detects_penetration(self):
        points = torch.tensor([[[.05, .05, -.003], [.03, .04, .002]]], requires_grad=True)
        low = torch.zeros((1, 2))
        high = torch.full((1, 2), .1)
        loss = _seat_slack(points, low, high, torch.zeros(1))
        torch.testing.assert_close(loss, torch.tensor([.0029]))
        loss.sum().backward()
        self.assertLess(float(points.grad[0, 0, 2]), 0.)

    def test_no_in_footprint_point_still_gives_useful_horizontal_gradient(self):
        points = torch.tensor([[[.106, .05, .002], [.110, .05, .002]]], requires_grad=True)
        low = torch.zeros((1, 2))
        high = torch.full((1, 2), .1)
        loss = _seat_slack(points, low, high, torch.zeros(1))
        torch.testing.assert_close(loss, torch.tensor([.006]))
        loss.sum().backward()
        self.assertGreater(float(points.grad[0, 0, 0]), 0.)
        self.assertTrue(torch.isfinite(points.grad).all())

    def test_crossbar_absent_case_is_zero_and_valid_case_has_gradient(self):
        coords = torch.tensor([[[.002, .2, .3]], [[.002, .2, .3]]], requires_grad=True)
        low = torch.zeros((2, 1, 3))
        high = torch.ones((2, 1, 3))
        has_bar = torch.tensor([[True], [False]])
        depth = _bar_slack(coords, low, high, has_bar)
        torch.testing.assert_close(depth, torch.tensor([.0019, 0.]))
        depth.sum().backward()
        torch.testing.assert_close(coords.grad, torch.tensor([[[1., 0., 0.]], [[0., 0., 0.]]]))

    def test_reductions_share_penalty_and_ignore_absent_components(self):
        violation = torch.tensor([[.005, .010, 2., 0.]])
        active = torch.tensor([[True, True, False, True]])
        torch.testing.assert_close(reduce_violations(violation, active, "mean"), torch.tensor(2./3.))
        torch.testing.assert_close(reduce_violations(violation, active, "worst"), torch.tensor((2./3.+1.5)/2.))


if __name__ == "__main__":
    unittest.main()
