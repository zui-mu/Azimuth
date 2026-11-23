import unittest

import torch
from torch import nn

from bilateral_contact import BilateralContact


class SyntheticSurface(nn.Module):
    def forward(self, pose, translation):
        return pose + translation, pose


def fixture():
    loss = BilateralContact.__new__(BilateralContact)
    nn.Module.__init__(loss)
    loss.surface = SyntheticSurface()
    loss.groups = torch.tensor([0, 0])
    loss.floors = torch.tensor([0.])
    loss.planted = torch.tensor([[True, True], [True, False]])
    loss.left_sole = torch.tensor([0, 1])
    loss.right_sole = torch.tensor([2, 3])
    loss.seat_indices = torch.tensor([4])
    loss.seat_low = torch.tensor([[0., 0.]])
    loss.seat_high = torch.tensor([[1., 1.]])
    loss.seat_z = torch.tensor([.45])
    loss.have_seat = torch.tensor([True])
    loss.bar_faces = torch.tensor([[0, 1, 2]])
    loss.bar_boxes = torch.zeros(1, 1, 2, 3)
    loss.bar_valid = torch.zeros(1, 1, dtype=torch.bool)
    return loss


def pose(heights):
    points = torch.zeros(1, 5, 3)
    z = torch.tensor(heights)
    points[0, :, 2] = z
    points[0, 4, :2] = .5
    return points.requires_grad_()


class BilateralContactTest(unittest.TestCase):
    def test_penetrating_heel_and_floating_other_foot_both_get_gradient(self):
        points = pose([-.003, .003, .015, .010, .452])
        loss = fixture()(points, torch.zeros(1, 3), torch.tensor([0]))
        self.assertGreater(float(loss.detach()), 0.)
        loss.backward()
        self.assertLess(float(points.grad[0, 0, 2]), 0.)
        self.assertGreater(float(points.grad[0, 3, 2]), 0.)
        torch.testing.assert_close(points.grad[0, [1, 2, 4], 2], torch.zeros(3))
        self.assertTrue(torch.isfinite(points.grad).all())

    def test_contact_inside_window_and_no_bar_has_no_bias(self):
        points = pose([0., .01, .004, .009, .452])
        loss = fixture()(points, torch.zeros(1, 3), torch.tensor([0]))
        torch.testing.assert_close(loss, torch.zeros(()))
        loss.backward()
        torch.testing.assert_close(points.grad, torch.zeros_like(points))

    def test_floating_seat_has_independent_downward_gradient(self):
        points = pose([0., .01, .004, .009, .47])
        loss = fixture()(points, torch.zeros(1, 3), torch.tensor([0]))
        loss.backward()
        self.assertGreater(float(points.grad[0, 4, 2]), 0.)
        torch.testing.assert_close(points.grad[0, :4], torch.zeros(4, 3))

    def test_single_support_rejected(self):
        points = pose([0., .01, .004, .009, .452])
        with self.assertRaisesRegex(ValueError, "both feet"):
            fixture()(points, torch.zeros(1, 3), torch.tensor([1]))


if __name__ == "__main__":
    unittest.main()
