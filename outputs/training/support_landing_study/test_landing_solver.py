import unittest

import torch

from landing_solver import pad_landmarks, support_mask, target_loss


class LandingSolverTests(unittest.TestCase):
    def test_only_xyz_can_see_a_horizontal_move(self):
        current = torch.zeros((4, 3))
        target = torch.tensor([[.03, 0., 0.]] * 4)
        mask = torch.ones(4, dtype=torch.bool)
        self.assertEqual(target_loss(current, target, mask, "state").item(), 0.)
        self.assertEqual(target_loss(current, target, mask, "height").item(), 0.)
        self.assertGreater(target_loss(current, target, mask, "xyz").item(), 0.)

    def test_missing_pads_and_non_supporting_feet_are_excluded(self):
        current = torch.zeros((4, 3), requires_grad=True)
        target = torch.zeros((4, 3))
        target[1:] = torch.nan
        expected = torch.tensor([True, True, False, False])
        mask = support_mask(["left"]).repeat_interleave(2)
        self.assertTrue(torch.equal(mask, expected))
        usable = mask & torch.tensor([True, False, True, True])
        loss = target_loss(current, target, usable, "xyz")
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(current.grad).all())

    def test_xyz_keeps_the_same_vertical_weight_as_height(self):
        current = torch.zeros((4, 3))
        target = current.clone()
        target[2, 2] = .03
        mask = torch.tensor([False, False, True, True])
        torch.testing.assert_close(
            target_loss(current, target, mask, "xyz"),
            target_loss(current, target, mask, "height"),
            rtol=0.,
            atol=0.,
        )

    def test_pads_follow_the_six_lowest_vertex_convention(self):
        heights = torch.tensor([9., 1., 4., 8., 2., 3., 0., 5.])
        vertices = torch.stack((heights * 2, heights * 3, heights), dim=1)
        pads = [torch.arange(len(heights))] * 4
        expected = torch.tensor([[5., 7.5, 2.5]] * 4)
        torch.testing.assert_close(pad_landmarks(vertices, pads), expected)


if __name__ == "__main__":
    unittest.main()
