import unittest

import torch

from vertical_loss import support_height_loss


class SupportHeightLossTest(unittest.TestCase):
    def test_fixed_heel_and_forefoot_get_vertical_correction_on_both_sides(self):
        moving_right = torch.tensor([False, True])
        reference = torch.zeros(2, 4, 3)
        reference[..., 2] = -0.4
        prediction = reference.clone()
        prediction[0, 2:, 2] += torch.tensor([-.005, .010])
        prediction[1, :2, 2] += torch.tensor([.010, -.005])
        prediction.requires_grad_()

        loss = support_height_loss(prediction, reference, moving_right)
        torch.testing.assert_close(loss, torch.tensor(.1))
        loss.backward()

        gradient = torch.zeros_like(prediction)
        gradient[0, 2:, 2] = torch.tensor([-4., 8.])
        gradient[1, :2, 2] = torch.tensor([8., -4.])
        torch.testing.assert_close(prediction.grad, gradient)

    def test_horizontal_drift_and_motion_of_changing_foot_give_zero_loss(self):
        reference = torch.rand(1, 4, 3)
        prediction = reference.clone()
        prediction[..., :2] += .10
        prediction[0, 2:, 2] += .08
        prediction.requires_grad_()

        loss = support_height_loss(prediction, reference, torch.tensor([True]))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))

    def test_rejects_wrong_pad_shape_or_moving_side_count(self):
        points = torch.zeros(2, 4, 3)
        with self.assertRaises(ValueError):
            support_height_loss(points[:, :3], points[:, :3], torch.tensor([True, False]))
        with self.assertRaises(ValueError):
            support_height_loss(points, points, torch.tensor([True]))


if __name__ == "__main__":
    unittest.main()
