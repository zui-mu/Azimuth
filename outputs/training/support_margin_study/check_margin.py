import unittest

import torch

from margin_model import planted_loss, margin_loss


class MarginTests(unittest.TestCase):
    def test_gradient_corrects_low_and_high_with_zero_inside(self):
        gaps = torch.tensor([-.005, .005, .002], requires_grad=True)
        margin_loss(gaps).sum().backward()
        self.assertLess(gaps.grad[0], 0)
        self.assertGreater(gaps.grad[1], 0)
        self.assertEqual(gaps.grad[2], 0)

    def test_raised_feet_excluded_without_suppressing_both_planted(self):
        gaps = torch.full((3, 2), -.005, requires_grad=True)
        planted_loss(gaps, torch.tensor([1, -1, 0])).backward()
        self.assertEqual(gaps.grad[0, 0], 0)
        self.assertEqual(gaps.grad[1, 1], 0)
        self.assertEqual(int((gaps.grad < 0).sum()), 4)


if __name__ == "__main__":
    unittest.main()

