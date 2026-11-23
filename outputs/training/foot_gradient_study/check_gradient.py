"""Check the split head and the gradient route independently of the train loop."""
import unittest

import torch
from torch import nn

from gradient_model import SplitLower, lifted_leg_only


class GradientRouteTest(unittest.TestCase):
    def test_split_head_preserves_initial_predictions(self):
        indices = torch.tensor([0, 3, 6, 12, 15, 21, 24, 30, 33, 66])
        old = nn.Linear(135, len(indices))
        features = torch.randn(3, 135)
        head = SplitLower(old, indices)
        torch.testing.assert_close(head(features), old(features), rtol=0., atol=0.)
        self.assertTrue(all(not p.requires_grad for p in old.parameters()))
        self.assertEqual([group.out_features for group in head.adapters], [4, 4, 2])

    def test_forward_stays_equal_and_backward_keeps_only_lifted_leg(self):
        q = torch.randn(3, 55, 3, requires_grad=True)
        t = torch.randn(3, 3, requires_grad=True)
        masked_q, masked_t = lifted_leg_only(q, t, torch.tensor([1, -1, 0]))
        torch.testing.assert_close(q, masked_q, rtol=0., atol=0.)
        torch.testing.assert_close(t, masked_t, rtol=0., atol=0.)
        (masked_q.sum() + masked_t.sum()).backward()
        expected = torch.zeros_like(q)
        expected[0, [1, 4, 7, 10]] = 1.
        expected[1, [2, 5, 8, 11]] = 1.
        torch.testing.assert_close(q.grad, expected, rtol=0., atol=0.)
        self.assertIsNone(t.grad)


if __name__ == "__main__":
    unittest.main()
