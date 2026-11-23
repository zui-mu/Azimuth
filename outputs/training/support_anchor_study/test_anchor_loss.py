import unittest

import torch

from anchor_loss import absolute_pair_penalty, pair_penalty


class AbsolutePairPenaltyTest(unittest.TestCase):
    def test_preserved_penetration_produces_upward_gradient_on_both_support_pads(self):
        source = torch.zeros(2, 4, 3)
        goal = source.clone()
        goal[:, :2, 2] = torch.tensor([.04, .02])
        start = source.clone()
        start[:, 2:, 2] = -.006
        swapped = start + goal - source
        swapped.requires_grad_()
        side = torch.zeros(2, dtype=torch.bool)
        self.assertEqual(pair_penalty(start, swapped, source, goal, side).item(), 0.)
        loss = absolute_pair_penalty(start, swapped, source, goal, side)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertTrue((swapped.grad[:, 2:, 2] < 0).all())
        self.assertTrue((swapped.grad[:, :2] == 0).all())

    def test_match_reference_in_both_directions_and_on_each_side(self):
        source = torch.zeros(4, 4, 3, dtype=torch.float64)
        goal = source.clone()
        sides = torch.tensor([False, False, True, True])
        for i, foot in enumerate((slice(0, 2), slice(0, 2), slice(2, 4), slice(2, 4))):
            goal[i, foot, 2] = .04 if i % 2 == 0 else -.04
        torch.testing.assert_close(absolute_pair_penalty(source, goal, source, goal, sides),
                                   torch.zeros((), dtype=torch.float64), atol=0., rtol=0.)

    def test_movement_keeps_legacy_scale_and_xy_and_fixed_term_tracks_reference(self):
        source = torch.zeros(1, 4, 3)
        goal = source.clone()
        goal[0, 2:, 2] = .03
        guess = goal.clone()
        guess[0, 2:, 0] = .009
        sides = torch.tensor([True])
        expected = pair_penalty(source, guess, source, goal, sides)
        torch.testing.assert_close(absolute_pair_penalty(source, guess, source, goal, sides), expected)
        reference_offset = goal.clone()
        reference_offset[0, 0, 1] = -.007
        self.assertGreater(absolute_pair_penalty(source, guess, source, reference_offset, sides).item(),
                           expected.item())


if __name__ == "__main__":
    unittest.main()
