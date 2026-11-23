import unittest

import torch

from interventions import pair_penalty, response_metrics


class InterventionTests(unittest.TestCase):
    def fixture(self):
        original = torch.zeros(2, 4, 3)
        changed = original.clone()
        changed[0, :2, 2] = 0.030
        changed[1, 2:, 0] = -0.040
        return original, changed, torch.tensor([False, True])

    def test_true_changed_pad_movement_passes_for_both_left_and_right(self):
        original, changed, side = self.fixture()
        score = response_metrics(original, changed, original, changed, side)
        self.assertEqual((score["pairs"], score["eligible"], score["passes"]), (2, 2, 2))
        self.assertEqual(score["median_ratio"], 1.0)
        self.assertEqual(score["fixed_pad_drift_mm"], 0.0)
        self.assertEqual(pair_penalty(original, changed, original, changed, side).item(), 0.0)

    def test_no_motion_and_motion_of_the_wrong_foot_both_fail(self):
        original, changed, side = self.fixture()
        wrong = changed.roll(2, dims=1)
        static = response_metrics(original, original, original, changed, side)
        moved = response_metrics(original, wrong, original, changed, side)
        self.assertEqual(static["passes"], 0)
        self.assertEqual(moved["passes"], 0)
        self.assertAlmostEqual(moved["fixed_pad_drift_mm"], 35.0, places=4)
        self.assertGreater(pair_penalty(original, wrong, original, changed, side),
                           pair_penalty(original, original, original, changed, side))

    def test_orthogonal_or_opposite_motion_fails_due_to_direction(self):
        original, changed, side = self.fixture()
        motion = -changed
        motion[0, :2, 0] = changed[0, :2, 2]
        motion[0, :2, 2] = 0
        score = response_metrics(original, motion, original, changed, side)
        self.assertEqual(score["passes"], 0)
        self.assertEqual([case["ratio"] for case in score["cases"]], [0.0, -1.0])

    def test_small_targets_are_unscored_and_produce_no_invalid_ratios(self):
        original, _, side = self.fixture()
        small = original.clone()
        small[:, :2, 2] = 0.008
        score = response_metrics(original, small, original, small, side)
        self.assertEqual((score["eligible"], score["passes"]), (0, 0))
        self.assertIsNone(score["median_ratio"])
        self.assertEqual([case["ratio"] for case in score["cases"]], [None, None])

    def test_pair_loss_backpropagates_to_both_model_outputs(self):
        original, changed, side = self.fixture()
        first = original.clone().requires_grad_()
        second = (0.6 * changed).requires_grad_()
        loss = pair_penalty(first, second, original, changed, side)
        loss.backward()
        self.assertTrue(torch.isfinite(first.grad).all())
        self.assertTrue(torch.isfinite(second.grad).all())
        self.assertGreater(first.grad.norm().item(), 0.0)
        self.assertGreater(second.grad.norm().item(), 0.0)
        torch.testing.assert_close(first.grad, -second.grad)


if __name__ == "__main__":
    unittest.main()
