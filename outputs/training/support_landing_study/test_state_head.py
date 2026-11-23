import unittest

import torch
from state_head import SupportStateHead, balanced_role_loss


class StateHeadTests(unittest.TestCase):
    def test_only_feedback_mode_responds_to_state_override(self):
        x = torch.ones(3, 9)
        direct = SupportStateHead(9, 9, 4, False)
        feedback = SupportStateHead(9, 9, 4, True)
        feedback.load_state_dict(direct.state_dict())
        for model in (direct, feedback):
            with torch.no_grad():
                model.pose.weight[:, -2:] = 1.
            zero, _ = model(x, override=torch.zeros(3, 2))
            one, _ = model(x, override=torch.ones(3, 2))
            self.assertEqual(bool((zero != one).any()), model.feedback)

    def test_role_loss_remains_finite_for_a_single_class(self):
        score = torch.zeros(4, 2, requires_grad=True)
        cost = balanced_role_loss(score, torch.ones_like(score, dtype=torch.bool))
        self.assertAlmostEqual(cost.item(), 0.693147, places=5)
        cost.backward()
        self.assertTrue(torch.isfinite(score.grad).all())


if __name__ == "__main__":
    unittest.main()
