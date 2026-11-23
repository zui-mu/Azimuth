import unittest

from diagnose_landing import select_information


class DecisionTests(unittest.TestCase):
    def test_prefers_simple_information_when_it_recovers_the_same_examples(self):
        scored = {
            "state": {"recovered": 3, "control_losses": 0},
            "height": {"recovered": 3, "control_losses": 0},
            "reference_xyz": {"recovered": 3, "control_losses": 0},
        }
        self.assertEqual(select_information(scored), "state")

    def test_rejects_any_arm_that_loses_passing_control(self):
        scored = {
            "state": {"recovered": 2, "control_losses": 0},
            "height": {"recovered": 4, "control_losses": 1},
            "reference_xyz": {"recovered": 4, "control_losses": 0},
        }
        self.assertEqual(select_information(scored), "reference_xyz")


if __name__ == "__main__":
    unittest.main()
