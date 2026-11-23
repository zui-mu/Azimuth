import unittest

import torch

from evaluate_estimated import kwargs_for


class CueIsolationTests(unittest.TestCase):
    def test_variants_replace_only_the_named_reference_cues(self):
        row = dict(support_flag={"north": torch.tensor([[True, False]])},
                   height_m=torch.tensor([[.02, .04, .06, .08]]),
                   height_valid=torch.tensor([[True, True, True, False]]))
        self.assertEqual(kwargs_for("reference", row, "north"), {})
        self.assertEqual(set(kwargs_for("state", row, "north")), {"support"})
        self.assertEqual(set(kwargs_for("height", row, "north")), {"height", "valid"})
        self.assertEqual(set(kwargs_for("both", row, "north")), {"support", "height", "valid"})
        self.assertIs(kwargs_for("height", row, "north")["valid"], row["height_valid"])


if __name__ == "__main__":
    unittest.main()
