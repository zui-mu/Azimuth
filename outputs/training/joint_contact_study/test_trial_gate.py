import unittest

from run_joint import expansion_result, validation_rank


class PilotGateTests(unittest.TestCase):
    def row(self, pair, phys=9, action=19, deep=1):
        return dict(pair_joint=pair, physical=phys, action=action, floor_gt_5=deep, joint=3,
                    pair_physical=3, bar=2, paired_mm=8.)

    def test_requires_all_guards_in_two_matched_seeds(self):
        control = [self.row(0), self.row(1), self.row(0)]
        good = [self.row(2), self.row(3), self.row(1)]
        bad = [self.row(2), self.row(3, phys=8), self.row(2, deep=2)]
        self.assertTrue(expansion_result(control, good)["pass"])
        self.assertFalse(expansion_result(control, bad)["pass"])

    def test_joint_pass_outranks_lower_bar_count(self):
        a = self.row(1)
        b = dict(a, pair_joint=2, bar=4)
        self.assertLess(validation_rank(b), validation_rank(a))


if __name__ == "__main__":
    unittest.main()
