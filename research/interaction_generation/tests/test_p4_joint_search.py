import unittest

import numpy as np

from interaction_generation.p4_joint_search import fixed_rows, stage_variables


class P4JointSearchTest(unittest.TestCase):
    def test_same_correspondence_and_sample_order_for_both_poses(self):
        class Model:
            @staticmethod
            def residual(batch, state):
                assert state == "current"
                # The row-zero choice is applied to every pose, just like LocalModel.
                return batch[:, [abs(batch[0]).argmin()]]

        a, b = fixed_rows(Model(), np.array([1., 2.]), np.array([3., 0.]), "current")
        np.testing.assert_array_equal(a, [1.])
        np.testing.assert_array_equal(b, [3.])

    def test_stage_a_arms_only_when_supporting_and_stage_b_is_bounded(self):
        jids = np.array([(i, j) for i in range(22) for j in range(3)])
        base, lim_a, root_a = stage_variables(jids, "A", [])
        bear, _, _ = stage_variables(jids, "A", [{"role": "support", "body_part": "left_palm"}])
        upper, lim_b, root_b = stage_variables(jids, "B", [])
        self.assertNotIn(18, base[:, 0])
        self.assertIn(18, bear[:, 0])
        self.assertIn(3, upper[:, 0])
        self.assertLess(lim_b[upper[:, 0] == 3].max(), lim_a.max())
        self.assertLess(root_b, root_a)
