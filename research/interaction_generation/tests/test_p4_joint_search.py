import unittest

import numpy as np

from interaction_generation.p4_joint_search import fixed_rows, settled, stage_variables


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

    def test_a_certified_low_margin_pose_can_stop_without_intent_labels(self):
        report = dict(
            status="pass", checks=dict(geometry="pass", contacts="pass", support="pass", naturalness="pass"),
            cad=dict(status="pass", surface_pair_count=0, inside_body_vertices=0, inside_cad_vertices=0),
            self_intersection=dict(status="pass", new_pair_count=0))
        self.assertTrue(settled(report))
        report["checks"]["support"] = "fail"
        self.assertFalse(settled(report))
        report["checks"]["support"] = "pass"
        report["self_intersection"]["status"] = "not_checked"
        self.assertFalse(settled(report))
