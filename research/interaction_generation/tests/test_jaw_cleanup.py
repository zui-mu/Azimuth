import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from interaction_generation.jaw_cleanup import clean


class JawCleanupTest(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((55, 3), dtype=np.float32)
        self.q[22, 1] = .002
        self.q[25, 2] = .1
        self.t = np.array([.1, .2, .3], dtype=np.float32)
        self.body = object()
        self.labels = np.array([15, 22, 7, 8, 7, 8, 15, 22, 22, 23, 24])
        self.contacts = [dict(body_part="left_sole", surface="ground", role="support"),
                         dict(body_part="left_palm", surface="bench", role="touch")]

    def exact(self, pairs):
        labels = [sorted(self.labels[list(p)].tolist()) for p in pairs]
        return dict(status="fail" if pairs else "pass", ground_min_mm=1.,
                    checks=dict(geometry="fail" if pairs else "pass", contacts="pass",
                                support="pass", naturalness="pass"),
                    cad=dict(status="pass", surface_pairs=[], transverse_pairs=[],
                             inside_body_ids=[], inside_cad_ids=[]),
                    contacts=[dict(e, status="pass", close_count=3) for e in self.contacts],
                    support=dict(status="pass", missing_support_groups=[]),
                    naturalness=dict(status="pass", violations=[]),
                    self_intersection=dict(status="fail" if pairs else "pass",
                                           new_pair_count=len(pairs), new_pairs=pairs,
                                           new_label_pairs=labels, resting_pairs_present=[],
                                           migrated_intrinsic_pairs=[], eyeball_shell_pairs=[],
                                           adjacent_joint_fold_pairs=[], intrinsic_toe_pairs=[],
                                           thigh_touch_pairs=[]))

    def solve(self, start, candidates):
        evaluate = Mock(side_effect=candidates)
        verifier = SimpleNamespace(body=self.body, face_labels=self.labels, evaluate=evaluate)
        result = clean(self.body, verifier, None, self.q, self.t, self.contacts, start)
        return (*result, evaluate)

    def test_preserves_pose_outside_jaw_x_and_clears_active_head_jaw(self):
        start, done = self.exact([[0, 1], [2, 3]]), self.exact([[2, 3]])
        q, report, trace, evaluate = self.solve(start, [start, done])
        self.assertTrue(trace["applied"])
        self.assertIs(report, done)
        self.assertEqual(report["status"], "fail")
        self.assertAlmostEqual(np.rad2deg(q[22, 0]), 1., places=5)
        keep = np.ones(self.q.shape, dtype=bool)
        keep[22, 0] = False
        np.testing.assert_array_equal(self.q[keep], q[keep])
        self.assertEqual(self.q[22, 0], 0.)
        self.assertTrue(all(np.array_equal(call.args[1], self.t) for call in evaluate.call_args_list))

    def test_does_not_accept_a_relocated_head_jaw_or_new_unrelated_pair(self):
        start = self.exact([[0, 1], [2, 3]])
        moved = self.exact([[2, 3], [6, 7]])
        new = self.exact([[4, 5]])
        q, report, trace, _ = self.solve(start, [moved, new, new, new, new, new])
        self.assertIs(q, self.q)
        self.assertIs(report, start)
        self.assertFalse(trace["applied"])

    def test_rejects_cad_containment_even_at_unchanged_pair_counts(self):
        start, candidate = self.exact([[0, 1]]), self.exact([])
        start["cad"].update(status="fail", inside_cad_ids=[4], surface_pairs=[[2, 7]])
        candidate["cad"].update(status="fail", inside_cad_ids=[5], surface_pairs=[[2, 7]])
        _, _, trace, _ = self.solve(start, [candidate] * 6)
        self.assertFalse(trace["applied"])

    def test_rejects_same_count_cad_pair_substitution(self):
        start, candidate = self.exact([[0, 1]]), self.exact([])
        start["cad"].update(status="fail", surface_pairs=[[2, 7]])
        candidate["cad"].update(status="fail", surface_pairs=[[3, 7]])
        _, _, trace, _ = self.solve(start, [candidate] * 6)
        self.assertFalse(trace["applied"])

    def test_certified_head_eye_shell_pairs_can_be_new(self):
        start, candidate = self.exact([[0, 1]]), self.exact([])
        candidate["self_intersection"]["eyeball_shell_pairs"] = [[0, 10], [6, 9]]
        _, report, trace, _ = self.solve(start, [candidate] * 6)
        self.assertIs(report, candidate)
        self.assertTrue(trace["applied"])
        self.assertEqual(trace["allowed_new_eyeball_shell_pair_count"], 2)
        self.assertEqual(trace["allowed_new_eyeball_shell_pairs"], [[0, 10], [6, 9]])
        self.assertEqual(trace["attempts"][0]["allowed_new_eyeball_shell_pair_count"], 2)

    def test_only_certified_unblocked_head_eye_pairs_are_allowed(self):
        start = self.exact([[0, 1]])
        for condition in ("uncertified_eye", "remote_shell_marker", "blocked_eye",
                          "head_head_shell_marker", "other_raw_alongside_shell",
                          "migrated_non_eye"):
            with self.subTest(condition=condition):
                candidate = self.exact([[0, 9]] if condition == "blocked_eye" else [])
                ledger = candidate["self_intersection"]
                if condition == "uncertified_eye":
                    ledger["resting_pairs_present"] = [[0, 9]]
                elif condition == "remote_shell_marker":
                    ledger["eyeball_shell_pairs"] = [[2, 3]]
                elif condition == "head_head_shell_marker":
                    ledger["eyeball_shell_pairs"] = [[0, 6]]
                elif condition == "migrated_non_eye":
                    ledger["migrated_intrinsic_pairs"] = [[2, 3]]
                else:
                    ledger["eyeball_shell_pairs"] = [[0, 9]]
                    if condition == "other_raw_alongside_shell":
                        ledger["adjacent_joint_fold_pairs"] = [[2, 3]]
                _, returned, trace, _ = self.solve(start, [candidate] * 6)
                self.assertIs(returned, start)
                self.assertFalse(trace["applied"])

    def test_frozen_migrated_eye_pairs_are_allowed_and_recorded_separately(self):
        start, candidate = self.exact([[0, 1]]), self.exact([])
        ledger = candidate["self_intersection"]
        ledger["migrated_intrinsic_pairs"] = [[0, 10]]
        ledger["eyeball_shell_pairs"] = [[6, 9]]
        _, report, trace, _ = self.solve(start, [candidate] * 6)
        self.assertIs(report, candidate)
        self.assertTrue(trace["applied"])
        self.assertEqual(trace["allowed_new_migrated_intrinsic_eye_pair_count"], 1)
        self.assertEqual(trace["allowed_new_migrated_intrinsic_eye_pairs"], [[0, 10]])
        self.assertEqual(trace["allowed_new_eyeball_shell_pairs"], [[6, 9]])

    def test_rejects_contact_support_ground_and_naturalness_regression(self):
        start = self.exact([[0, 1]])
        for regression in ("contact", "support", "ground", "naturalness", "fold"):
            with self.subTest(regression=regression):
                candidate = self.exact([])
                if regression == "contact":
                    candidate["contacts"][1]["status"] = "fail"
                elif regression == "support":
                    candidate["support"]["status"] = "uncertain"
                elif regression == "ground":
                    candidate["ground_min_mm"] = -1.
                elif regression == "naturalness":
                    candidate["naturalness"]["violations"].append("left_knee_bend")
                else:
                    candidate["self_intersection"]["adjacent_joint_fold_pairs"].append([2, 3])
                _, _, trace, _ = self.solve(start, [candidate] * 6)
                self.assertFalse(trace["applied"])

    def test_inactive_or_incomplete_ledgers_do_not_call_geometry(self):
        for start in (self.exact([]), self.exact([[1, 8]]), self.exact([[2, 3]])):
            q, report, trace, evaluate = self.solve(start, [])
            self.assertIs(q, self.q)
            self.assertIs(report, start)
            self.assertFalse(trace["applied"])
            evaluate.assert_not_called()
        incomplete = deepcopy(start)
        incomplete["self_intersection"].update(status="not_checked", new_pair_count=None)
        _, _, trace, evaluate = self.solve(incomplete, [])
        self.assertFalse(trace["applied"])
        evaluate.assert_not_called()

    def test_never_probes_a_jaw_position_above_three_degrees(self):
        start = self.exact([[0, 1]])
        self.q[22, 0] = np.deg2rad(2.6)
        done = self.exact([])
        q, _, trace, evaluate = self.solve(start, [done])
        self.assertTrue(trace["applied"])
        self.assertEqual(evaluate.call_count, 1)
        self.assertLessEqual(float(q[22, 0]), np.deg2rad(3.))
        self.q[22, 0] = np.deg2rad(3.1)
        _, _, trace, evaluate = self.solve(start, [])
        self.assertFalse(trace["applied"])
        evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
