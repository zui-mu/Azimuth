import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from interaction_generation.batch_generate import _category_contacts, _original_pose, failure_bucket, start_windows


class BatchBudgetTests(unittest.TestCase):
    def test_routed_category_requires_support_specific_to_the_action(self):
        def support(part, surface):
            return {"body_part": part, "surface": surface, "role": "support"}

        standing = [support("left_sole", "ground"), support("right_sole", "ground")]
        braced = [*standing, support("left_palm", "tabletop")]
        seated = [*standing, support("pelvis", "seat")]
        elevated = [support(part, "bench_top") for part in ("left_sole", "right_sole")]
        self.assertFalse(_category_contacts("sit", standing))
        self.assertTrue(_category_contacts("sit", seated))
        self.assertFalse(_category_contacts("squat", standing))
        self.assertTrue(_category_contacts("squat", elevated))
        self.assertFalse(_category_contacts("stand_brace", [*braced, seated[-1]]))
        self.assertTrue(_category_contacts("stand_brace", braced))

    def test_counts_actual_starts_and_makes_up_early_success(self):
        windows = start_windows(96, 6)
        self.assertEqual(next(windows), (0, 6))
        for start in range(1, 96):
            self.assertEqual(windows.send(1), (start, min(6, 96 - start)))
        with self.assertRaises(StopIteration):
            windows.send(1)

    def test_an_excluded_proposal_does_not_claim_a_start(self):
        windows = start_windows(2, 6)
        self.assertEqual(next(windows), (0, 2))
        self.assertEqual(windows.send(0), (0, 2))
        self.assertEqual(windows.send(1), (1, 1))
        with self.assertRaises(ValueError):
            windows.send(2)

    def test_funnel_charges_only_one_primary_reason(self):
        row = {"reasons": ["support_equilibrium", "missing_contact:left_palm",
                           "new_body_self_intersection", "original_cad_interference"]}
        self.assertEqual(failure_bucket(row), "cad")
        self.assertEqual(failure_bucket({"reasons": row["reasons"][:2]}), "contact")
        self.assertEqual(failure_bucket({"reasons": row["reasons"][:1]}), "support")

    def test_yaw_restores_original_frame_about_nonzero_pelvis(self):
        axes = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        pivot = np.array([.07, .85, .04])
        body = SimpleNamespace(model_to_chair=torch.from_numpy(axes),
                               rest_joints=torch.from_numpy(pivot[None, :]))
        q = np.zeros((55, 3))
        q[0] = [.15, -.2, .04]
        t = np.array([.18, -.35, -.21])
        node = np.array([.12, .4, -.22])
        yaw = -15
        pose, translation = _original_pose(body, q, t, yaw)
        local = axes @ (Rotation.from_rotvec(q[0]).apply(node) + pivot + t)
        world = axes @ (Rotation.from_rotvec(pose[0]).apply(node) + pivot + translation)
        np.testing.assert_allclose(world, Rotation.from_euler("z", yaw, degrees=True).apply(local))
