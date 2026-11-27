"""Geometric free-arm controls on both licensed SMPL-X body shapes."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch

from interaction_generation.body import ShapeBodyModel
from interaction_generation.pose_priors import relaxed_arm_pose, shoulder_metrics


class FreeArmPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("AZIMUTH_SMPLX_PATH", "model/smplx/SMPLX_NEUTRAL.npz"))
        if not path.is_file():
            raise unittest.SkipTest("Official local SMPL-X neutral template is required.")
        torch.set_num_threads(1)
        cls.bodies = [ShapeBodyModel(path, beta) for beta in (
            np.zeros(10), [1.5, -1., .5, 0., 0., 0., 0., 0., 0., 0.],
        )]

    def test_both_shapes_seed_geometric_elbows_near_18_degrees(self):
        for body in self.bodies:
            for elevated in (False, True):
                for variant in range(8):
                    with self.subTest(beta=body.betas.tolist(), elevated=elevated, variant=variant):
                        q = np.zeros((55, 3), dtype=np.float32)
                        for side in range(2):
                            relaxed_arm_pose(q, side, variant, seated=not elevated,
                                             elevated_support=elevated)
                        with torch.inference_mode():
                            _, joints = body(torch.from_numpy(q), torch.zeros(3), mesh=False)
                        metrics = shoulder_metrics(joints.numpy()[None])[0]
                        np.testing.assert_allclose(metrics["elbow_flex_deg"], [18., 18.], atol=1.)
                        self.assertLess(max(metrics["upper_arm_from_down_deg"]), 59.)
                        self.assertTrue(np.linalg.norm(q[13:15], axis=1).min() > .01)

    def test_one_free_arm_excludes_the_opposite_support_chain(self):
        rng = np.random.default_rng(17)
        q = rng.normal(scale=.07, size=(55, 3)).astype(np.float32)
        baseline = q.copy()
        relaxed_arm_pose(q, 0, 3, self.bodies[0].hand_mean.numpy(), seated=True)
        free = {13, 16, 18, 20, *range(25, 40)}
        indices = sorted(set(range(55)) - free)
        np.testing.assert_array_equal(q[indices], baseline[indices])


if __name__ == "__main__":
    unittest.main()
