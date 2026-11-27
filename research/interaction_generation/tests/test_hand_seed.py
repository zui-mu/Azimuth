"""Analytic hand seeds against original finite CAD."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch

from interaction_generation.body import ShapeBodyModel
from interaction_generation.geometry import OriginalMesh
from interaction_generation.hand_seed import dress_hands, elbow_direction_receipt, solve_two_bone


class TwoBoneTests(unittest.TestCase):
    def test_clamps_all_targets_to_reachable_shell_and_preserves_lengths(self):
        shoulder = np.array([.18, -.4, 1.2])
        a, b = .33, .24
        for offset, distance in (([.0, .4, .1], np.hypot(.4, .1)),
                                 ([.0, 1., .0], a + b), ([0., .005, 0.], a - b)):
            target = shoulder + offset
            elbow, wrist = solve_two_bone(shoulder, target, a, b, [1., 0., 0.])
            self.assertAlmostEqual(np.linalg.norm(elbow - shoulder), a, places=7)
            self.assertAlmostEqual(np.linalg.norm(wrist - elbow), b, places=7)
            self.assertAlmostEqual(np.linalg.norm(wrist - shoulder), distance, places=5)
            if np.isclose(np.linalg.norm(offset), distance):
                np.testing.assert_allclose(wrist, target, atol=1e-8)


def surface():
    v = np.array([[-.36, .27, 1.02], [.34, .27, 1.02],
                  [.34, .63, 1.02], [-.36, .63, 1.02]])
    return OriginalMesh(v, [[0, 1, 2], [0, 2, 3]], {"reachable": [0, 1]})


class HandSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ.get("AZIMUTH_SMPLX_PATH", "model/smplx/SMPLX_NEUTRAL.npz"))
        if not path.is_file():
            raise unittest.SkipTest("AZIMUTH_SMPLX_PATH was not supplied.")
        torch.set_num_threads(1)
        cls.model = ShapeBodyModel(path, np.zeros(10, dtype=np.float32))

    def test_posed_spine_and_single_palm_uses_only_sparse_skinning(self):
        q = np.zeros((55, 3), dtype=np.float32)
        q[0, 1] = np.deg2rad(9.)
        q[[3, 6], 0] = np.deg2rad([9., 8.])
        t = np.array([.016, 1.31, -.026], dtype=np.float32)
        before, before_t = q.copy(), t.copy()
        samples = [4869, 4734, 4868, 4629, 4689, 4661, 4620, 4664, 4666, 5394, 5391, 4692]
        contacts = [{"body_part": "left_palm", "surface": "reachable", "role": "support",
                     "samples": samples}]
        mesh = surface()
        sparse_sizes = []

        def guard(module, args, kwargs):
            if kwargs.get("mesh", True):
                ids = kwargs["vertex_indices"]
                sparse_sizes.append(len(ids))
                self.assertLess(len(ids), 1250)

        with self.model.register_forward_pre_hook(guard, with_kwargs=True):
            seeded = dress_hands(self.model, mesh, contacts, (), q, t)
        self.assertTrue(sparse_sizes)
        self.assertEqual(seeded.dtype, np.float32)
        np.testing.assert_array_equal(q, before)
        np.testing.assert_array_equal(t, before_t)
        frozen = sorted(set(range(55)) - {16, 18, 20, *range(25, 40)})
        np.testing.assert_array_equal(seeded[frozen], before[frozen])
        with torch.inference_mode():
            v, j = self.model(torch.from_numpy(seeded), torch.from_numpy(t),
                              vertex_indices=torch.tensor(samples))
        distances = mesh.nearest(v.numpy(), "reachable").distance_m
        self.assertGreaterEqual(int((distances <= .010).sum()), 3)
        self.assertGreaterEqual(float(v[:, 2].min()), 1.02 - .0001)
        self.assertGreater(float(j[20, 1]), .20)

    def test_clearance_does_not_redress_a_free_hand(self):
        q = np.zeros((55, 3), dtype=np.float32)
        q[16] = [.05, .1, -.8]
        result = dress_hands(self.model, surface(),
                             [{"body_part": "left_palm", "surface": "reachable", "role": "clearance"}],
                             (), q, np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(result, q)

    def test_bilateral_variant_has_more_left_elbow_flexion(self):
        q = np.zeros((55, 3), dtype=np.float32)
        q[[3, 6], 0] = np.deg2rad([9., 8.])
        t = np.array([0., 1.30, -.01], dtype=np.float32)
        contacts = [{"body_part": f"{side}_palm", "role": "support", "region_id": "reachable"}
                    for side in ("left", "right")]
        result = dress_hands(self.model, surface(), contacts, (), q, t, variant=1)
        with torch.inference_mode():
            _, j = self.model(torch.from_numpy(result), torch.from_numpy(t), mesh=False)
        upper = j[[18, 19]] - j[[16, 17]]
        lower = j[[20, 21]] - j[[18, 19]]
        cosine = (upper * lower).sum(1) / (upper.norm(dim=1) * lower.norm(dim=1))
        self.assertLess(float(cosine[0]), float(cosine[1]) - .02)

    def test_support_keeps_wrists_near_tracks_and_elbows_down_in_turned_torso_frame(self):
        q = np.zeros((55, 3), dtype=np.float32)
        yaw = np.deg2rad(11.)
        q[0, 1] = yaw
        t = np.array([0., 1.30, -.02], dtype=np.float32)
        contacts = [{"body_part": f"{side}_palm", "role": "support", "surface": "reachable"}
                    for side in ("left", "right")]
        result = dress_hands(self.model, surface(), contacts, (), q, t)
        with torch.inference_mode():
            _, joints = self.model(torch.from_numpy(result), torch.from_numpy(t), mesh=False)
        joints = joints.numpy()
        forward = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.])
        upper = joints[18:20] - joints[16:18]
        wrist_offset = joints[20:22] - joints[16:18]
        np.testing.assert_array_less(np.abs(wrist_offset @ right), np.full(2, .13))
        np.testing.assert_array_less(np.abs(upper @ right) / np.linalg.norm(upper, axis=1), np.full(2, .55))
        np.testing.assert_array_less(upper @ forward, wrist_offset @ forward - .04)
        np.testing.assert_array_less(upper[:, 2], np.full(2, -.06))
        for side in elbow_direction_receipt(self.model, result, t).values():
            self.assertGreater(side["swivel_backward"], .25)
            self.assertGreater(side["swivel_down"], .05)
            self.assertGreaterEqual(side["elbow_flex_deg"], 15. - .001)
            self.assertLessEqual(side["elbow_flex_deg"], 110. + .001)

    def test_paired_image_forearms_can_reverse_flexion_bias(self):
        q = np.zeros((55, 3), dtype=np.float32)
        q[[3, 6], 0] = np.deg2rad([9., 8.])
        t = np.array([0., 1.30, -.01], dtype=np.float32)
        contacts = [{"body_part": f"{side}_palm", "role": "support", "surface": "reachable"}
                    for side in ("left", "right")]
        observations = [
            {"segment": "left_forearm", "view_id": "side", "direction_xy": [0., 1.], "visibility": "visible"},
            {"segment": "right_forearm", "view_id": "side", "direction_xy": [1., 0.], "visibility": "visible"},
        ]
        result = dress_hands(self.model, surface(), contacts, observations, q, t)
        direction = elbow_direction_receipt(self.model, result, t)
        self.assertLess(direction["left"]["elbow_flex_deg"], direction["right"]["elbow_flex_deg"])

    def test_observations_need_axes_and_mapped_forearm_changes_seed(self):
        q = np.zeros((55, 3), dtype=np.float32)
        q[[3, 6], 0] = np.deg2rad([9., 8.])
        t = np.array([0., 1.30, -.01], dtype=np.float32)
        mesh = surface()
        contacts = [{"body_part": "left_palm", "role": "support", "surface": "reachable"}]
        rows = [{"segment": "left_forearm", "view_id": "side", "direction_xy": [1., 0.],
                 "visibility": "visible"}]
        baseline = dress_hands(self.model, mesh, contacts, (), q, t)
        np.testing.assert_array_equal(dress_hands(self.model, mesh, contacts, rows, q, t), baseline)
        mapped = {"pose_observations": rows, "view_axes": [[0., 1., 0.], [0., 0., -1.]]}
        result = dress_hands(self.model, mesh, contacts, mapped, q, t)
        self.assertGreater(float(np.linalg.norm(result[18] - baseline[18])), .03)


if __name__ == "__main__":
    unittest.main()
