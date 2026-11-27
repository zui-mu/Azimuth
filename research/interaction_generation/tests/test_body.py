"""Fixed-shape SMPL-X and native pose archive contract tests."""

from io import BytesIO
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from azimuth.body import BodyModel, JOINT_COUNT, MODEL_TO_CHAIR, load_pose, save_pose
from interaction_generation.body import ShapeBodyModel, load_shape_pose, save_shape_pose


BETAS = np.array([1.5, -1, .5, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)


def native_pose():
    q = np.linspace(-.13, .21, JOINT_COUNT * 3, dtype=np.float32).reshape(JOINT_COUNT, 3)
    t = np.array([.07, -.24, .13], dtype=np.float32)
    return q, t


class ShapeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[3] / "model/smplx/SMPLX_NEUTRAL.npz"
        cls.model_path = Path(os.environ.get("AZIMUTH_SMPLX_PATH", default))
        if not cls.model_path.is_file():
            raise unittest.SkipTest("Official local SMPL-X neutral template is required (AZIMUTH_SMPLX_PATH).")
        cls.neutral = BodyModel(cls.model_path)
        cls.zero = ShapeBodyModel(cls.model_path, np.zeros(10, dtype=np.float32))
        cls.shaped = ShapeBodyModel(cls.model_path, BETAS)

    def test_zero_betas_preserve_full_mesh_and_both_joint_paths_exactly(self):
        q, t = map(torch.from_numpy, native_pose())
        v0, j0 = self.neutral(q, t)
        v, j = self.zero(q, t)
        no_mesh, joints_only = self.zero(q, t, mesh=False)
        self.assertIsNone(no_mesh)
        for expected, actual in ((v0, v), (j0, j), (j0, joints_only)):
            self.assertEqual(expected.dtype, actual.dtype)
            self.assertEqual(expected.numpy().tobytes(), actual.numpy().tobytes())
        np.testing.assert_array_equal(self.zero.faces, self.neutral.faces)

    def test_nonzero_betas_update_template_regressed_joints_and_bone_lengths(self):
        with np.load(self.model_path, allow_pickle=False) as archive:
            dirs = archive["shapedirs"][..., :10]
            expected_template = archive["v_template"] + dirs @ BETAS.astype(np.float64)
            expected_joints = archive["J_regressor"] @ expected_template
        np.testing.assert_allclose(self.shaped.template.numpy(), expected_template, rtol=0, atol=3e-7)
        np.testing.assert_allclose(self.shaped.rest_joints.numpy(), expected_joints, rtol=0, atol=3e-7)
        parents = list(self.shaped.parents)
        lengths = np.linalg.norm(expected_joints[1:] - expected_joints[parents], axis=1)
        old_lengths = self.neutral.joint_offsets.norm(dim=1).numpy()
        self.assertGreater(float(np.max(np.abs(lengths - old_lengths))), 1e-4)
        q, t = map(torch.from_numpy, native_pose())
        _, j = self.shaped(q, t, mesh=False)
        np.testing.assert_allclose((j[1:] - j[parents]).norm(dim=1).numpy(), lengths, rtol=0, atol=4e-7)

    def test_indexed_skinning_matches_full_mesh_in_requested_order(self):
        q, t = map(torch.from_numpy, native_pose())
        indices = torch.tensor([10100, 22, 5102, 22, 0, 10474])
        full, full_joints = self.shaped(q, t)
        sparse, sparse_joints = self.shaped(q, t, vertex_indices=indices)
        torch.testing.assert_close(sparse, full[indices], rtol=0, atol=3e-7)
        torch.testing.assert_close(sparse_joints, full_joints, rtol=0, atol=0)


class ShapePoseTests(unittest.TestCase):
    def test_shaped_roundtrip_preserves_native_rotations_translation_and_betas(self):
        q, t = native_pose()
        archive = BytesIO()
        save_shape_pose(archive, torch.from_numpy(q), t, BETAS.tolist())
        archive.seek(0)
        for expected, actual in zip((q, t, BETAS), load_shape_pose(archive), strict=True):
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, expected)

    def test_neutral_archives_are_compatible_in_both_directions(self):
        q, t = native_pose()
        legacy, shaped = BytesIO(), BytesIO()
        save_pose(legacy, q, t)
        legacy.seek(0)
        q_in, t_in, betas_in = load_shape_pose(legacy)
        np.testing.assert_array_equal(q_in, q)
        np.testing.assert_array_equal(t_in, t)
        np.testing.assert_array_equal(betas_in, np.zeros(10, dtype=np.float32))
        save_shape_pose(shaped, q, t, betas_in)
        self.assertEqual(legacy.getvalue(), shaped.getvalue())
        shaped.seek(0)
        q_out, t_out = load_pose(shaped)
        np.testing.assert_array_equal(q_out, q)
        np.testing.assert_array_equal(t_out, t)

    def test_rejects_invalid_betas_before_opening_the_model_and_before_save(self):
        q, t = native_pose()
        for value in (np.zeros(9), np.zeros((2, 5)), [0.] * 9 + [np.nan], [0.] * 9 + [1e80], ["1"] * 10):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "betas"):
                    ShapeBodyModel("must-not-be-opened.npz", value)
                with self.assertRaisesRegex(ValueError, "betas"):
                    save_shape_pose(BytesIO(), q, t, value)

    def test_rejects_malformed_native_pose_on_save(self):
        q, t = native_pose()
        for name, q_bad, t_bad in (
            ("pose", q.T, t), ("pose", q * np.nan, t), ("transl", q, t.reshape(3, 1)),
            ("transl", q, [0, 0, np.inf]),
        ):
            with self.subTest(field=name):
                with self.assertRaisesRegex(ValueError, name):
                    save_shape_pose(BytesIO(), q_bad, t_bad, BETAS)

    def test_rejects_malformed_or_incompatible_archive_fields(self):
        q, t = native_pose()
        valid = BytesIO()
        save_pose(valid, q, t)
        valid.seek(0)
        with np.load(valid, allow_pickle=False) as source:
            fields = dict(source)
        mutations = (
            ("betas", np.zeros((1, 9))), ("betas", np.full((1, 10), np.nan)),
            ("expression", np.ones((1, 10))), ("expression", np.zeros((1, 3))),
            ("use_pca", True), ("flat_hand_mean", False), ("flat_hand_mean", [True, True]),
            ("model_to_chair", -MODEL_TO_CHAIR), ("right_hand_pose", np.zeros((1, 42))),
            ("left_hand_pose", np.full((1, 45), np.inf)), ("transl", [1, 2, np.nan]),
        )
        for name, value in mutations:
            with self.subTest(field=name):
                data = BytesIO()
                np.savez(data, **{**fields, name: value})
                data.seek(0)
                with self.assertRaisesRegex(ValueError, name):
                    load_shape_pose(data)
        no_betas = BytesIO()
        np.savez(no_betas, **{name: value for name, value in fields.items() if name != "betas"})
        no_betas.seek(0)
        with self.assertRaisesRegex(ValueError, "betas"):
            load_shape_pose(no_betas)


if __name__ == "__main__":
    unittest.main()
