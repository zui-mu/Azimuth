import hashlib
import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_TMP = None
_BASE = None
_G = {}


def setUpModule():
    global _TMP, _BASE
    _BASE = importlib.import_module("tests.contracts.test_core_camera_r4a")
    _BASE.setUpModule()
    from azimuth.human import body as human_body
    from azimuth.human import landmarks, model, pose, regions, serialization, skeleton
    from azimuth.human import kinematics, skinning
    from azimuth.core.rotations import axis_angle_to_matrix, rotation_matrix_to_axis_angle
    from azimuth.core.transforms import RigidTransform
    _G.update({
        "human_body": human_body, "model": model, "skeleton": skeleton, "pose": pose,
        "serialization": serialization, "kinematics": kinematics, "skinning": skinning,
        "regions": regions, "landmarks": landmarks, "axis_angle_to_matrix": axis_angle_to_matrix,
        "rotation_matrix_to_axis_angle": rotation_matrix_to_axis_angle, "RigidTransform": RigidTransform,
    })
    _TMP = Path(tempfile.mkdtemp(prefix="az_r4b_template_"))
    data = {
        "v_template": np.zeros((10475, 3), dtype=np.float32),
        "J_regressor": np.zeros((55, 10475), dtype=np.float32),
        "weights": np.zeros((10475, 55), dtype=np.float32),
        "posedirs": np.zeros((10475, 3, 486), dtype=np.float32),
        "kintree_table": np.vstack((np.asarray([4294967295] + list(skeleton.SKELETON_PARENT_INDICES), dtype=np.int64),
                                    np.arange(55, dtype=np.int64))),
        "hands_meanl": np.zeros(45, dtype=np.float32),
        "hands_meanr": np.zeros(45, dtype=np.float32),
        "f": (np.arange(20908 * 3, dtype=np.uint32).reshape(20908, 3) % 10475),
    }
    data["weights"][:, 0] = 1.0
    data["J_regressor"][np.arange(55), np.arange(55)] = 1.0
    for j in range(55):
        data["v_template"][j] = [0.01 * j, 0.02 * j, 0.03 * j]
    for k in range(55):
        data["v_template"][k] = np.arange(3, dtype=np.float32) * 0.001 * (k + 1)
    path = _TMP / "synthetic_template.npz"
    np.savez_compressed(path, **data)
    _G["template_path"] = path
    _G["template_sha"] = _G["model"]._sha256_file(path)


def tearDownModule():
    if _TMP is not None:
        shutil.rmtree(_TMP, ignore_errors=True)
    if _BASE is not None:
        _BASE.tearDownModule()


class HumanSkeletonAndIndexTests(unittest.TestCase):
    def test_joint_names_parents_groups_and_rest_lengths(self):
        G = _G
        sk = G["skeleton"]
        self.assertEqual(len(sk.JOINT_NAMES), 55)
        self.assertEqual(len(sk.SKELETON_PARENT_INDICES), 54)
        self.assertEqual(sk.JOINT_INDEX["pelvis"], 0)
        self.assertEqual(sk.JOINT_INDEX["left_hip"], 1)
        self.assertEqual(sk.JOINT_INDEX["right_hip"], 2)
        self.assertEqual(sk.JOINT_INDEX["left_knee"], 4)
        self.assertEqual(sk.JOINT_INDEX["right_knee"], 5)
        self.assertEqual(sk.JOINT_INDEX["left_ankle"], 7)
        self.assertEqual(sk.JOINT_INDEX["right_ankle"], 8)
        self.assertEqual(sk.JOINT_INDEX["left_foot"], 10)
        self.assertEqual(sk.JOINT_INDEX["right_foot"], 11)
        self.assertEqual(sk.JOINT_INDEX["left_shoulder"], 16)
        self.assertEqual(sk.JOINT_INDEX["right_shoulder"], 17)
        self.assertEqual(sk.JOINT_INDEX["left_elbow"], 18)
        self.assertEqual(sk.JOINT_INDEX["right_elbow"], 19)
        self.assertEqual(sk.JOINT_INDEX["left_wrist"], 20)
        self.assertEqual(sk.JOINT_INDEX["right_wrist"], 21)
        skel = sk.Skeleton()
        self.assertEqual(skel.parent_names[:6], ("pelvis", "pelvis", "pelvis", "hip.L", "hip.R", "spine1"))
        self.assertEqual(skel.parent_name(0), "pelvis")
        self.assertEqual(skel.joint_group(0), "body")
        self.assertEqual(skel.joint_group(18), "body")
        self.assertEqual(skel.joint_group(25), "left_hand")
        self.assertEqual(skel.joint_group(40), "right_hand")
        rest = np.zeros((55, 3), dtype=float)
        for i in range(55):
            rest[i] = [float(i), 0.0, 0.0]
        with_lengths = sk.Skeleton(rest_joints=rest)
        lengths = with_lengths.rest_bone_lengths
        self.assertEqual(lengths.shape, (54,))
        self.assertAlmostEqual(float(lengths[0]), 1.0)
        self.assertAlmostEqual(with_lengths.rest_bone_length(2), 2.0)
        with self.assertRaises(ValueError):
            with_lengths.rest_bone_length(0)
        with self.assertRaises(ValueError):
            sk.validate_parent_indices([0] * 53)

    def test_index_domains_and_bounds_no_cross_domain_confusion(self):
        sk = _G["skeleton"]
        self.assertEqual(sk.validate_joint_index(54), 54)
        with self.assertRaises(ValueError):
            sk.validate_joint_index(55)
        with self.assertRaises(ValueError):
            sk.validate_joint_index(-1)
        with self.assertRaises(ValueError):
            sk.validate_joint_index(True)
        with self.assertRaises(ValueError):
            sk.validate_joint_index(1.0)
        self.assertEqual(sk.validate_vertex_index(10474), 10474)
        with self.assertRaises(ValueError):
            sk.validate_vertex_index(10475)
        with self.assertRaises(ValueError):
            sk.validate_vertex_index(-1)
        self.assertEqual(sk.validate_face_index(20907), 20907)
        with self.assertRaises(ValueError):
            sk.validate_face_index(20908)
        self.assertEqual(sk.validate_index_domain(54, "joint"), 54)
        with self.assertRaises(ValueError):
            sk.validate_index_domain(-1, "vertex")
        with self.assertRaises(ValueError):
            sk.validate_index_domain(1, "unknown")


class HumanTemplatePoseSerializationTests(unittest.TestCase):
    def test_template_load_validation_identity_and_mismatch(self):
        G = _G
        model = G["model"]
        data = model.load_template(G["template_path"], expected_sha256=G["template_sha"])
        self.assertEqual(data.identity.vertices, 10475)
        self.assertEqual(data.identity.faces, 20908)
        self.assertEqual(data.identity.sha256, G["template_sha"])
        self.assertEqual(data.parents, G["skeleton"].SKELETON_PARENT_INDICES)
        self.assertEqual(tuple(data.hands_mean.shape), (30, 3))
        with self.assertRaises(ValueError):
            model.load_template(G["template_path"], expected_sha256="0" * 64)
        with self.assertRaises(ValueError):
            model.load_template(G["template_path"], expected_sha256="bad")
        with self.assertRaises(ValueError):
            model.load_template(G["template_path"].with_name("missing.npz"))
        bad = _TMP_bad = G["template_path"].parent / "bad_template.npz"
        raw = dict(np.load(G["template_path"], allow_pickle=False))
        raw["weights"] = raw["weights"] * 2.0
        np.savez_compressed(bad, **raw)
        with self.assertRaises(ValueError):
            model.load_template(bad)
        raw = dict(np.load(G["template_path"], allow_pickle=False))
        raw["f"] = raw["f"].copy()
        raw["f"][0, 0] = 10475
        np.savez_compressed(bad, **raw)
        with self.assertRaises(ValueError):
            model.load_template(bad)

    def test_pose_sections_packed_codec_and_batch_shapes(self):
        G = _G
        pose_mod = G["pose"]
        rng = np.random.default_rng(20261217)
        pose = rng.normal(scale=0.2, size=(55, 3)).astype(np.float32)
        translation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        sections = pose_mod.split_sections(pose)
        self.assertEqual(set(sections), set(pose_mod.POSE_SLICES))
        merged = pose_mod.merge_sections(sections)
        self.assertTrue(np.array_equal(merged, pose))
        packed = pose_mod.pack_pose(pose, translation)
        self.assertEqual(packed.shape, (69,))
        self.assertTrue(np.array_equal(packed[:66], pose[:22].reshape(-1)))
        self.assertTrue(np.array_equal(packed[-3:], translation))
        fixed = rng.normal(scale=0.1, size=(55, 3)).astype(np.float32)
        restored, restored_t = pose_mod.unpack_pose(packed, fixed)
        self.assertEqual(restored.shape, (55, 3))
        self.assertTrue(np.array_equal(restored[:22], pose[:22]))
        self.assertTrue(np.array_equal(restored[22:], fixed[22:]))
        self.assertTrue(np.array_equal(restored_t, translation))
        with self.assertRaises(ValueError):
            pose_mod.unpack_pose(packed, None)
        with self.assertRaises(ValueError):
            pose_mod.unpack_pose(np.zeros(68, dtype=np.float32), fixed)
        with self.assertRaises(ValueError):
            pose_mod.unpack_pose(np.full((69,), np.nan, dtype=np.float32), fixed)
        torch_pose = torch.tensor(pose)
        torch_t = torch.tensor(translation)
        torch_packed = pose_mod.pack_pose(torch_pose, torch_t)
        tq, tt = pose_mod.unpack_pose(torch_packed, torch.tensor(fixed))
        self.assertTrue(torch.equal(tq[:22], torch_pose[:22]))
        self.assertTrue(torch.equal(tq[22:], torch.tensor(fixed[22:])))
        bp = pose_mod.BodyPose(pose, translation)
        p2, t2 = bp.to_arrays()
        self.assertTrue(np.array_equal(p2, pose) and np.array_equal(t2, translation))
        with self.assertRaises(ValueError):
            pose_mod.validate_pose(np.zeros((54, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            pose_mod.validate_translation([0.0, 0.0])
        batch, batch_t = pose_mod.unpack_pose(np.tile(packed, (2, 1)), fixed)
        self.assertEqual(batch.shape, (2, 55, 3))
        self.assertEqual(batch_t.shape, (2, 3))

    def test_pose_archive_fields_flags_roundtrip_and_rejections(self):
        G = _G
        ser = G["serialization"]
        base = Path(tempfile.mkdtemp(prefix="az_r4b_pose_"))
        try:
            rng = np.random.default_rng(11)
            pose = rng.normal(scale=0.1, size=(55, 3)).astype(np.float32)
            transl = np.array([0.2, 0.3, -0.4], dtype=np.float32)
            path = base / "pose.npz"
            self.assertIsNone(ser.save_pose_archive(path, pose, transl))
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z.files), set(ser.NPZ_FIELDS))
                self.assertEqual(len(z.files), 13)
                self.assertEqual(z["global_orient"].shape, (1, 3))
                self.assertEqual(z["body_pose"].shape, (1, 63))
                self.assertEqual(z["left_hand_pose"].shape, (1, 45))
                self.assertEqual(z["right_hand_pose"].shape, (1, 45))
                self.assertEqual(z["transl"].shape, (1, 3))
                self.assertEqual(z["betas"].shape, (1, 10))
                self.assertEqual(z["use_pca"].dtype, np.dtype("bool"))
                self.assertFalse(bool(z["use_pca"].item()))
                self.assertTrue(bool(z["flat_hand_mean"].item()))
                self.assertTrue(np.array_equal(z["model_to_chair"], G["human_body"].MODEL_TO_CHAIR))
            archive = ser.load_pose_archive(path)
            self.assertTrue(np.array_equal(archive.pose, pose))
            self.assertTrue(np.array_equal(archive.translation, transl))
            self.assertEqual(archive.metadata["flat_hand_mean"], True)
            self.assertEqual(archive.metadata["use_pca"], False)
            # reject missing fields, nonzero betas, PCA, flat_hand_mean=False, wrong axes, nonfinite
            raw = {k: np.asarray(v) for k, v in np.load(path, allow_pickle=False).items()}
            variants = [
                {k: v for k, v in raw.items() if k != "transl"},
                {**raw, "betas": np.ones((1, 10), dtype=np.float32)},
                {**raw, "expression": np.ones((1, 10), dtype=np.float32)},
                {**raw, "use_pca": np.array(True)},
                {**raw, "flat_hand_mean": np.array(False)},
                {**raw, "model_to_chair": np.eye(3, dtype=np.float32)},
                {**raw, "body_pose": np.full_like(raw["body_pose"], np.nan)},
            ]
            for index, doc in enumerate(variants):
                bad = base / f"bad{index}.npz"
                np.savez(bad, **doc)
                with self.assertRaises(ValueError, msg=str(index)):
                    ser.load_pose_archive(bad)
            with self.assertRaises(ValueError):
                ser.save_pose_archive(base / "bad_out.npz", np.full((55, 3), np.nan), transl)
        finally:
            shutil.rmtree(base, ignore_errors=True)


class HumanModelRegionsLandmarksTests(unittest.TestCase):
    def test_body_model_exact_loading_validation_and_forward(self):
        G = _G
        body_mod = G["human_body"]
        model = body_mod.BodyModel(G["template_path"], expected_sha256=G["template_sha"])
        self.assertEqual(model.template_sha256, G["template_sha"])
        self.assertEqual(model.faces.shape, (20908, 3))
        self.assertEqual(tuple(model.template.shape), (10475, 3))
        self.assertEqual(tuple(model.weights.shape), (10475, 55))
        self.assertEqual(tuple(model.pose_basis.shape), (10475 * 3, 486))
        self.assertEqual(tuple(model.model_to_chair.shape), (3, 3))
        self.assertEqual(set(model.state_dict()), {"template", "weights", "rest_joints", "hand_mean", "joint_offsets", "pose_basis", "model_to_chair"})
        pose = torch.zeros((55, 3), dtype=torch.float32)
        transl = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32)
        vertices, joints = model(pose, transl)
        self.assertEqual(tuple(vertices.shape), (10475, 3))
        self.assertEqual(tuple(joints.shape), (55, 3))
        self.assertTrue(torch.isfinite(vertices).all() and torch.isfinite(joints).all())
        none_vertices, joints_only = model(pose, transl, mesh=False)
        self.assertIsNone(none_vertices)
        self.assertTrue(torch.equal(joints, joints_only))
        subset_indices = torch.arange(0, 10475, 11)
        sub_vertices, _ = model(pose, transl, vertex_indices=subset_indices)
        self.assertEqual(tuple(sub_vertices.shape), (len(subset_indices), 3))
        # batch forward matches single samples
        batch_poses = pose[None].repeat(2, 1, 1)
        batch_translations = torch.stack((transl, transl))
        batch_v, batch_j = model.forward_batch(batch_poses, batch_translations)
        self.assertEqual(tuple(batch_v.shape), (2, 10475, 3))
        self.assertEqual(tuple(batch_j.shape), (2, 55, 3))
        self.assertTrue(torch.equal(batch_v[0], vertices) and torch.equal(batch_j[0], joints))
        with self.assertRaises(ValueError):
            model(torch.zeros((54, 3)), transl)
        with self.assertRaises(ValueError):
            model(pose, torch.zeros(2))
        with self.assertRaises(ValueError):
            body_mod.BodyModel(G["template_path"], expected_sha256="0" * 64)
        # gradients finite for both joints and vertices
        grad_pose = pose.clone().requires_grad_(True)
        grad_t = transl.clone().requires_grad_(True)
        v, j = model(grad_pose, grad_t, vertex_indices=subset_indices)
        (v.sum() + j.sum()).backward()
        self.assertTrue(torch.isfinite(grad_pose.grad).all() and torch.isfinite(grad_t.grad).all())

    def test_regions_registry_landmarks_and_side_convention(self):
        G = _G
        regions = G["regions"]
        template = np.array([
            [0.1, -0.5, -0.1], [-0.1, -0.5, -0.1],  # seat left/right
            [0.1, -1.3, -0.05], [-0.1, -1.3, -0.05],  # heel left/right
            [0.1, -1.3, 0.0], [-0.1, -1.3, 0.0],  # forefoot left/right
            [0.0, 0.0, 0.0], [0.0, 0.5, 0.0],  # unrelated
        ], dtype=np.float64)
        result = regions.body_regions(template)
        self.assertEqual(set(result), {"left", "right"})
        self.assertEqual(result["left"]["seat"].tolist(), [0])
        self.assertEqual(result["right"]["seat"].tolist(), [1])
        self.assertEqual(result["left"]["heel"].tolist(), [2])
        self.assertEqual(result["left"]["forefoot"].tolist(), [4])
        self.assertEqual(result["right"]["heel"].tolist(), [3])
        self.assertEqual(result["right"]["forefoot"].tolist(), [5])
        registry = regions.region_registry(template)
        self.assertEqual(registry["definition"], regions.REGION_DEFINITION)
        self.assertEqual(registry["registry_sha256"], regions.region_registry(template)["registry_sha256"])
        self.assertEqual(registry["entries"]["left_seat"]["count"], 1)
        self.assertEqual(sum(entry["count"] for entry in registry["entries"].values()), 6)
        lm = G["landmarks"]
        self.assertEqual(lm.joint_center_index("left_knee"), 4)
        self.assertEqual(lm.joint_center_index("knee.L"), 4)
        with self.assertRaises(ValueError):
            lm.joint_center_index("unknown")
        self.assertEqual(lm.LANDMARK_STATUS["hand_palm_vertex"], "pending_verification")
        with self.assertRaises(ValueError):
            lm.hand_palm_landmarks()
        constructed = lm.verified_region_landmarks(template)
        self.assertEqual(constructed["left_heel"].tolist(), [2])


if __name__ == "__main__":
    unittest.main()
