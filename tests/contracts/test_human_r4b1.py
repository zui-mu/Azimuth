import hashlib
import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_T = None
_G = {}


def setUpModule():
    global _T, _G
    _T = importlib.import_module("tests.contracts.test_human_r4b")
    _T.setUpModule()
    _G = dict(_T._G)
    from azimuth.adapters import blender_human
    _G["blender_human"] = blender_human


def tearDownModule():
    if _T is not None:
        _T.tearDownModule()


class HumanIndexAndFinitenessR4B1Tests(unittest.TestCase):
    def test_vertex_indices_reject_negative_bool_float_out_of_range_wrong_shape(self):
        G = _G
        model = G["human_body"].BodyModel(G["template_path"], expected_sha256=G["template_sha"])
        pose = torch.zeros((55, 3), dtype=torch.float32)
        transl = torch.zeros(3, dtype=torch.float32)
        for bad in (
            torch.tensor([-1]), torch.tensor([10475]), torch.tensor([True]), torch.tensor([0.0]),
            torch.tensor([[0, 1]]), torch.tensor(0), [-1], [10475], [0.0], [True], [0, 10475],
        ):
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                model(pose, transl, vertex_indices=bad)
        legal = torch.tensor([10, 5, 10, 10474], dtype=torch.long)
        v, _ = model(pose, transl, vertex_indices=legal)
        full, _ = model(pose, transl)
        self.assertEqual(tuple(v.shape), (4, 3))
        self.assertTrue(torch.equal(v, full[legal]))
        empty_v, _ = model(pose, transl, vertex_indices=torch.tensor([], dtype=torch.long))
        self.assertEqual(tuple(empty_v.shape), (0, 3))

    def test_parent_indices_and_kintree_full_structure_reject(self):
        G = _G
        sk = G["skeleton"]
        model = G["model"]
        valid = list(sk.SKELETON_PARENT_INDICES)
        self.assertEqual(sk.validate_parent_indices(valid), tuple(valid))
        for idx in (0, 1, 10):
            for bad_value in (0.5, False, True, "0", None):
                bad = list(valid)
                bad[idx] = bad_value
                with self.assertRaises(ValueError, msg=f"{idx} {bad_value!r}"):
                    sk.validate_parent_indices(bad)
                with self.assertRaises(ValueError, msg=f"sk {idx} {bad_value!r}"):
                    sk.Skeleton(parents=tuple(bad))
        with self.assertRaises(ValueError):
            sk.validate_parent_indices([0] * 53)
        with self.assertRaises(ValueError):
            sk.validate_parent_indices([1] + valid[1:])
        # full kintree_table validation in template loader
        base = Path(tempfile.mkdtemp(prefix="az_r4b1_kt_"))
        try:
            raw = dict(np.load(G["template_path"], allow_pickle=False))
            good = raw["kintree_table"].copy()
            self.assertEqual(int(good[0, 0]), 4294967295)
            self.assertTrue(np.array_equal(good[1], np.arange(55)))
            variants = []
            bad = good.copy(); bad[0, 0] = 0; variants.append(bad)          # invalid root sentinel
            bad = good.copy(); bad[1, 3] = bad[1, 2]; variants.append(bad)  # duplicate child id
            bad = good.copy(); bad[1, 4], bad[1, 5] = bad[1, 5], bad[1, 4]; variants.append(bad)  # order
            bad = good.copy(); bad[0, 5] = 5; variants.append(bad)          # self parent
            bad = good.copy(); bad[0, 4] = 9; variants.append(bad)          # parent after child
            bad = good.astype(np.float64); variants.append(bad)             # float kintree
            bad = good.astype(np.uint32); bad[0, 0] = np.iinfo(np.uint32).max; # valid unsigned sentinel should pass
            doc = {**raw, "kintree_table": bad}; path = base/"unsigned_ok.npz"; np.savez_compressed(path, **doc)
            model.load_template(path)
            for i, kt in enumerate(variants):
                doc = {**raw, "kintree_table": kt}; path = base/f"bad_{i}.npz"; np.savez_compressed(path, **doc)
                with self.assertRaises(ValueError, msg=f"variant {i}"):
                    model.load_template(path)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_nonfinite_pose_translation_and_batch_rejected(self):
        G = _G
        model = G["human_body"].BodyModel(G["template_path"], expected_sha256=G["template_sha"])
        pose = torch.zeros((55, 3), dtype=torch.float32)
        transl = torch.zeros(3, dtype=torch.float32)
        for bad_t in (torch.tensor([float("nan"), 0.0, 0.0]), torch.tensor([float("inf"), 0.0, 0.0]), torch.tensor([0.0, -float("inf"), 0.0])):
            with self.assertRaises(ValueError):
                model(pose, bad_t)
            with self.assertRaises(ValueError):
                model.forward_batch(pose[None], bad_t[None])
        bad_pose = pose.clone(); bad_pose[5, 1] = float("nan")
        with self.assertRaises(ValueError):
            model(bad_pose, transl)
        with self.assertRaises(ValueError):
            model.forward_batch(bad_pose[None], transl[None])
        with self.assertRaises(ValueError):
            model(pose, torch.tensor([0.0, 0.0], dtype=torch.float32))
        with self.assertRaises(ValueError):
            model.forward_batch(pose[None], torch.zeros((1, 2)))
        with self.assertRaises(ValueError):
            model(torch.zeros((55, 3), dtype=torch.int64), transl)
        ok_pose = pose.clone().requires_grad_(True)
        ok_t = transl.clone().requires_grad_(True)
        v, j = model(ok_pose, ok_t)
        (v.sum() + j.sum()).backward()
        self.assertTrue(torch.isfinite(ok_pose.grad).all() and torch.isfinite(ok_t.grad).all())

    def test_pose_serialization_require_fields_has_explicit_behavior(self):
        G = _G
        ser = G["serialization"]
        base = Path(tempfile.mkdtemp(prefix="az_r4b1_ser_"))
        try:
            pose = np.zeros((55, 3), dtype=np.float32); transl = np.zeros(3, dtype=np.float32)
            path = base/"pose.npz"; ser.save_pose_archive(path, pose, transl)
            with self.assertRaises(ValueError):
                ser.load_pose_archive(path, require_fields="yes")
            raw = dict(np.load(path, allow_pickle=False))
            partial = {k: v for k, v in raw.items() if k != "betas"}
            bad = base/"missing.npz"; np.savez(bad, **partial)
            with self.assertRaises(ValueError):
                ser.load_pose_archive(bad, require_fields=True)
            relaxed = ser.load_pose_archive(bad, require_fields=False)
            self.assertTrue(np.array_equal(relaxed.pose, pose))
            self.assertIn("betas", relaxed.metadata["missing_fields"])
        finally:
            shutil.rmtree(base, ignore_errors=True)


class BlenderIdentityR4B1Tests(unittest.TestCase):
    def _manifest(self):
        G = _G
        return {
            "schema_version": "1.0", "asset_type": "bound_blend", "uniform_scale": 1.0,
            "joint_order": list(G["skeleton"].JOINT_NAMES),
            "binding": {"sha256": "a" * 64, "parents": [None, *G["skeleton"].SKELETON_PARENT_NAMES],
                        "vertices": 10475, "triangles": 20908},
        }

    def test_empty_or_missing_assets_and_empty_binding_rejected(self):
        G = _G
        bh = G["blender_human"]
        self.assertFalse(bh.binding_matches({}, {}))
        self.assertFalse(bh.binding_matches(self._manifest()["binding"], {}))
        self.assertFalse(bh.binding_matches({}, self._manifest()["binding"]))
        base = Path(tempfile.mkdtemp(prefix="az_r4b1_manifest_"))
        try:
            for name, doc in (
                ("no_assets", self._manifest()),
                ("empty_assets", {**self._manifest(), "assets": {}}),
                ("template_only", {**self._manifest(), "assets": {"template": {"filename": "x.npz", "sha256": "b" * 64, "format": "npz"}}}),
                ("empty_binding", {**self._manifest(), "binding": {}}),
                ("bad_binding_sha", {**self._manifest(), "binding": {**self._manifest()["binding"], "sha256": "not-a-sha"}}),
            ):
                p = base/f"{name}.json"; p.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(bh.BlenderHumanError, msg=name):
                    bh.verify_manifest_assets(p)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_export_rejects_wrong_template_hash_before_side_effects(self):
        G = _G
        bh = G["blender_human"]
        base = Path(tempfile.mkdtemp(prefix="az_r4b1_export_"))
        try:
            source = base/"source.blend"; source.write_bytes(b"not opened because prevalidation must reject")
            outdir = base/"new_output"
            pose = np.zeros((55, 3), dtype=np.float32); transl = np.zeros(3, dtype=np.float32)
            binding = self._manifest()["binding"]
            with self.assertRaises(bh.BlenderHumanError):
                bh.export_posed_body("E:/does-not-exist/blender.exe", source, G["template_path"], pose, transl, outdir,
                                     expected_binding=binding, expected_sha256="0" * 64)
            self.assertFalse(outdir.exists())
            # missing binding/hash must also fail before outdir creation
            with self.assertRaises(bh.BlenderHumanError):
                bh.export_posed_body("E:/does-not-exist/blender.exe", source, G["template_path"], pose, transl, outdir,
                                     expected_binding={}, expected_sha256=G["template_sha"])
            self.assertFalse(outdir.exists())
            # existing target must be rejected without overwrite
            outdir.mkdir(); target = outdir/"posed_body.blend"; target.write_bytes(b"historical")
            with self.assertRaises(bh.BlenderHumanError):
                bh.export_posed_body("E:/does-not-exist/blender.exe", source, G["template_path"], pose, transl, outdir,
                                     expected_binding=binding, expected_sha256=G["template_sha"])
            self.assertEqual(target.read_bytes(), b"historical")
            self.assertFalse((outdir/"build_pose_request.json").exists())
            self.assertFalse((outdir/"native_rotations.npz").exists())
        finally:
            shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
