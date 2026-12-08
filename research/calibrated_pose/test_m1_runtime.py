"""Contracts for the M1 online solver and its rollback path."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import calibrated_pose.m1_runtime as runtime
from calibrated_pose.m1_runtime import (
    DEFAULT_POLICY, ENV_POLICY, POLICIES, jsonable, load_calibrator, resolve_policy,
)


class PolicyRoutingTests(unittest.TestCase):
    def test_explicit_argument_wins(self):
        self.assertEqual(resolve_policy("raw_a"), "raw_a")
        self.assertEqual(resolve_policy("m1"), "m1")

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_policy("bogus")

    def test_geometry_only_defaults_to_raw_a_regardless_of_module_default(self):
        # Even if the module default is m1, a geometry-only caller gets raw_a.
        with mock.patch.object(runtime, "DEFAULT_POLICY", "m1"):
            self.assertEqual(resolve_policy(None, contour=False), "raw_a")

    def test_geometry_only_ignores_environment(self):
        with mock.patch.dict(os.environ, {ENV_POLICY: "m1"}):
            self.assertEqual(resolve_policy(None, contour=False), "raw_a")

    def test_explicit_m1_without_contour_is_an_error(self):
        with self.assertRaises(ValueError):
            resolve_policy("m1", contour=False)

    def test_contour_stage_defaults_follow_module_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_POLICY, None)
            with mock.patch.object(runtime, "DEFAULT_POLICY", "m1"):
                self.assertEqual(resolve_policy(None, contour=True), "m1")

    def test_environment_applies_in_contour_stage(self):
        with mock.patch.dict(os.environ, {ENV_POLICY: "raw_a"}):
            with mock.patch.object(runtime, "DEFAULT_POLICY", "m1"):
                self.assertEqual(resolve_policy(None, contour=True), "raw_a")

    def test_bad_environment_value_is_rejected(self):
        with mock.patch.dict(os.environ, {ENV_POLICY: "nope"}):
            with self.assertRaises(ValueError):
                resolve_policy(None, contour=True)

    def test_policies_are_declared(self):
        self.assertEqual(set(POLICIES), {"raw_a", "m1"})
        self.assertEqual(DEFAULT_POLICY, "m1")


class CalibratorLoadingTests(unittest.TestCase):
    def test_staged_asset_matches_expected_hash(self):
        digest = hashlib.sha256(runtime.ASSET.read_bytes()).hexdigest()
        self.assertEqual(digest, runtime.EXPECTED_WEIGHTS_SHA)
        state, reported = load_calibrator()
        self.assertEqual(reported, runtime.EXPECTED_WEIGHTS_SHA)
        self.assertEqual(sum(v.numel() for v in state.values()), 963)

    def test_hash_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "weights.pt"
            fake.write_bytes(b"not the real checkpoint")
            with self.assertRaises(ValueError) as caught:
                load_calibrator(fake, expected_sha=runtime.EXPECTED_WEIGHTS_SHA)
            self.assertIn("hash mismatch", str(caught.exception))

    def test_missing_asset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "absent.pt"
            with self.assertRaises(FileNotFoundError):
                load_calibrator(missing)

    def test_wrong_expected_hash_is_rejected(self):
        with self.assertRaises(ValueError):
            load_calibrator(runtime.ASSET, expected_sha="0" * 64)


class ReceiptTests(unittest.TestCase):
    def test_jsonable_converts_numpy(self):
        payload = {"iou_r0": np.float32(0.5), "pose": {"raw_a": [np.zeros(3), np.ones(3)]},
                   "nested": {"k": np.arange(3)}}
        out = jsonable(payload)
        self.assertEqual(out["iou_r0"], 0.5)
        self.assertEqual(out["pose"]["raw_a"][0], [0.0, 0.0, 0.0])
        self.assertEqual(out["nested"]["k"], [0, 1, 2])

    def test_required_receipt_fields_are_documented(self):
        required = {"policy", "selected_branch", "iou_r0", "iou_calib",
                    "fallback_reason", "weights_sha256"}
        # The solver builds exactly these keys; assert the constant list stays in sync.
        source = Path(runtime.__file__).read_text(encoding="utf-8")
        for field in required:
            self.assertIn(f'"{field}"', source)


class PackagingTests(unittest.TestCase):
    """solve() must hand downstream code the same dtypes the pipeline uses."""

    class _StrictBody:
        """Mimics BodyModel: rejects float64, returns float32 tensors."""

        def __call__(self, pose, transl):
            import torch
            if pose.dtype != torch.float32 or transl.dtype != torch.float32:
                raise RuntimeError("addmv input tensors must have the same dtype")
            count = pose.shape[0]
            return torch.zeros((count, 3), dtype=torch.float32), \
                torch.zeros((count, 3), dtype=torch.float32)

    def test_package_returns_float32_and_survives_forward(self):
        from calibrated_pose.m1_runtime import _package
        q = np.zeros((55, 3), dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        out = _package(self._StrictBody(), "raw_a", q, t, {"x": 1})
        self.assertEqual(out["q"].dtype, np.float32)
        self.assertEqual(out["t"].dtype, np.float32)
        self.assertEqual(out["vertices"].shape, (55, 3))

    def test_package_preserves_values(self):
        from calibrated_pose.m1_runtime import _package
        q = np.full((55, 3), 0.25, dtype=np.float32)
        t = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        out = _package(self._StrictBody(), "raw_a", q.astype(np.float64),
                       t.astype(np.float64), {})
        np.testing.assert_array_equal(out["q"], q)
        np.testing.assert_array_equal(out["t"], t)


if __name__ == "__main__":
    unittest.main()
