"""R4-D.2 policy, calibration, provenance and within-case reuse guards."""
from contextlib import ExitStack
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from azimuth.adapters.replay_assets import research_weight
from azimuth.perception.observations import digest
from azimuth.pipeline.reconstruct_observations import resolve_policy
from azimuth.reconstruction import calibrator, research_pose as rp
from azimuth.reconstruction.g1 import initial_pose, targets
from azimuth.reconstruction.landmarks import BODY, VERSION, mapping


def body12_fixture(**kwargs):
    points = mapping("pilot")
    return SimpleNamespace(names=BODY, source_indices=tuple(p.source_index for p in points),
                           sides=tuple(p.side for p in points), mapping_version=VERSION,
                           detector_version="DWPose/fixture", key="fixture", **kwargs)


class ReconstructionTests(unittest.TestCase):
    def test_policy(self):
        with patch.dict(os.environ, AZIMUTH_POSE_POLICY="m1"):
            self.assertEqual(resolve_policy(None, False), "raw_a")
            self.assertEqual(resolve_policy("raw_a", True), "raw_a")
            self.assertEqual(resolve_policy(None, True), "m1")
            with self.assertRaises(ValueError):
                resolve_policy("m1", False)
        with self.assertRaises(ValueError):
            resolve_policy("unknown", True)
        with self.assertRaises(ValueError):
            research_weight(None)

    def test_arbitration(self):
        self.assertEqual(rp.choose(.5, .5), ("raw_a", "iou_tie"))
        self.assertEqual(rp.choose(.5, .5+5e-7), ("raw_a", "iou_tie"))
        self.assertEqual(rp.choose(.5, .4), ("raw_a", "iou_lower"))
        self.assertEqual(rp.choose(.5, .6), ("a2_t1", None))

    def test_immutable_case_scope(self):
        memo = rp.CaseMemo(True)
        key = digest("a")
        ref = {"array": np.ones(2)}
        first = memo.get("s", key, lambda: ref)
        first["array"][0] = -5
        memo.get("s", key, self.fail)["array"][1] = 7
        np.testing.assert_array_equal(memo.get("s", key, self.fail)["array"], [1, 1])
        self.assertEqual(memo.get("s", digest("b"), lambda: 3), 3)
        self.assertEqual(memo.get("other", key, lambda: 2), 2)
        self.assertEqual(rp.CaseMemo(True).get("s", key, lambda: 4), 4)

    def test_hip_scaling(self):
        cams = [SimpleNamespace(camera_id=i, projection_matrix=lambda: np.eye(3, 4)) for i in "abc"]
        obs = SimpleNamespace(raw=body12_fixture(), cameras=cams, active=np.ones((3, 12), bool),
                              final_reliability=np.full((3, 12), .75), uv_px=np.ones((3, 12, 2)))
        rows = {k: dict(support=["a", "c"]) for k in BODY}
        for calibrated in (False, True):
            t = targets(obs, rows, calibrated=calibrated)
            self.assertEqual(len(t.weights), 24)
            hip = t.joint_indices < 3
            self.assertEqual(int(hip.sum()), 4)
            np.testing.assert_allclose(t.weights[hip].numpy(), .75 if calibrated else .09)
            np.testing.assert_allclose(t.weights[~hip].numpy(), .75)

    def test_fixed_support_uses_raw_confidence(self):
        cams = [SimpleNamespace(camera_id=i) for i in "abc"]
        original = SimpleNamespace(cameras=cams, raw=body12_fixture(raw_confidence=np.full((3, 12), .7)))
        corrected = SimpleNamespace(raw=original.raw, uv_px=np.zeros((3, 12, 2)), active=np.ones((3, 12), bool),
                                    final_reliability=np.full((3, 12), .1))
        rows = {k: dict(status="observed", support=["a", "b"], point_m=[0, 0, 1],
                        parallax_deg=80) for k in BODY}
        full = {k: dict(row, parallax_deg=1) for k, row in rows.items()}
        with patch.object(calibrator, "fixed_refit_joint") as refit:
            calibrator.guarded_triangulation(original, corrected, rows, full)
        self.assertEqual(refit.call_count, 12)
        self.assertEqual(refit.call_args.args[2], dict.fromkeys("abc", .7))
        self.assertEqual(refit.call_args.args[3], ["a", "b"])

    def test_insufficient_anchor(self):
        self.assertEqual(initial_pose(None, {}), (None, None))
        with patch.object(rp, "triangulate", return_value={"points": {}}):
            with self.assertRaisesRegex(ValueError, "G1 evidence"):
                rp.solve(SimpleNamespace(key="x", raw=body12_fixture()), None, None, None, {"template": "t"},
                         self.fail, policy="m1", reuse=True)

    def exercise(self, *, masks=True, template="t", cad="c", image="x", reuse=True):
        obs = SimpleNamespace(key=image, raw=body12_fixture())
        pose = (np.ones((55, 3), np.float32), np.zeros(3, np.float32))
        source = dict(template=template, cad=cad, surfaces="s", masks=["m"], included=[True])
        with ExitStack() as stack:
            def mock(module, name, **kw):
                return stack.enter_context(patch.object(module, name, **kw))
            mock(rp, "triangulate", return_value={"points": {}})
            mock(rp, "initial_pose", side_effect=lambda body, points:
                 (None, None) if points else pose)
            mock(rp, "targets", return_value=None)
            mock(rp, "optimize", return_value=pose)
            mock(rp, "geometry", return_value={"vertices": None})
            mock(calibrator, "runtime_features", return_value=(np.zeros((3, 12, 26), np.float32), [], {}))
            model = calibrator.SharedCalibrator()
            mock(torch, "load", return_value=model.state_dict())
            mock(calibrator, "apply_predictions", return_value=SimpleNamespace(
                uv_px=None, valid=None, final_reliability=None))
            mock(calibrator, "guarded_triangulation", return_value=({"candidate": True}, {}))
            fitter = Mock() if masks else None
            _, final, receipt, _ = rp.solve(obs, None, (), fitter, source, lambda: b"fixture",
                                             policy="m1", reuse=reuse)
        np.testing.assert_array_equal(final[0], pose[0])
        return receipt

    def test_missing_mask_and_candidate_failure(self):
        empty = self.exercise(masks=False)
        self.assertEqual((empty["fallback_reason"], empty["model_forwards"]), ("no_mask", 0))
        failed = self.exercise()
        self.assertEqual((failed["selected_branch"], failed["fallback_reason"]), ("raw_a", "candidate_failed"))

    def test_dependency_scope(self):
        def keys(**options):
            receipt = self.exercise(**options)
            self.assertEqual(sum(c["hit"] for c in receipt["calls"]), 6 if options.get("reuse", True) else 0)
            return {c["stage"]: c["key"] for c in receipt["calls"]}
        raw = keys()
        self.assertEqual(raw, keys(reuse=False))
        cad = keys(cad="different")
        self.assertEqual(raw["raw_image"], cad["raw_image"])
        self.assertNotEqual(raw["raw_contour"], cad["raw_contour"])
        body = keys(template="different")
        self.assertEqual(raw["raw_tri"], body["raw_tri"])
        self.assertNotEqual(raw["raw_image"], body["raw_image"])
        self.assertNotEqual(raw["raw_tri"], keys(image="another")["raw_tri"])
