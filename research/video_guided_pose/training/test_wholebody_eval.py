import os
import unittest
from pathlib import Path
from unittest.mock import patch

from video_guided_pose.training.wholebody_eval import _infer_policies


class InferencePolicyTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_legacy_defaults(self):
        self.assertEqual(_infer_policies(Path("old.pt"), False, "full", None, None), ("m1", "off"))

    @patch.dict(os.environ, {"AZIMUTH_PHYSICS_POLICY": "b1_v2"}, clear=True)
    def test_implicit_full_reports_remedy(self):
        with self.assertRaisesRegex(ValueError, "--output-stage baseline.*--physics-policy off"):
            _infer_policies(Path("old.pt"), False, "full", None, None)
        self.assertEqual(_infer_policies(Path("old.pt"), False, "full", None, "off"), ("m1", "off"))

    @patch.dict(os.environ, {}, clear=True)
    def test_baseline_policy_rejects_unvalidated_combinations(self):
        for pose, refine in (("raw_a", False), ("m1", True)):
            with self.subTest(pose=pose, refine=refine), self.assertRaises(ValueError):
                _infer_policies(None, refine, "baseline", pose, "b1_v2")
        self.assertEqual(_infer_policies(None, False, "baseline", "m1", "b1_v2"), ("m1", "b1_v2"))
        self.assertEqual(_infer_policies(None, False, "baseline", "raw_a", "off"), ("raw_a", "off"))
