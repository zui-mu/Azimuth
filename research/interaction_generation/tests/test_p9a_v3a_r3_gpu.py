"""Admission boundaries for the frozen r3 factorial."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from interaction_generation import p9a_v3a_r3_gpu as gpu


class Admission(unittest.TestCase):
    def test_copied_protocol_or_wrong_filename_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "registered run directory"):
                gpu.check_registered_root(root / "copy" / "protocol.json", root / "original")
            with self.assertRaisesRegex(ValueError, "registered run directory"):
                gpu.check_registered_root(root / "copy.json", root)

    def test_unregistered_variant_rejected(self):
        with self.assertRaisesRegex(ValueError, "observation variant"):
            gpu.check_variant("weak_wrist_2d")
        gpu.check_variant("loo_weighted_2d")

    def test_missing_successful_B_payload_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "six complete"):
                gpu.require_complete_B(root, {}, "protocol", "admission")

    def test_success_exit_with_failed_seed_or_partial_steps_cannot_count_as_B(self):
        self.assertFalse(gpu.complete_seed({"status": "error", "steps": 50}, 50))
        self.assertFalse(gpu.complete_seed({"status": "completed", "steps": 49}, 50))
        self.assertTrue(gpu.complete_seed({"status": "completed", "steps": 50}, 50))

    def test_complete_B_artifacts_and_nonfinite_trace(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)

            def record(name):
                return {"file": name, "sha256": gpu.sha(root / name)}

            names = ("seed_keep_start.npz", "seed_keep_step0.npz", "seed_keep.npz")
            for name in names:
                gpu.save_shape_pose(root / name, np.zeros((55, 3)), np.zeros(3), np.zeros(10))
            curve = np.zeros((51, len(gpu.v2.READOUT)))
            curve[:, 0] = np.arange(51)
            curve[:, 1] = np.r_[np.ones(25), np.full(26, 2)]
            sites = np.ones((51, 4, len(gpu.v2.SITE_METRICS)))
            proxy = np.ones((51, 2, len(gpu.v2.PROXY_FIELDS)))

            def trace():
                np.savez(root / "trace.npz", seed_keep=curve, seed_keep_sites=sites, seed_keep_self=proxy,
                         columns=gpu.v2.READOUT, site_columns=gpu.v2.SITE_METRICS,
                         proxy_columns=gpu.v2.PROXY_FIELDS, proxy_regions=["test-1", "test-2"])
                return record("trace.npz")

            seal = {"start": record(names[0]), "trace": trace(),
                    "seeds": {"seed_keep": {**record(names[2]), "step0": record(names[1]),
                                            "steps": 50, "status": "completed"}}}
            gpu._require_B_artifacts(root, seal)
            curve[10, 2] = np.nan
            seal["trace"] = trace()
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                gpu._require_B_artifacts(root, seal)
