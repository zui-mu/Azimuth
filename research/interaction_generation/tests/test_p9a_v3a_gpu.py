"""Checks for the isolated preservation and cold replay packets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from interaction_generation.p9a_v3a_gpu import preservation_config, require_open_matrix, validate_job


class FactorialRuntimeTest(unittest.TestCase):
    def test_preservation_scales_both_phases_without_mutating_cold_schedule(self):
        cold = {"optimization": {"steps": 360, "stage_switch_step": 180},
                "v2": {"schedule": {"lr_high": .01, "lr_low": .0005}}}
        kept = preservation_config(cold, {"steps": 50, "stage_switch_step": 25})
        self.assertEqual(kept["optimization"], {"steps": 50, "stage_switch_step": 25})
        self.assertEqual(cold["optimization"]["steps"], 360)
        self.assertEqual(cold["v2"], kept["v2"])

    def test_reference_pose_cannot_be_attached_to_a_cold_job(self):
        assets = {"shape_inputs_sha256": {"p6c/example": "cal", "real/example": "obs"},
                  "preservation_pose_by_case": {"p6c/example": "ref"}}
        self.assertEqual(validate_job(assets, "obs", None), "real/example")
        self.assertEqual(validate_job(assets, "cal", "ref"), "p6c/example")
        with self.assertRaisesRegex(ValueError, "not registered"):
            validate_job(assets, "obs", "ref")
        with self.assertRaisesRegex(ValueError, "not registered"):
            validate_job(assets, "cal", "other")

    def test_review_stop_receipt_blocks_more_pose_updates(self):
        with TemporaryDirectory() as directory:
            protocol = Path(directory) / "protocol.json"
            require_open_matrix(protocol)
            protocol.with_name("formal-matrix-stop.json").touch()
            with self.assertRaisesRegex(ValueError, "formal matrix has been stopped"):
                require_open_matrix(protocol)


if __name__ == "__main__":
    unittest.main()
