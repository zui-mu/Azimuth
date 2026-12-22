"""Course-2 training extraction checks: zero updates, shared networks, Contact Gate 47/48."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))


def run_module(name, *args):
    completed = subprocess.run(
        [sys.executable, "-B", "-m", name, *args], cwd=COURSE_ROOT,
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    return json.loads(completed.stdout[completed.stdout.index("{"):])


class Course2TrainingContracts(unittest.TestCase):
    def test_contact_gate_development_confusion_matrix(self):
        result = run_module("training.train_classifier", "--evaluate")
        self.assertEqual(result["active_confusion"], {
            "rail": {"rail": 16, "thigh": 0, "free": 0},
            "thigh": {"rail": 0, "thigh": 16, "free": 0},
            "free": {"rail": 1, "thigh": 0, "free": 15},
        })
        self.assertEqual(result["active_correct"], 47)
        self.assertEqual(result["active_total"], 48)
        self.assertEqual(result["inactive_false_activation"], 0)
        self.assertEqual(result["groups"], 48)
        self.assertEqual(result["optimizer_steps"], 0)

    def test_contact_gate_zero_update_dry_run(self):
        result = run_module("training.train_classifier", "--dry-run")
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["updated"])
        self.assertTrue(result["parameters_unchanged"])
        self.assertEqual(result["intercepted_update_calls"], 240)
        self.assertEqual(result["real_optimizer_steps"], 0)
        self.assertTrue(result["existing_checkpoints_unchanged"])
        self.assertTrue(result["in_memory_serialize_restore"]["state_tensors_equal"])
        self.assertTrue(result["checkpoint_structure_match"])
        self.assertGreater(result["gradient_norm"], 0.)
        self.assertTrue(all(v["finite"] for v in result["gradients"].values()))
        self.assertEqual(result["checkpoint_parameter_count"], 12)

    def test_local_correction_zero_update_dry_run(self):
        result = run_module("training.train_local", "--dry-run")
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["updated"])
        self.assertTrue(result["parameters_unchanged"])
        self.assertTrue(result["parameter_state_unchanged"])
        self.assertGreater(result["gradient_norm"], 0.)
        self.assertTrue(all(v["finite"] for v in result["gradients"].values()))
        self.assertTrue(result["shared_model_class"].startswith("azimuth.prediction.unified"))

    def test_pose_regression_zero_update_dry_run(self):
        result = run_module("training.train_regression", "--dry-run")
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["updated"])
        self.assertTrue(result["parameters_unchanged"])
        self.assertTrue(result["parameter_state_unchanged"])
        self.assertEqual(result["frozen_parameters_with_grad"], [])
        self.assertGreater(result["gradient_norm"], 0.)
        self.assertTrue(result["shared_model_class"].startswith("azimuth.prediction.unified"))
        self.assertEqual(result["trainable_components"], ["regressors", "states"])

    def test_target_decoder_zero_update_dry_run(self):
        result = run_module("training.train_decoder", "--dry-run")
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["updated"])
        self.assertTrue(result["parameters_unchanged"])
        self.assertTrue(result["parameter_state_unchanged"])
        self.assertGreater(result["gradient_norm"], 0.)
        self.assertTrue(all(v["finite"] for v in result["gradients"].values()))
        self.assertTrue(result["shared_model_class"].startswith("azimuth.prediction.unified"))
        self.assertEqual(result["frozen_backbone"], "regress900.pt")

    def test_inference_does_not_import_training(self):
        for path in (COURSE_ROOT / "src").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("from training", text)
            self.assertNotIn("import training", text)


if __name__ == "__main__":
    unittest.main()
