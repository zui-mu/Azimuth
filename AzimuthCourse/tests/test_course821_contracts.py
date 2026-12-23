"""Course package guards outside the parent repository's source graph."""
import ast
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from azimuth.core.assets import asset_path, configure_asset_root
from azimuth.prediction.unified._core import local_calibration, mirror_gate, upper_model
from training.models import contact_gate, local_correction, pose_regression
from training import train_classifier as gate
import torch


class CourseBoundary(unittest.TestCase):
    def test_shared_definitions(self):
        self.assertIs(local_correction.ResidualModel, local_calibration.ResidualModel)
        self.assertIs(contact_gate.DistanceGate, mirror_gate.DistanceGate)
        self.assertIs(pose_regression.TrainableUpperPose.forward, upper_model.UpperPose.forward)

    def test_imports_and_inputs(self):
        for path in [ROOT / "main.py", *(ROOT / "src").rglob("*.py"), *(ROOT / "training").rglob("*.py")]:
            runtime = ROOT / "training" not in path.parents
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                    for name in names:
                        self.assertNotIn(name.split(".")[0], {"outputs", "training"} if runtime else {"outputs"}, path)
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertFalse(re.match(r"^[A-Za-z]:[/\\]", node.value), path)
                if runtime and isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                    self.assertNotIn(node.slice.value, ("reference_pose", "ground_truth", "target_pose", "labels"), path)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, ("load_reference", "load_ground_truth", "spec_from_file_location"), path)

    def test_fit_wiring(self):
        for name in ("train_classifier", "train_local", "train_regression", "decoder_finetune"):
            tree = ast.parse((ROOT / "training" / (name + ".py")).read_text())
            calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
            self.assertEqual(calls.count("preflight"), 1)
            self.assertEqual(calls.count("attempt"), 1)
            self.assertEqual(calls.count("update"), 1)
            self.assertNotIn("optimizer.step", calls)


class GateIntegrity(unittest.TestCase):
    def setUp(self):
        configure_asset_root(None)

    def test_legacy_is_not_a_schema(self):
        p = asset_path("unified.gate_240")
        self.assertEqual(mirror_gate.validate_gate_checkpoint(p)[1]["usage"], "legacy_formal")
        fake = torch.load(p, map_location="cpu", weights_only=True)
        fake["model"]["scale"].add_(1)
        with self.assertRaisesRegex(ValueError, "digest"):
            mirror_gate.validate_gate_checkpoint(fake)

    def test_diagnostics_require_opt_in_and_registered_digest(self):
        meta = dict(steps=12, usage="diagnostic_only", is_diagnostic=True, sha256=mirror_gate.GATE_ARTIFACTS[12])
        with self.assertRaises(ValueError):
            mirror_gate._require_registered(meta, False)
        mirror_gate._require_registered(meta, True)
        with self.assertRaises(ValueError):
            mirror_gate._require_registered(dict(meta, sha256="0" * 64), True)

    def test_short_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "short"
            folder.mkdir()
            candidate = folder / "gate.pt"
            candidate.write_bytes(b"inert test marker")
            receipt = folder / "receipt.json"
            checks = dict.fromkeys(("actual_updates", "finite_and_positive_gradients", "finite_parameters",
                                    "frozen_buffers_unchanged", "nonzero_parameter_update", "real_updates_count",
                                    "reload", "updates"), True)
            proof = dict(phase="short", status="SHORT_PASS", passed=True, steps=12, real_updates=12,
                         protocol_sha256="p", config_sha256="c", data_identity={"test": 1},
                         upstream_identity=gate._upstream_identity(), checks=checks,
                         resumed_from=None, candidate_role="short_diagnostic",
                         loss_history=[dict(step=i+1, loss=1., gradient_norm=1.) for i in range(12)],
                         checkpoint=dict(path=gate._relative_project_path(candidate), sha256=gate._file_sha(candidate)))
            for key, value in dict(phase="formal", steps=240, real_updates=True, protocol_sha256="x",
                                   config_sha256="x", data_identity={}, upstream_identity={}, checks={},
                                   checkpoint={}, loss_history=[], passed=1).items():
                with self.subTest(key=key), patch.object(torch, "load", side_effect=AssertionError):
                    receipt.write_text(json.dumps({**proof, key: value}))
                    with self.assertRaises(ValueError):
                        gate._verify_short(root, "p", "c", {"test": 1}, [], {"short_steps": 12})
