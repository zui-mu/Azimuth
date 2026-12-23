"""Course-8.2 Contact Gate training contracts, authorization, candidate validation and consumption."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

from azimuth.core.assets import asset_path, configure_asset_root
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.mirror_frame import SagittalFrame
from azimuth.prediction.unified._core.mirror_gate import (
    GATE_PROTOCOL, GATE_CANDIDATE_SCHEMA, GATE_EXPECTED_UPSTREAM, MirrorGateInference,
    _state_digest, validate_gate_checkpoint,
)
from training.datasets.contact_gate_dataset import DATA_PATH, read, tensors, train_anchors, validate
from training.datasets.gate_feature_builder import compare_gate_data
from training.losses.contact_gate_loss import contact_gate_loss
from training.models.contact_gate import DistanceGate, FEATURES, ORDER
from training.train_classifier import (
    _data_identity,
    CONFIG_PATH, TRAIN_ENV, _candidate_payload, fit_real_training, load_and_validate_config,
    training_loop,
)


def _metrics():
    return {
        "active_confusion": {
            "rail": {"rail": 16, "thigh": 0, "free": 0},
            "thigh": {"rail": 0, "thigh": 16, "free": 0},
            "free": {"rail": 1, "thigh": 0, "free": 15},
        },
        "active_correct": 47, "active_total": 48, "inactive_total": 48, "groups": 48,
        "active_accuracy": 47/48, "active_accuracy_percent": 4700/48, "gates_passed": True,
        "features": list(FEATURES), "state_order": list(ORDER),
        "inactive_false": 0,
        "inactive_false_activation": 0,
        "passed": True,
        "recall": {"rail": 1.0, "thigh": 1.0, "free": 0.9375},
    }


def _base_net():
    data = read()
    x, y, active = tensors(data["new_train"])
    anchors, margins = train_anchors(x, y, active)
    torch.manual_seed(91423)
    return DistanceGate(anchors, margins), data


def _payload(role, steps, *, passed=False, short_passed=False, nonzero=False):
    net, data = _base_net()
    if nonzero:
        with torch.no_grad():
            net.confidence.weight.copy_(torch.linspace(-0.5, 0.8, 8).reshape(2, 4))
            net.confidence.bias.copy_(torch.tensor([0.45, -0.35]))
            net.scale.copy_(torch.tensor([-1.1, 0.9]))
    generator = torch.Generator().manual_seed(91434)
    return _candidate_payload(
        net, steps=steps, seed=91423, candidate_role=role, passed=passed,
        validation_metrics=_metrics(), data_identity=_data_identity(data),
        optimizer_state={}, augmentation_state=generator.get_state(),
        config_sha256=CONFIG_PATH.stat().st_size and __import__("hashlib").sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        protocol_sha256=GATE_PROTOCOL, short_passed=short_passed)


class Course82GateContracts(unittest.TestCase):
    def setUp(self):
        configure_asset_root(None)

    def test_config_consumes_short_steps_and_gates(self):
        data = read()
        config, meta, fields = load_and_validate_config(data)
        self.assertEqual(config["short_steps"], 12)
        self.assertEqual(config["train_steps"], 240)
        self.assertEqual(config["gates"]["minimum_recall_per_class_of_16"], 15)
        self.assertEqual(config["gates"]["inactive_false_activation_max_of_48"], 0)
        self.assertIn("short_steps", fields["consumed_fields"])
        self.assertIn("gates", fields["consumed_fields"])
        self.assertIn("torch_threads", fields["metadata_only_fields"])
        self.assertEqual(meta["sha256"], __import__("hashlib").sha256(CONFIG_PATH.read_bytes()).hexdigest())

    def test_fixture_validation_rejects_duplicate_missing_and_nonfinite(self):
        data = read()
        validate(data)
        bad = deepcopy(data)
        bad["new_train"][1]["side"] = "left"
        with self.assertRaises(ValueError):
            validate(bad)
        bad = deepcopy(data)
        bad["new_train"].pop(1)
        with self.assertRaises(ValueError):
            validate(bad)
        bad = deepcopy(data)
        bad["new_train"][0]["features"][1] = float("nan")
        with self.assertRaises(ValueError):
            validate(bad)
        bad = deepcopy(data)
        bad["new_train"][0]["features"][4] = 0.5
        with self.assertRaises(ValueError):
            validate(bad)
        bad = deepcopy(data)
        bad["new_validation"][0]["family"] = bad["new_train"][0]["family"]
        with self.assertRaises(ValueError):
            validate(bad)

    def test_feature_contract_comparison_is_zero_diff_for_fixture_copy(self):
        data = read()
        result = compare_gate_data(data, deepcopy(data), tolerance=1e-6)
        self.assertTrue(result["passed"])
        self.assertEqual(result["max_abs_error"], 0.0)
        self.assertEqual(result["total_side_rows"], 288)

    def test_direct_training_requires_authorization_and_output(self):
        data = read()
        config, _, _ = load_and_validate_config(data)
        old = os.environ.pop(TRAIN_ENV, None)
        try:
            with self.assertRaises(PermissionError):
                training_loop(config, data["new_train"], intercept_only=False)
            with self.assertRaises(PermissionError):
                fit_real_training(output_path=COURSE_ROOT / "results" / "should-not-exist.pt")
            os.environ[TRAIN_ENV] = "1"
            with self.assertRaises(ValueError):
                fit_real_training(output_path=None)
        finally:
            if old is None:
                os.environ.pop(TRAIN_ENV, None)
            else:
                os.environ[TRAIN_ENV] = old

    def test_cli_fit_refuses_without_authorization(self):
        env = {key: value for key, value in os.environ.items() if key != TRAIN_ENV}
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "training.train_classifier", "--fit"],
            cwd=COURSE_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        self.assertEqual(completed.returncode, 2)
        self.assertIn(TRAIN_ENV, completed.stdout)

    def test_candidate_roles_acceptance_and_forward_consumption(self):
        g0 = _payload("initial_diagnostic", 0, passed=False)
        net0, meta0 = validate_gate_checkpoint(g0)
        self.assertEqual(meta0["kind"], "course82_initial_diagnostic_candidate")
        self.assertTrue(meta0["is_diagnostic"])
        with self.assertRaises(ValueError):
            validate_gate_checkpoint(g0, require_accepted=True)

        short = _payload("short_diagnostic", 12, passed=False, short_passed=True, nonzero=True)
        net_short, meta_short = validate_gate_checkpoint(short)
        self.assertFalse(meta_short["is_formal_accepted"])
        with self.assertRaises(ValueError):
            validate_gate_checkpoint(short, require_accepted=True)
        formal = _payload("formal_accepted", 240, passed=True, short_passed=False, nonzero=True)
        net_formal, meta_formal = validate_gate_checkpoint(formal, require_accepted=True)
        self.assertTrue(meta_formal["is_formal_accepted"])
        self.assertEqual(meta_formal["steps"], 240)

        data = read()
        x, _, _ = tensors(data["new_validation"])
        with torch.inference_mode():
            p0 = net0(x).softmax(-1)
            p_short = net_short(x).softmax(-1)
            p_formal = net_formal(x).softmax(-1)
        self.assertGreater(float((p0 - p_short).abs().max()), 1e-5)
        self.assertGreater(float((p0 - p_formal).abs().max()), 1e-5)
        self.assertNotEqual(meta0["model_state_sha256"], meta_formal["model_state_sha256"])

    def test_candidate_validation_rejects_all_negative_controls(self):
        base = _payload("formal_accepted", 240, passed=True, nonzero=True)
        validate_gate_checkpoint(base, require_accepted=True)

        def rejected(mutator):
            bad = deepcopy(base)
            mutator(bad)
            with self.assertRaises(ValueError):
                validate_gate_checkpoint(bad)

        rejected(lambda p: p.update(schema="not_gate_v1"))
        rejected(lambda p: p.update(protocol_sha256="b" * 64))
        rejected(lambda p: p.update(data_identity={}))
        for bad_value in (True, 16.0, "16", 17, -1):
            rejected(lambda p: p["validation_metrics"]["active_confusion"]["rail"].update(rail=bad_value))
        rejected(lambda p: p["validation_metrics"]["active_confusion"]["free"].pop("rail"))
        rejected(lambda p: p["validation_metrics"].update(active_total=47))
        rejected(lambda p: p["validation_metrics"].update(active_accuracy=1.0))
        rejected(lambda p: p["validation_metrics"].update(inactive_false=False))
        rejected(lambda p: p["validation_metrics"]["recall"].update(free=1.0))
        rejected(lambda p: p.update(state_order=["free", "rail", "thigh"]))
        rejected(lambda p: p.update(features=list(reversed(FEATURES))))
        def shape(p):
            p["model_state"]["scale"] = torch.zeros(1)
            p["model_state_sha256"] = _state_digest(p["model_state"])
        rejected(shape)
        def nonfinite(p):
            p["model_state"]["confidence.bias"][0] = float("nan")
            p["model_state_sha256"] = _state_digest(p["model_state"])
        rejected(nonfinite)
        def inf(p):
            p["model_state"]["confidence.weight"][0, 0] = float("inf")
            p["model_state_sha256"] = _state_digest(p["model_state"])
        rejected(inf)
        def margin(p):
            p["model_state"]["margins_m"] = torch.zeros(2)
            p["margins_m"] = [0.0, 0.0]
            p["model_state_sha256"] = _state_digest(p["model_state"])
        rejected(margin)
        rejected(lambda p: p["model_state"].pop("anchors_m"))
        rejected(lambda p: p.update(model_state_sha256="f" * 64))
        rejected(lambda p: p["upstream_identity"].update(
            regression_checkpoint_sha256="0" * 64))
        rejected(lambda p: p.update(steps=12))
        rejected(lambda p: p.update(passed=False))
        rejected(lambda p: p.update(candidate_role="formal_not_eligible"))
        bad_short = _payload("short_diagnostic", 240, passed=False, short_passed=True)
        with self.assertRaises(ValueError):
            validate_gate_checkpoint(bad_short)
        bad_initial = _payload("initial_diagnostic", 1, passed=False)
        with self.assertRaises(ValueError):
            validate_gate_checkpoint(bad_initial)
        bad_short_pass = _payload("short_diagnostic", 12, passed=True, short_passed=True)
        with self.assertRaises(ValueError):
            validate_gate_checkpoint(bad_short_pass)

    def test_inference_consumes_candidate_logits_and_features(self):
        body = BodyModel(asset_path("smplx_neutral"))
        regions = json.loads(asset_path("unified.palm_regions").read_text(encoding="utf-8-sig"))
        furniture = json.loads((COURSE_ROOT / "examples/furniture/armchair_high/furniture.json")
                               .read_text(encoding="utf-8-sig"))
        q = torch.zeros(55, 3)
        t = torch.zeros(3)
        vertices, _ = body(q, t)
        evidence = {
            "hand_xyz_m": torch.tensor([
                [[-0.252, 0.0, 0.289], [-0.252, -0.05, 0.289], [-0.252, 0.0, 0.289], [-0.252, 0.05, 0.289]],
                [[0.252, 0.0, 0.289], [0.252, -0.05, 0.289], [0.252, 0.0, 0.289], [0.252, 0.05, 0.289]],
            ]),
            "hand_valid": torch.ones(2, 4, dtype=torch.bool),
            "hand_confidence": torch.full((2, 4), 0.8),
            "palm_normal": torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            "palm_normal_valid": torch.tensor([True, True]),
        }
        frame = SagittalFrame(torch.eye(3)[None])
        candidate = _payload("short_diagnostic", 12, passed=False, short_passed=True, nonzero=True)
        official = MirrorGateInference(body, regions, asset_path("unified.gate_240"))
        trained = MirrorGateInference(body, regions, candidate, require_accepted=False)
        out_official = official.predict(evidence, vertices, furniture, frame, torch.zeros(3))
        out_candidate = trained.predict(evidence, vertices, furniture, frame, torch.zeros(3))
        self.assertEqual(trained.checkpoint_identity["kind"], "course82_short_diagnostic_candidate")
        self.assertEqual(official.checkpoint_identity["kind"], "legacy_formal")
        self.assertGreater(
            max(abs(a - b) for a, b in zip(out_official["sides"]["left"]["logits"],
                                           out_candidate["sides"]["left"]["logits"])), 1e-8)
        self.assertIn("boundaries_m", out_candidate["sides"]["left"])
        self.assertIn("temperature", out_candidate["sides"]["left"])
        self.assertEqual(len(out_candidate["sides"]["left"]["features"]), 6)

    def test_loss_records_active_and_inactive_terms(self):
        net, data = _base_net()
        x, y, active = tensors(data["new_train"])
        logits = net(x)
        loss, parts = contact_gate_loss(logits, y, active, smoothing=0.04, inactive_weight=0.25)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertAlmostEqual(parts["total_loss"], parts["active_loss"] + 0.25 * parts["inactive_loss"], places=7)


if __name__ == "__main__":
    unittest.main()
