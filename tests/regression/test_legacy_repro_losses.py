"""R3-D migrated historical experiment symbol tests (no historical imports)."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from experiments.legacy_repro.support_vertical_study.vertical_loss import HEIGHT_SCALE_M, support_height_loss
from experiments.legacy_repro.foot_gradient_study.gradient_components import LEGS, SplitLower, lifted_leg_only
from experiments.legacy_repro.support_margin_study.margin_components import margin_loss, planted_loss

ROOT = Path(__file__).resolve().parents[2]


class SupportHeightLossMigratedTest(unittest.TestCase):
    def test_fixed_heel_and_forefoot_get_vertical_correction_on_both_sides(self):
        moving_right = torch.tensor([False, True])
        reference = torch.zeros(2, 4, 3)
        reference[..., 2] = -0.4
        prediction = reference.clone()
        prediction[0, 2:, 2] += torch.tensor([-.005, .010])
        prediction[1, :2, 2] += torch.tensor([.010, -.005])
        prediction.requires_grad_()

        loss = support_height_loss(prediction, reference, moving_right)
        torch.testing.assert_close(loss, torch.tensor(.1))
        loss.backward()

        gradient = torch.zeros_like(prediction)
        gradient[0, 2:, 2] = torch.tensor([-4., 8.])
        gradient[1, :2, 2] = torch.tensor([8., -4.])
        torch.testing.assert_close(prediction.grad, gradient)

    def test_horizontal_drift_and_motion_of_changing_foot_give_zero_loss(self):
        torch.manual_seed(20261216)
        reference = torch.rand(1, 4, 3)
        prediction = reference.clone()
        prediction[..., :2] += .10
        prediction[0, 2:, 2] += .08
        prediction.requires_grad_()

        loss = support_height_loss(prediction, reference, torch.tensor([True]))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))

    def test_rejects_wrong_pad_shape_or_moving_side_count(self):
        points = torch.zeros(2, 4, 3)
        with self.assertRaises(ValueError):
            support_height_loss(points[:, :3], points[:, :3], torch.tensor([True, False]))
        with self.assertRaises(ValueError):
            support_height_loss(points, points, torch.tensor([True]))


class GradientRouteMigratedTest(unittest.TestCase):
    def test_split_head_preserves_initial_predictions(self):
        torch.manual_seed(20261216)
        indices = torch.tensor([0, 3, 6, 12, 15, 21, 24, 30, 33, 66])
        old = nn.Linear(135, len(indices))
        features = torch.randn(3, 135)
        head = SplitLower(old, indices)
        torch.testing.assert_close(head(features), old(features), rtol=0., atol=0.)
        self.assertTrue(all(not p.requires_grad for p in old.parameters()))
        self.assertEqual([group.out_features for group in head.adapters], [4, 4, 2])

    def test_forward_stays_equal_and_backward_keeps_only_lifted_leg(self):
        torch.manual_seed(20261216)
        q = torch.randn(3, 55, 3, requires_grad=True)
        t = torch.randn(3, 3, requires_grad=True)
        masked_q, masked_t = lifted_leg_only(q, t, torch.tensor([1, -1, 0]))
        torch.testing.assert_close(q, masked_q, rtol=0., atol=0.)
        torch.testing.assert_close(t, masked_t, rtol=0., atol=0.)
        (masked_q.sum() + masked_t.sum()).backward()
        expected = torch.zeros_like(q)
        expected[0, [1, 4, 7, 10]] = 1.
        expected[1, [2, 5, 8, 11]] = 1.
        torch.testing.assert_close(q.grad, expected, rtol=0., atol=0.)
        self.assertIsNone(t.grad)


class MarginMigratedTest(unittest.TestCase):
    def test_gradient_corrects_low_and_high_with_zero_inside(self):
        gaps = torch.tensor([-.005, .005, .002], requires_grad=True)
        margin_loss(gaps).sum().backward()
        self.assertLess(gaps.grad[0], 0)
        self.assertGreater(gaps.grad[1], 0)
        self.assertEqual(gaps.grad[2], 0)

    def test_raised_feet_excluded_without_suppressing_both_planted(self):
        gaps = torch.full((3, 2), -.005, requires_grad=True)
        planted_loss(gaps, torch.tensor([1, -1, 0])).backward()
        self.assertEqual(gaps.grad[0, 0], 0)
        self.assertEqual(gaps.grad[1, 1], 0)
        self.assertEqual(int((gaps.grad < 0).sum()), 4)


class LegacyReproBoundaryTests(unittest.TestCase):
    def test_constants_and_additional_exception_boundaries(self):
        self.assertEqual(HEIGHT_SCALE_M, 0.025)
        self.assertEqual(LEGS, ((1, 4, 7, 10), (2, 5, 8, 11)))
        points = torch.zeros(1, 4, 3)
        with self.assertRaises(ValueError):
            support_height_loss(torch.zeros(0, 4, 3), torch.zeros(0, 4, 3), torch.zeros(0, dtype=torch.bool))
        with self.assertRaises(ValueError):
            support_height_loss(points, torch.zeros(1, 4, 2), torch.tensor([True]))
        with self.assertRaises(ValueError):
            support_height_loss(points, points, torch.tensor([1.0]))
        gaps = torch.tensor([0.0008, 0.004, 0.002], requires_grad=True)
        self.assertTrue(torch.equal(margin_loss(gaps), torch.zeros(3)))
        loss_all = planted_loss(torch.full((2, 2), -0.005), torch.tensor([0, 0]))
        self.assertGreater(loss_all.item(), 0.0)

    def test_migrated_sources_have_no_historical_or_io_dependencies(self):
        package = ROOT / "experiments/legacy_repro"
        for path in sorted(package.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("E:" + "/Coding", text)
            self.assertNotIn("C:" + "\\" + "Users", text)
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], {"torch", "experiments"}, f"{path}: {alias.name}")
                        self.assertNotIn(alias.name, {"sys", "os", "pathlib", "importlib", "subprocess"})
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        self.assertIn(node.module.split(".")[0], {"torch", "experiments"}, f"{path}: {node.module}")
                    if node.level == 0 and node.module in {"sys", "os", "pathlib", "importlib", "subprocess"}:
                        self.fail(f"{path}: forbidden module import {node.module}")
                elif isinstance(node, ast.Call):
                    fname = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                    self.assertNotIn(fname, {"open", "exec", "__import__", "load_state_dict", "load"}, f"{path}: forbidden call {fname}")

    def test_package_imports_cleanly_in_isolated_cwd_without_historical_modules(self):
        env = os.environ.copy()
        for key in ("PYTHONPATH", "AZIMUTH_ASSET_ROOT"):
            env.pop(key, None)
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONUTF8"] = "1"
        code = (
            "import json,sys;"
            "import experiments.legacy_repro as p;"
            "bad=[m for m in sys.modules if m.split('.')[0] in ('outputs','research','code','training')];"
            "print(json.dumps({'bad':bad,'symbols':sorted(p.__all__),'file':p.__file__}))"
        )
        with tempfile.TemporaryDirectory(prefix="az_r3d_import_") as td:
            proc = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=td, env=env,
                                  capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(data["bad"], [])
        self.assertEqual(sorted(data["symbols"]), sorted(["support_height_loss", "SplitLower", "lifted_leg_only", "margin_loss", "planted_loss"]))
        self.assertTrue(Path(data["file"]).resolve().is_relative_to(ROOT / "experiments/legacy_repro"))


if __name__ == "__main__":
    unittest.main()
