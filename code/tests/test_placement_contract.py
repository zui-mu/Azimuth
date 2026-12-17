"""R1-C input isolation, reproducibility and finite objective contracts."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "research")]
from azimuth.body import BodyModel
from furniture_placement import FurnitureAsset, JointLimits, verify
from furniture_placement import generator as gen, thresholds as th, evaluate as ev
from furniture_placement.__main__ import main

MODEL = ROOT / "model"
TEMPLATE = MODEL / "smplx/SMPLX_NEUTRAL.npz"


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = BodyModel(TEMPLATE)
        cls.chair = FurnitureAsset.load(MODEL / "chair.json", MODEL / "chair_regions.json")
        cls.limits = JointLimits.load(MODEL / "joint_limits.json")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def generate(self, name="sit_seat", **kw):
        return gen.run(th.spec_by_id(name), self.body, self.chair, self.limits,
                       budget=gen.Budget(steps=1, seed=2027), **kw)

    def test_isolated_cli(self):
        for path in ("chair.json", "chair_regions.json", "joint_limits.json"):
            shutil.copyfile(MODEL / path, self.root / path)
        (self.root / "smplx").mkdir()
        shutil.copyfile(TEMPLATE, self.root / "smplx" / TEMPLATE.name)
        def invoke(tag):
            folder = self.root / tag
            main(["--assets", str(self.root), "--report", str(folder), "--seeds", "2027", "--steps", "1"])
            return ev.load_registry(folder / "registry.json")
        with patch("azimuth.body.load_pose", side_effect=AssertionError), patch.object(
                gen.Seeds, "load", side_effect=AssertionError):
            first = invoke("absent")
            (self.root / "seated_pose.npz").write_bytes(b"invalid unused fixture")
            again = invoke("unrelated")
        self.assertEqual(len(first["records"]), 4)
        for r, s in zip(first["records"], again["records"], strict=True):
            self.assertEqual(len(r["input_asset_hashes"]), 4)
            self.assertEqual(r["seed"], 2027)
            for budget in (r["budget"], r["actual_budget"], r["trace"]["budget"]):
                self.assertEqual(budget["seed"], 2027)
            self.assertEqual(r["sampling_seed"], 2026)
            for k in ("final_pose_sha256", "final_translation_sha256", "final_mesh_sha256",
                      "verifier_report", "initial_pose_sha256", "initial_translation_sha256"):
                self.assertEqual(r[k], s[k])
            self.assertTrue(r["accepted"] or r["reasons"])
        self.assertEqual(ev.summarize(first)["runs"], 4)

    def test_blocked_reference_reader(self):
        with patch("azimuth.body.load_pose", side_effect=AssertionError):
            self.assertEqual(self.generate().trace["initialization_mode"], "geometry_only")

    def test_reference_required(self):
        with self.assertRaises(ValueError):
            self.generate(mode="reference_seed_diagnostic")

    def test_no_reference_in_geometry(self):
        with self.assertRaises(ValueError):
            self.generate(seeds=gen.Seeds.load(MODEL / "seated_pose.npz"), mode="geometry_only")

    def test_reference_provenance(self):
        r = self.generate(seeds=gen.Seeds.load(MODEL / "seated_pose.npz"),
                          mode="reference_seed_diagnostic")
        self.assertEqual(len(r.trace["initialization_source"]["sha256"]), 64)
        self.assertFalse(r.trace["independent"])

    def test_unknown_class(self):
        with self.assertRaises(KeyError):
            gen.seed_for("unknown", gen.Seeds.load(MODEL / "seated_pose.npz"))

    def test_local_rng(self):
        state = torch.random.get_rng_state().clone()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        np_state = np.random.get_state()
        self.generate()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(deterministic, torch.are_deterministic_algorithms_enabled())
        self.assertEqual(warn, torch.is_deterministic_algorithms_warn_only_enabled())
        np.testing.assert_equal(np_state, np.random.get_state())

    def test_fixed_local_sampling(self):
        a, b, c = [gen.region_samples(self.body, 16, sampling_seed=n) for n in (1, 1, 2)]
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertTrue(any(not torch.equal(a[k], c[k]) for k in a))

    def test_round_trip(self):
        plan = ev.Plan(steps=3, seeds=(2027,), sampling_seed=35, pose_lr=.003)
        path = self.root / "plan.json"
        plan.save(path)
        self.assertEqual(ev.Plan.load(path), plan)

    def test_invalid_plan(self):
        path = self.root / "plan.json"
        for field, bad in (("class_ids", []), ("thresholds_version", "bad"), ("schema", "bad"),
                           ("holdout_specs", []), ("mode", "bad"), ("steps", -1)):
            with self.subTest(field=field):
                ev.Plan().save(path)
                data = json.loads(path.read_bytes())
                data[field] = bad
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    ev.Plan.load(path)

    def test_legacy_is_diagnostic_only(self):
        with self.assertRaises(ValueError):
            ev.Plan(objective="legacy")

    def cost(self, name, points, samples):
        v = torch.tensor(points, dtype=torch.float64, requires_grad=True)
        value = gen.finite_interaction(th.spec_by_id(name), v, self.chair, samples)
        value.backward()
        return float(value.detach()), v.grad

    def seat(self, p):
        return self.cost("sit_seat", [[0, 0, .002], p], {"left_thigh": [0], "right_thigh": [1]})

    def test_valid(self):
        self.assertEqual(self.seat([.23, 0, .002])[0], 0)

    def test_side_outside_has_gradient(self):
        loss, grad = self.seat([.232, 0, .002])
        self.assertGreater(loss, 0)
        self.assertGreater(grad[1, 0], 0)

    def test_bottom_has_gradient(self):
        loss, grad = self.seat([0, 0, -.030])
        self.assertGreater(loss, 0)
        self.assertLess(grad[1, 2], 0)

    def test_bilateral(self):
        self.assertGreater(self.seat([0, 0, .08])[0], 0)

    def test_missing_part(self):
        with self.assertRaises(ValueError):
            self.cost("sit_seat", [[0, 0, .002]], {"left_thigh": [0], "right_thigh": []})

    def test_any_and_forbidden(self):
        ids = {"left_hand": [0], "right_hand": [1], "left_thigh": [2], "right_thigh": [3]}
        points = [[0, -.17, .416], [1, 1, 1], [0, 0, .08], [0, 0, .08]]
        self.assertEqual(self.cost("touch_back", points, ids)[0], 0)
        for index in (2, 3):
            bad = points.copy()
            bad[index] = [0, 0, .005]
            self.assertGreater(self.cost("touch_back", bad, ids)[0], 0)

    def test_back_front_only(self):
        ids = {"torso": [0], "left_thigh": [1], "right_thigh": [2]}
        points = [[0, -.17, .416], [0, 0, .002], [0, 0, .002]]
        self.assertGreater(self.cost("lean_back", points, ids)[0], 0)
        points[0] = [0, -.153, .3]
        self.assertEqual(self.cost("lean_back", points, ids)[0], 0)

    def test_two_proximity_gates(self):
        for x, ok in ((.25, True), (-.25, True), (.2302, False), (.23, False), (.235, False)):
            with self.subTest(x=x):
                value, _ = self.cost("stand_beside", [[x, 0, .03]], {"torso": [0]})
                self.assertEqual(value == 0, ok)

    def test_both_verdict_branches(self):
        from furniture_placement.verifier import Verdict
        for ok in (True, False):
            v = Verdict(ok, () if ok else ("fixture",), {"verdict": "pass" if ok else "reject"})
            with patch.object(gen, "verify", return_value=v) as check:
                out = self.generate()
            self.assertEqual(check.call_count, 1 if ok else 2)
            self.assertEqual(out.accepted, ok)
            self.assertEqual(out.trace["accepted_at_initialization"], ok)
            self.assertEqual(out.trace["actual_steps"], 0 if ok else 1)
