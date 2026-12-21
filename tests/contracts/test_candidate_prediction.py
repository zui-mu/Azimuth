"""R5-A synthetic controls. No real checkpoint, capture or label required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from azimuth.adapters.assets import AssetResolver
from azimuth.pipeline.candidate_replay import REGISTRY, ROOT, load_candidate, registry
from azimuth.pipeline.expanded_selection import load_model
from azimuth.pipeline.prediction import (
    checked_json, identity, record, reload_prediction, snapshot, write_once,
)
from azimuth.pipeline.run_lock import sha256_file
from azimuth.verification.policies import aggregate
from experiments.candidate_batch import summarize
from experiments.score_candidates import bind_reference, errors


class Prediction(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("AGENTS.md", "SPEC.md", "architecture.md"):
            (self.root / name).touch()
        (self.root / "src").mkdir()
        (self.root / ".git").mkdir()
        self.patch = patch("azimuth.pipeline.prediction.resolve_project_context",
                           side_effect=self.context)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.dest = self.root / "outputs/local_audit/test_run/predictions"
        self.dest.mkdir(parents=True)
        self.task = dict(run_id="test_run", task_id="t1", case_id="a", candidate_id="source",
                         style="plain", input_identity={"camera": "c1"}, source={"rev": 1},
                         configuration={"solver": "frozen"}, assets={"chair": "a", "body": "b"})
        self.path = self.dest / "t1"

    @staticmethod
    def context(root):
        from azimuth.adapters.assets import resolve_project_context
        return resolve_project_context(root, source_root=root, asset_root=root)

    @staticmethod
    def infer():
        q, t = np.zeros((55, 3)), np.zeros(3)
        initial = snapshot(q, t)
        q[1] = .125
        t[2] = .5
        return initial, snapshot(q, t), dict(method="image_geometry_fit", joint_drift_mm=1.,
                                              image_error_px_before=1., image_error_px_after=2.,
                                              image_observations=2)

    def save(self):
        return record(self.root, self.dest, self.task, self.infer)

    def test_roundtrip_isolated_and_score_reference_change(self):
        seal = self.save()
        before = {p.name: sha256_file(p) for p in self.path.iterdir()}
        with patch("torch.load", side_effect=AssertionError), patch(
                "azimuth.reconstruction.full_body_net.FullBodyNet.forward", side_effect=AssertionError):
            stages, _ = reload_prediction(self.root, self.dest, self.task, seal)
            a, b = stages["initial"], stages["final"]
            self.assertFalse(a.pose.any() or a.translation.any())
            self.assertEqual(b.pose[1, 0], .125)
            self.assertEqual(b.translation[2], .5)
            with self.assertRaises(ValueError):
                a.pose[0] = 1
            import torch
            joints = torch.zeros(55, 3)
            self.assertNotEqual(errors(joints, joints, a.pose, b.pose)["abs22_mm"],
                                errors(joints, joints + 1, a.pose, b.pose)["abs22_mm"])
        self.assertEqual(before, {p.name: sha256_file(p) for p in self.path.iterdir()})
        with self.assertRaises(FileExistsError):
            self.save()

    def test_mixed_bindings(self):
        seal = self.save()
        for key, value in (("candidate_id", "control"), ("case_id", "b"), ("input_identity", {"camera": "c2"}),
                           ("assets", {"chair": "x", "body": "b"}), ("assets", {"chair": "a", "body": "y"})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reload_prediction(self.root, self.dest, dict(self.task, **{key: value}), seal)
        with self.assertRaises(ValueError):
            bind_reference(self.root, self.task, dict(prediction_id=identity(self.task),
                           historical=dict(id="other", style="plain")))

    def test_changed_missing_partial_and_schema(self):
        seal = self.save()
        receipt = self.path / "receipt.json"
        doc = checked_json(receipt, seal["receipt_sha256"])
        initial = self.path / "initial.npz"
        initial.write_bytes((self.path / "final.npz").read_bytes())
        with self.assertRaises(ValueError):
            reload_prediction(self.root, self.dest, self.task, seal)
        initial.unlink()
        with self.assertRaises(FileNotFoundError):
            reload_prediction(self.root, self.dest, self.task, seal)
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            reload_prediction(self.root, self.dest, self.task, seal)
        seal["receipt_sha256"] = write_once(receipt, dict(doc, schema_version="future"))
        with self.assertRaisesRegex(ValueError, "mismatched"):
            reload_prediction(self.root, self.dest, self.task, seal)

    def test_execution_failure_denominator_and_output_boundary(self):
        with self.assertRaises(ValueError):
            record(self.root, self.root, self.task, self.infer)
        with self.assertRaises(ValueError):
            record(self.root, self.dest, dict(self.task, task_id="../escape"), self.infer)
        def missing():
            raise FileNotFoundError("weights")
        seal = record(self.root, self.dest, self.task, missing)
        with self.assertRaises(ValueError):
            reload_prediction(self.root, self.dest, self.task, seal)
        self.assertEqual(summarize(["t1", "t2"], {"t1": seal}),
                         dict(total=2, success=0, failed=1, missing=["t2"]))
        for ids in ([], ["dup", "dup"]):
            with self.assertRaises(ValueError):
                summarize(ids, {})
        self.assertEqual(aggregate(["PASS", "NOT_CHECKED"]), "NOT_CHECKED")
        with self.assertRaises(ValueError):
            snapshot(np.full((55, 3), np.nan), np.zeros(3))
        with self.assertRaises(KeyError):
            record(self.root, self.dest, {}, missing)


class Boundaries(unittest.TestCase):
    def test_policies_do_not_cross(self):
        root = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT
        assets = AssetResolver.from_registry_file(REGISTRY, project_root=root, source_root=ROOT, asset_root=root)
        for name in ("control", "source"):
            with self.assertRaises(ValueError):
                load_model(name, assets)
        with self.assertRaises(ValueError):
            load_candidate(assets, "control")
        with self.assertRaisesRegex(ValueError, "Access denied"):
            assets.resolve_role("research_control_weights")
        with self.assertRaisesRegex(ValueError, "Access denied"):
            registry(root).resolve_role("expanded_outcome")

    def test_wrong_weights_rejected_before_deserialization(self):
        fake = SimpleNamespace(access_policy="candidate_replay")
        item = SimpleNamespace(path=Path(__file__), ref=SimpleNamespace(version="v1"))
        item.require_content_verified = lambda: item
        fake.resolve = fake.resolve_role = lambda *args, **kwargs: item
        with patch("torch.load", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "checkpoint"):
            load_candidate(fake, "source")
