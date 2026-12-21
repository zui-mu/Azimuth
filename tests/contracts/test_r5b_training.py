"""CPU-only contract tests without historical data, optimizer updates or durable weights."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from azimuth.reconstruction.full_body_net import FullBodyNet
from scripts.check_architecture import check_training_boundary
from training.dataset import Corpus, checked_json
from training.loop import OptimizerConfig, backward, checkpoint, run
from training.losses import combine, reprojection, seat_loss
from training.sampling import Budget, batches


class TrainingTests(unittest.TestCase):
    def test_paired_streams(self):
        for old, extra in zip(batches("control"), batches("expanded"), strict=True):
            self.assertTrue(torch.equal(old.cameras, extra.cameras))
            self.assertTrue(torch.equal(old.styles, extra.styles))
            self.assertTrue((old.cameras.diff() > 0).all())
            for style in (0, 1):
                slots = torch.where(old.styles == style)[0]
                self.assertEqual(len(slots), 4)
                self.assertTrue((extra.rows[slots[:2]] >= 96).all())
                self.assertTrue(torch.equal(extra.rows[slots[2:]], old.rows[slots[2:]]))
        with self.assertRaises(ValueError):
            next(batches("blind"))

    def test_wrong_identity_and_policy(self):
        with self.assertRaises(ValueError):
            Corpus(SimpleNamespace(access_policy="runtime_inference"))
        with self.assertRaises(ValueError):
            checked_json(Path(__file__), "0" * 64)

    def test_projection_has_no_target_gradient_and_empty_is_zero(self):
        y = torch.ones(1, 2, 2, requires_grad=True)
        x = torch.zeros_like(y, requires_grad=True)
        mask = torch.tensor([[False, False]])
        self.assertEqual(reprojection(x, y, mask).item(), 0.)
        with self.assertRaises(ValueError):
            reprojection(x, y, mask.float())
        with self.assertRaises(ValueError):
            reprojection(x, y, mask[:, :1])
        reprojection(x, y, ~mask).backward()
        self.assertIsNone(y.grad)
        self.assertGreater(x.grad.norm(), 0)

    def test_seat_reference_window_and_finite_footprint(self):
        mesh = SimpleNamespace(seat_low=torch.zeros(2), seat_high=torch.ones(2),
                               seat_z=0., left_seat=torch.tensor([0]), right_seat=torch.tensor([1]))
        ref = torch.tensor([[[0., 0., .008], [2., 0., 0.]]])
        pred = torch.zeros_like(ref)
        self.assertAlmostEqual(seat_loss(mesh, pred, ref).item(), .64, places=6)
        ref[0, 0, 2] = .00801
        self.assertEqual(seat_loss(mesh, pred, ref).item(), 0.)

    def test_combination(self):
        for i, expected in enumerate([1, 1, .25, .15, .15, .25, .2, .1, .6, .8]):
            self.assertEqual(combine(*(float(i == j) for j in range(10))), expected)

    def test_detach_and_active_clip(self):
        model = torch.nn.Linear(1, 1, bias=False)
        cfg = OptimizerConfig()
        opt = cfg.build(model)
        loss = model.weight.sum() * 13
        with self.assertRaises(ValueError):
            backward(loss.detach(), model, opt, cfg)
        self.assertAlmostEqual(backward(loss, model, opt, cfg).item(), 13)
        self.assertAlmostEqual(model.weight.grad.norm().item(), 5., places=5)

    def test_zero_update_driver(self):
        model = torch.nn.Linear(1, 1)
        def objective(*args):
            return dict(loss=model(torch.ones(1, 1)).sum(), visible=torch.ones(1))
        with (patch("training.loop.source", return_value=({}, {}, model, {}, None, None)),
              patch("training.loop.training_assets"), patch("training.loop.Corpus") as corpus,
              patch("torch.get_num_threads", return_value=4),
              patch("torch.get_num_interop_threads", return_value=1),
              patch.object(torch.optim.AdamW, "step", side_effect=AssertionError)):
            corpus.return_value.compile.return_value.batch.return_value = ()
            ((metrics, candidate),) = run(None, "expanded", objective=objective, budget=Budget(2, 2, 1))
            self.assertIsNone(candidate)
            self.assertEqual(metrics["updates"], 0)

    def test_configuration_before_data(self):
        for kwargs in (dict(steps=True, interval=1), dict(steps=200.), dict(seed=float("nan")),
                       dict(seed=2**64 - 99), dict(interval=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Budget(**kwargs)
        for kwargs in (dict(lr=float("inf")), dict(max_norm=float("nan")), dict(weight_decay=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OptimizerConfig(**kwargs)
        with (patch("torch.get_num_threads", return_value=4),
              patch("torch.get_num_interop_threads", return_value=1),
              patch("training.loop.source", side_effect=AssertionError("late check"))):
            for options in (dict(arm="unknown"), dict(arm="control", budget=None),
                            dict(arm="control", authorize_updates="yes")):
                with self.assertRaises(ValueError):
                    next(run(None, **options))

    def test_candidate_roundtrip(self):
        model = FullBodyNet(2384)
        norm = dict(fixed=torch.zeros(55, 3), mean=torch.zeros(69), scale=torch.ones(69))
        candidate = checkpoint("control", 200, model, norm)
        restored, _ = candidate.restore()
        for p, q in zip(model.parameters(), restored.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        for bad in (replace(candidate, step=400), replace(candidate, digest="wrong"),
                    replace(candidate, payload=candidate.payload[:-1]), replace(candidate, arm="expanded"),
                    replace(candidate, arm="x")):
            with self.assertRaises(ValueError):
                bad.restore()
        with self.assertRaises(ValueError):
            checkpoint("x", 200, model, norm)
        for bad in (replace(candidate, source_sha256="0" * 64),
                    replace(candidate, budget=Budget(seed=9)),
                    replace(candidate, config=OptimizerConfig(lr=.001))):
            with self.assertRaises(ValueError):
                bad.restore()

    def test_training_dependency_guard(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "training" / "bad.py"
            path.parent.mkdir()
            # Test the AST guard without creating historical scripts.
            with patch.object(Path, "rglob", return_value=[path]), patch.object(
                    Path, "read_text", return_value="from azimuth import verification\nimport experiments"):
                self.assertEqual(len(check_training_boundary(Path(temp))), 2)
