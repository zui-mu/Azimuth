"""Synthetic L5 engine tests. No registered training or independent samples."""

from argparse import Namespace
from pathlib import Path
import tempfile
from time import time
import unittest

import numpy as np
import torch

from azimuth.body import BodyModel
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.contracts import check_hash
from ..dataset.l5_contract import check_partition, load_runtime
from ..dataset.test_l5 import views
from ..model.features import NODE_WIDTH, VIEW_WIDTH
from ..model.l5 import load_checkpoint
from . import l5_run, l5_score
from .l5 import BACKEND, PICK, PROMOTION


class L5RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_schedule_counts_distinct_identities_and_tracks_occurrences(self):
        cases = [f"synthetic_{i}" for i in range(13)]
        first = l5_run.batch_schedule(cases, 1701, 8, 12)
        self.assertEqual(first, l5_run.batch_schedule(cases, 1701, 8, 12))
        seen = dict.fromkeys(cases, 0)
        for batch in first:
            self.assertEqual(len({ident for ident, _ in batch}), 8)
            for ident, occurrence in batch:
                self.assertEqual(occurrence, seen[ident])
                seen[ident] += 1
        with self.assertRaises(ValueError):
            l5_run.batch_schedule(["same"] * 8, 1701, 8, 1)

    def test_selection_uses_g1_normalization_floor_and_earliest_tie(self):
        base = {"a": {"pelvis_mm": .5, "mpjpe55_mm": 10.},
                "b": {"pelvis_mm": 10., "mpjpe55_mm": 10.}}
        predicted = {"a": {"pelvis_mm": 1., "mpjpe55_mm": 5.},
                     "b": {"pelvis_mm": 5., "mpjpe55_mm": 5.}}
        score = l5_run.selection_score(base, predicted)
        self.assertEqual(score, .625)
        self.assertIsNone(l5_run.selection_score(base, {"a": predicted["a"]}))
        self.assertEqual(l5_run.select_checkpoint([{"step": 200, "score": score},
                                                   {"step": 100, "score": score},
                                                   {"step": 50, "score": None}])["step"], 100)

    def test_paired_effective_update_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / "neutral-fixture.npz"
            body = fixture_body(template)
            sample, target = fixture_sample(body)
            arms = l5_run.initialize_arms(body)
            params = arms["N1"][0].state_dict()
            self.assertTrue(all(torch.equal(tensor, arms["N2"][0].state_dict()[key])
                                for key, tensor in params.items()))
            l5_run.verify_zero(arms["N1"][0], body, sample, body(sample["q"], sample["t"]))
            invalid = dict(target, joints=target["joints"] * float("nan"))
            indices = torch.arange(1024)
            with self.assertRaisesRegex(ValueError, "non_finite_loss"):
                l5_run.paired_update(arms, body, indices,
                                     {"N1": [(sample, target)] * 8, "N2": [(sample, invalid)] * 8})
            self.assertTrue(all(not optimizer.state for _, optimizer in arms.values()))
            _, trace = l5_run.paired_update(arms, body, indices,
                                           {arm: [(sample, target)] * 8 for arm in arms})
            for arm, (model, optimizer) in arms.items():
                self.assertEqual({float(entry["step"]) for entry in optimizer.state.values()}, {1.})
                self.assertGreater(trace[arm]["gradients"]["root"], 0.)
                self.assertGreater(trace[arm]["gradients"]["local"], 0.)
                path = Path(folder) / f"{arm}.pt"
                l5_run.save_model(path, model, body, template, ["a" * 64], 1, "c" * 64, arm)
                restored, _ = load_checkpoint(path, body, template)
                for key, tensor in model.state_dict().items():
                    self.assertTrue(torch.equal(restored.state_dict()[key], tensor))
            wrong = Path(folder) / "wrong-template.npz"
            wrong.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                load_checkpoint(path, body, wrong)

    def test_split_leakage_is_rejected(self):
        first = dict(pose_id="source", source_family="shared", furniture_id="table_variant",
                     pose_fingerprint="a" * 64, split="train", seen=True)
        leaked = dict(first, pose_id="derived", pose_fingerprint="b" * 64,
                      split="validation", seen=False)
        with self.assertRaisesRegex(ValueError, "lineage"):
            check_partition([first, leaked])

    def test_fixture_run_resumes_common_count_and_seals_selected_checkpoint_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            data = FixtureData(output / "body.npz")
            control = dict(l5_run.BASE_TRAIN, maximum_updates=3, timing_updates=2)
            args = Namespace(dataset=output, protocol=output / "protocol.json",
                             selection=output / "selection-lock.json")
            common = dict(backend=BACKEND, promotion=PROMOTION, selection=PICK,
                          frozen_verifier_sha256="a" * 64, frozen_solver_sha256="b" * 64)
            write_json(args.protocol, dict(training=control, **common))
            write_json(output / "dataset.json", {"catalogue_sha256": "c" * 64})
            binding = dict(dataset_sha256=sha256(output / "dataset.json"), protocol_sha256=sha256(args.protocol),
                           catalogue_sha256="c" * 64, template_sha256=sha256(data.shared["template"]),
                           engine_sha256=sha256(Path(l5_run.__file__)),
                           score_engine_sha256=sha256(Path(l5_score.__file__)), **common)
            # Interrupt before update two, then continue with fresh models and optimizers.
            with self.assertRaises(KeyboardInterrupt):
                l5_run.run_paired(output, data, l5_run.initialize_arms(data.body),
                                  control, binding, time(), ["c" * 64])
            altered = dict(binding, dataset_sha256="d" * 64)
            with self.assertRaisesRegex(ValueError, "does not match"):
                l5_run.run_paired(output, data, l5_run.initialize_arms(data.body),
                                  control, altered, time(), ["c" * 64], resume=True)
            self.assertTrue(l5_run.run_paired(output, data, l5_run.initialize_arms(data.body),
                                             control, binding, time(), ["c" * 64], resume=True))
            training = read_json(output / "training.json")
            self.assertEqual(training["effective_updates"], {"N1": 3, "N2": 3})
            self.assertEqual(training["common_validation_steps"], [2, 3])
            self.assertFalse(training["blind_supervision_opened"])
            self.assertEqual(len((output / "steps.jsonl").read_text(encoding="utf-8").splitlines()), 3)
            selection = read_json(output / "selection-lock.json")
            self.assertEqual(selection["schema"], "azimuth-l5-selection/1")
            for arm, selected in selection["selected"].items():
                path = output / selected["path"]
                check_hash(path, selected["sha256"])
                _, loaded = load_checkpoint(path, data.body, data.shared["template"])
                self.assertEqual((loaded["arm"], loaded["step"]), (arm, selected["step"]))
            public = [dict(pose_id=ident, split="train", cad_sha256="c" * 64) for ident in data.clean]
            public.append(dict(pose_id="fixture_val", split="validation"))
            accepted, deadline = l5_score._selected(args, public, data.shared)
            self.assertEqual(set(accepted), {"N1", "N2"})
            self.assertEqual(deadline, selection["scoring_deadline_unix"])

    def test_runtime_rejects_swapped_cad_and_tampered_positions(self):
        from ..dataset.l5_contract import RUNTIME_SCHEMA, digest
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            initial, right, wrong, surfaces, template, packet, tri = [
                root / name for name in ("pose.npz", "right.obj", "wrong.obj", "surfaces.json",
                                         "template.npz", "observations.npz", "triangulation.json")]
            for path in (initial, right, wrong, surfaces, template, packet, tri):
                path.write_text(path.name, encoding="utf-8")
            cameras, rgb = views("fixture", 4), ["a" * 64] * 4
            binding = dict(cameras=cameras, rgb_sha256=rgb, cad_sha256=sha256(right))
            manifest = root / "observations.json"
            write_json(manifest, dict(schema=RUNTIME_SCHEMA, pose_id="fixture", furniture_id="table_variant",
                                      **binding, camera_sha256=digest(binding), fit_ids=[r["id"] for r in cameras],
                                      initial_sha256=sha256(initial), arrays_sha256=sha256(packet),
                                      triangulation_sha256=sha256(tri), surface_sha256=sha256(surfaces),
                                      template_sha256=sha256(template), detector_sha256="b" * 64))
            with self.assertRaisesRegex(ValueError, "Hash mismatch.*wrong.obj"):
                load_runtime(manifest, initial, wrong, surfaces, template)
            initial.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Hash mismatch.*pose.npz"):
                load_runtime(manifest, initial, right, surfaces, template)


def fixture_body(path):
    rng = np.random.default_rng(2)
    vertices = rng.normal(0, .1, (1050, 3)).astype(np.float32)
    regressor = np.eye(55, len(vertices), dtype=np.float32)
    weights = np.eye(55, dtype=np.float32)[np.arange(len(vertices)) % 55]
    np.savez(path, v_template=vertices, J_regressor=regressor, weights=weights,
             posedirs=np.zeros((len(vertices), 3, 486), np.float32),
             kintree_table=[[-1, *range(54)]], hands_meanl=np.zeros(45), hands_meanr=np.zeros(45),
             f=np.array([[0, 1, 2]], dtype=np.int64))
    return BodyModel(path)


def fixture_sample(body):
    sample = dict(q=torch.zeros(55, 3), t=torch.zeros(3), nodes=torch.zeros(22, NODE_WIDTH),
                  views=torch.zeros(4, 22, VIEW_WIDTH), valid=torch.ones(4, 22, dtype=torch.bool))
    q = sample["q"].clone()
    q[4, 0] = .12
    vertices, joints = body(q, torch.tensor([.04, .02, .03]))
    target = dict(q=q, vertices=vertices, joints=joints, root_rotation_ok=False,
                  cameras=dict(K=torch.eye(3).repeat(4, 1, 1), R=torch.eye(3).repeat(4, 1, 1),
                               t=torch.tensor([0., 0., 3.]).repeat(4, 1)),
                  visible=torch.zeros(4, 12, dtype=torch.bool), uv_px=torch.zeros(4, 12, 2),
                  local_mask=torch.ones(21, dtype=torch.bool))
    return sample, target


class FixtureData:
    """Synthetic feature/label rows for the same optimizer and selection runner."""

    def __init__(self, template):
        self.body = fixture_body(template)
        self.shared = {"template": template}
        self.sample, self.target = fixture_sample(self.body)
        self.clean = {f"fixture_{i}": (self.sample, self.target) for i in range(8)}
        self.batches = 0

    def n2_batch(self, batch, output, *, check_time):
        check_time()
        self.batches += 1
        if self.batches == 2:
            raise KeyboardInterrupt()
        return [self.clean[ident] for ident, _ in batch], []

    def validate(self, model):
        baseline = {"fixture_val": l5_run.joint_errors(
            self.body(self.sample["q"], self.sample["t"])[1].numpy(), self.target["joints"].numpy())}
        result = l5_run.predict_coarse(model, self.body, self.sample)
        predicted = {"fixture_val": l5_run.joint_errors(result[3].numpy(), self.target["joints"].numpy())}
        return l5_run.selection_score(baseline, predicted), dict(baseline=baseline, predicted=predicted)
