"""Course-8.1 Regression training, selection, checkpoint, and inference contracts."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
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

from azimuth.core.assets import asset_path, configure_asset_root, digest
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.upper_model import (
    REGRESSION_CANDIDATE_SCHEMA, REGRESSION_EXPECTED_FROZEN, REGRESSION_EXPECTED_TOTAL,
    REGRESSION_EXPECTED_TRAINABLE, _state_digest, validate_regression_checkpoint,
)
from azimuth.prediction.unified.runtime import UnifiedV1
from training.datasets.pose_regression_dataset import (
    RegressionSampler, category, choose_indices, contact_flags, difference_pairs,
    validate_split_identity,
)
from training.models.pose_regression import (
    EXPECTED_FROZEN_PARAMETERS, EXPECTED_TRAINABLE_PARAMETERS, TrainableUpperPose,
    validate_parameter_split,
)
from training.train_regression import (
    _fit_config, checkpoint_selection, ensure_finite, selection_status,
)


class RegressionDataAndSelectionTests(unittest.TestCase):
    def test_fit_config_loss_semantics_and_nonfinite_rejection(self):
        config, info = _fit_config()
        self.assertEqual(config["variant"], "regress")
        self.assertEqual(config["seed"], 91423)
        self.assertEqual(config["steps"], 1200)
        self.assertEqual(config["short_steps"], 12)
        self.assertEqual(config["checkpoint_steps"], [300, 600, 900, 1200])
        self.assertEqual(config["batch_size"], 8)
        self.assertEqual(config["learning_rate"], 0.00015)
        self.assertEqual(config["weight_decay"], 0.001)
        self.assertEqual(config["gradient_clip"], 5.0)
        self.assertEqual(config["loss_weights"], {
            "pose": 0.20, "joints": 0.70, "wrists": 0.42, "palm": 0.45,
            "palm_normal": 0.11, "projection": 0.30, "rail_positive": 0.28,
            "rail_negative": 0.20, "hand_state": 0.12, "pair_hand": 0.15,
            "surface": 0.25, "ik_regularization": 0.015})
        self.assertIn("loss_weights", info["consumed_fields"])
        with self.assertRaises(FloatingPointError):
            ensure_finite(float("nan"), "loss")
        with self.assertRaises(FloatingPointError):
            ensure_finite(torch.tensor(float("inf")), "gradient")

    def test_contact_flags_and_split_overlap_rejection(self):
        self.assertEqual(contact_flags(None), ((False, False), (False, False)))
        self.assertEqual(contact_flags([True, None]), ((True, False), (True, False)))
        with self.assertRaises(ValueError):
            contact_flags([1, False])
        with self.assertRaises(ValueError):
            contact_flags(None, [True, None])

        def row(uid, family="family", pose="pose", anchor="anchor_a", view="views_a", image="image_hash_a"):
            return type("Row", (), {
                "uid": uid, "family": family, "numeric_pose_sha256": pose,
                "pose_anchor": anchor, "image_hashes": (("a.png", image),),
                "views": Path(view)})()
        train = [row("a", view="views_a")]
        validation = [row("b", family="family_b", pose="pose_b", anchor="anchor_b",
                          view="views_b", image="image_hash_b")]
        overlap = validate_split_identity(train, validation)
        self.assertTrue(all(not values for values in overlap.values()))
        with self.assertRaises(ValueError):
            validate_split_identity(train, [row("c")])

    def test_sampler_old_new_ratio_pairing_and_rng_order(self):
        from types import SimpleNamespace

        def item(furniture, uid, family="f", hand_state="rail", lift_side=None, appearance="plain"):
            row = SimpleNamespace(furniture=Path(furniture), uid=uid, family=family,
                                  hand_state=hand_state, lift_side=lift_side, appearance=appearance)
            return {"row": row}
        old_paths = [
            ("armchair/furniture.json", {"armrests": {}}),
            ("bed/furniture.json", {}),
            ("bench/furniture.json", {}),
            ("hard_chair/furniture.json", {}),
        ]
        assets = {Path(path): asset for path, asset in old_paths}
        old_items = [item(path, f"{path}-{i}") for path, _ in old_paths for i in range(2)]
        new_items = []
        for path in ("new_high/furniture.json", "new_low/furniture.json"):
            assets[Path(path)] = {"armrests": {}}
            for hand_state in ("rail", "thigh", "hover"):
                for appearance in ("plain", "varied"):
                    for lift_side in (None, "left", "right"):
                        new_items.append(item(path, f"{path}-{hand_state}-{appearance}-{lift_side}",
                                              family="f", hand_state=hand_state,
                                              lift_side=lift_side, appearance=appearance))
        resources = SimpleNamespace(
            assets=assets,
            items={"old_train": old_items, "new_train": new_items,
                   "old_validation": [], "new_validation": []},
        )
        sampler = RegressionSampler(resources)
        self.assertEqual(sampler.old_kinds, ["armchair", "bed", "bench", "hard_chair"])
        from random import Random
        left, right = Random(91423), Random(91423)
        first = [sampler.sample(step, left) for step in range(1, 7)]
        second = [sampler.sample(step, right) for step in range(1, 7)]
        self.assertEqual([row[3] for row in first], ["old", "old", "new", "old", "old", "new"])
        self.assertEqual([[i["row"].uid for i in row[1]] for row in first],
                         [[i["row"].uid for i in row[1]] for row in second])
        self.assertEqual([row[2] for row in first], [row[2] for row in second])
        for _, items, pairs, bank in first:
            self.assertEqual(len(items), 8)
            if bank == "old":
                self.assertEqual(pairs, [])
            else:
                self.assertEqual(len(pairs), 3)
                self.assertTrue(all(isinstance(pair, tuple) and len(pair) == 2 for pair in pairs))
        # Direct schedule checks: two old batches then one new batch, hand/foot alternating pairs.
        cases = [{"family": "f", "appearance": ("varied" if i in (0, 1) else "plain"),
                  "hand_state": hand_state, "lift_side": lift_side}
                 for i, (hand_state, lift_side) in enumerate(
                     [(h, l) for h in ("rail", "thigh", "hover") for l in (None, "left", "right")])]
        pairs = difference_pairs(cases)
        indices, positions = choose_indices(cases, 8, Random(91423), pair=True, pairs=pairs)
        self.assertEqual(len(indices), 8)
        self.assertEqual(len(positions), 3)
        self.assertEqual([kind for _, _, kind in positions], ["hand", "foot", "hand"])
        self.assertTrue(any(case["appearance"] == "varied" for case in
                            (cases[index] for index in indices)))

    def test_selection_rules_and_no_eligible_checkpoint(self):
        def proof(passed, rank):
            return {"passed": passed, "rank": rank, "checks": {}, "hands": {}}
        selected, best_rank, best_step, decision = checkpoint_selection(
            300, proof(True, [26, 13, 32, 118, 13, 10, 159, -29.3]), short=False)
        self.assertTrue(selected)
        self.assertEqual((best_step, best_rank), (300, (26, 13, 32, 118, 13, 10, 159, -29.3)))
        selected, best_rank, best_step, _ = checkpoint_selection(
            600, proof(False, [21, 13, 34, 119, 13, 10, 160, -29.4]), best_rank, best_step)
        self.assertFalse(selected)
        self.assertEqual(best_step, 300)
        selected, best_rank, best_step, _ = checkpoint_selection(
            900, proof(True, [29, 13, 35, 118, 13, 10, 159, -29.25]), best_rank, best_step)
        self.assertTrue(selected)
        self.assertEqual(best_step, 900)
        selected, best_rank, best_step, _ = checkpoint_selection(
            1200, proof(True, [28, 14, 34, 120, 14, 11, 159, -29.33]), best_rank, best_step)
        self.assertFalse(selected)
        self.assertEqual(best_step, 900)
        selected, _, _, _ = checkpoint_selection(12, proof(False, [0, 0]), short=True)
        self.assertTrue(selected)
        self.assertEqual(selection_status(False, None), "NO_ELIGIBLE_CHECKPOINT")
        self.assertEqual(selection_status(False, 900), "complete")
        self.assertEqual(selection_status(True, None), "complete")


class RegressionCheckpointAndInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_asset_root(None)
        cls.body = BodyModel(asset_path("smplx_neutral"))
        cls.saved = torch.load(asset_path("unified.regress900"), map_location="cpu", weights_only=True)
        cls.base_state = cls.saved["model_state"]
        cls.lower_state = {name.removeprefix("backbone."): value
                           for name, value in cls.base_state.items() if name.startswith("backbone.")}

    def test_lower_initializer_and_formal_checkpoint_are_separate(self):
        lower_payload = {"variant": "frozen", "step": 1200, "model_state": self.lower_state}
        model = TrainableUpperPose.from_lower_checkpoint(self.body, lower_payload)
        self.assertEqual(model.variant, "regress")
        self.assertEqual(validate_parameter_split(model), {
            "trainable": EXPECTED_TRAINABLE_PARAMETERS,
            "frozen": EXPECTED_FROZEN_PARAMETERS,
            "total": EXPECTED_TRAINABLE_PARAMETERS + EXPECTED_FROZEN_PARAMETERS})
        self.assertEqual(EXPECTED_TRAINABLE_PARAMETERS, REGRESSION_EXPECTED_TRAINABLE)
        self.assertEqual(EXPECTED_FROZEN_PARAMETERS, REGRESSION_EXPECTED_FROZEN)
        self.assertEqual(EXPECTED_TRAINABLE_PARAMETERS + EXPECTED_FROZEN_PARAMETERS, REGRESSION_EXPECTED_TOTAL)
        self.assertTrue(torch.equal(model.states.weight, torch.zeros_like(model.states.weight)))
        self.assertEqual(model.states.bias.tolist(), [-1.0, -1.0, 1.0])
        self.assertFalse(hasattr(model, "ik"))
        for side_index, part in enumerate(("left_hand", "right_hand")):
            source = getattr(model.backbone.base.part_residual, part)
            for index, (a, b) in enumerate(zip(model.regressors[side_index].state_dict().values(),
                                                source.state_dict().values())):
                self.assertTrue(torch.equal(a, b))
        for name, value in model.state_dict().items():
            if name.startswith("backbone."):
                self.assertTrue(torch.equal(value, self.base_state[name]))
        self.assertTrue(any(name.startswith("regressors.") and p.requires_grad
                            for name, p in model.named_parameters()))
        self.assertTrue(all(p.requires_grad for name, p in model.named_parameters()
                            if name.startswith(("regressors.", "states."))))
        self.assertFalse(any(p.requires_grad for name, p in model.named_parameters()
                             if name.startswith("backbone.")))

        restored = TrainableUpperPose.from_regression_checkpoint(self.body, self.saved, trainable=False)
        self.assertFalse(any(p.requires_grad for p in restored.parameters()))
        self.assertTrue(all(torch.equal(restored.state_dict()[key], value)
                            for key, value in self.base_state.items()))
        with self.assertRaises(ValueError):
            TrainableUpperPose.from_lower_checkpoint(self.body, self.saved)
        with self.assertRaises(ValueError):
            TrainableUpperPose.from_regression_checkpoint(self.body, lower_payload, trainable=True)
        with self.assertRaises(ValueError):
            TrainableUpperPose.from_lower_checkpoint(self.body, {
                "variant": "frozen", "step": 900, "model_state": self.lower_state})

    def test_checkpoint_restore_and_candidate_loader_identity(self):
        restored = TrainableUpperPose.from_regression_checkpoint(self.body, self.saved, trainable=True)
        self.assertTrue(all(torch.equal(restored.state_dict()[key], value)
                            for key, value in self.base_state.items()))
        self.assertTrue(all(p.requires_grad for name, p in restored.named_parameters()
                            if name.startswith(("regressors.", "states."))))
        self.assertFalse(any(p.requires_grad for name, p in restored.named_parameters()
                             if name.startswith("backbone.")))

    def test_regression_candidate_validation_and_actual_inference_consumption(self):
        state = {name: value.clone() for name, value in self.base_state.items()}
        state["states.weight"] = state["states.weight"] + 0.015
        state["regressors.0.0.weight"][0, 0] = 0.125
        stats_keys = ("backbone.base.target_mean", "backbone.base.target_scale", "backbone.base.fixed_pose")
        payload = {
            "schema": REGRESSION_CANDIDATE_SCHEMA,
            "model_version": "upper_regress_v1", "variant": "regress",
            "model_class": "training.models.pose_regression.TrainableUpperPose",
            "shared_inference_network": "azimuth.prediction.unified._core.upper_model.UpperPose",
            "step": 900, "seed": 91423, "protocol": "test", "model_state": state,
            "optimizer_state": {}, "initializer": {
                "path": "lower.pt", "sha256": hashlib.sha256(b"lower").hexdigest(),
                "variant": "frozen", "step": 1200},
            "parameter_counts": {"trainable": REGRESSION_EXPECTED_TRAINABLE,
                                 "frozen": REGRESSION_EXPECTED_FROZEN,
                                 "total": REGRESSION_EXPECTED_TOTAL},
            "output_stats_sha256": _state_digest({key: state[key] for key in stats_keys}),
            "model_state_sha256": _state_digest(state),
            "config_sha256": "test-config", "data_identity": {"row_count": 627},
            "source_identity_sha256": "test-source", "rank": [29, 13, 35], "passed": True,
            "selected_step": 900, "selection": {"step": 900},
        }
        payload["initializer"]["sha256"] = "40b87e7bbc8b0fb15aa4d77c9134ae25cdbcf36ab1d4a77e2bb2fe16b0bee9b2"
        with tempfile.TemporaryDirectory(dir=COURSE_ROOT) as raw:
            path = Path(raw) / "candidate.pt"
            torch.save(payload, path)
            loaded, meta = validate_regression_checkpoint(path, base_state=self.base_state,
                                                          require_candidate=True)
            self.assertEqual(meta["kind"], "course81_regression_candidate")
            self.assertEqual(meta["step"], 900)
            self.assertEqual(meta["sha256"], digest(path))
            self.assertEqual(loaded["states.weight"].shape, self.base_state["states.weight"].shape)
            self.assertFalse(torch.equal(loaded["states.weight"], self.base_state["states.weight"]))
            self.assertTrue(torch.equal(loaded["backbone.base.target_mean"], self.base_state["backbone.base.target_mean"]))
            candidate = UnifiedV1(regression_checkpoint=path)
            baseline = UnifiedV1()
            self.assertEqual(candidate.regression_checkpoint_identity["kind"], "course81_regression_candidate")
            self.assertEqual(candidate.regression_checkpoint_identity["sha256"], digest(path))
            self.assertEqual(baseline.regression_checkpoint_identity["kind"], "original")
            self.assertFalse(torch.equal(candidate.regress.state_dict()["states.weight"],
                                         baseline.regress.state_dict()["states.weight"]))
            self.assertTrue(torch.equal(candidate.regress.state_dict()["states.weight"], state["states.weight"]))
            bad_cases = []
            bad = deepcopy(payload); bad["schema"] = "wrong"; bad_cases.append(bad)
            bad = deepcopy(payload); bad["variant"] = "ik"; bad_cases.append(bad)
            bad = deepcopy(payload); bad["initializer"]["sha256"] = "0" * 64; bad_cases.append(bad)
            bad = deepcopy(payload); bad["initializer"]["step"] = 900; bad_cases.append(bad)
            bad = deepcopy(payload); bad["parameter_counts"]["trainable"] = 1; bad_cases.append(bad)
            bad = deepcopy(payload); bad["output_stats_sha256"] = "0" * 64; bad_cases.append(bad)
            bad = deepcopy(payload); bad["model_state"]["states.weight"][0, 0] = float("nan"); bad_cases.append(bad)
            bad = deepcopy(payload); bad["model_state"]["backbone.base.target_mean"][0] += 0.1; bad_cases.append(bad)
            bad = deepcopy(payload); bad["model_state"]["states.weight"][0, 0] += 0.01; bad_cases.append(bad)
            for index, candidate_payload in enumerate(bad_cases):
                bad_path = Path(raw) / f"bad_{index}.pt"
                torch.save(candidate_payload, bad_path)
                with self.assertRaises(ValueError):
                    validate_regression_checkpoint(bad_path, base_state=self.base_state,
                                                   require_candidate=True)
            with self.assertRaises(ValueError):
                validate_regression_checkpoint(self.saved, base_state=self.base_state,
                                               require_candidate=True)

    def test_training_switch_defaults_closed_and_formal_weights_protected(self):
        self.assertEqual(digest(asset_path("unified.regress900")),
                         "b016cdfe0aec36228da304d2b0766f367de6409119038e967f01aa6d48f0837f")
        self.assertEqual(digest(asset_path("unified.local")),
                         "c74fa3b275f9ea84bbef1a77293bdbb9cdd26e6e0f93da518fddc0b2b941b474")
        self.assertEqual(digest(asset_path("unified.gate_240")),
                         "b00ebb5f4af91cb4b42c3b18127a3838fae1f1d77af7b009307dd8064a6158a8")
        self.assertEqual(digest(asset_path("unified.decoder_30")),
                         "7c287b6d069f08bad3f2fbafcbd9276047c10e8c58e4ea10452db7f7722b7454")
        env = {key: value for key, value in __import__("os").environ.items()
               if key != "AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING"}
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "training.train_regression", "--fit",
             "--data-root", "missing", "--manifest", "missing", "--stage1-root", "missing",
             "--evidence-root", "missing", "--initializer", "missing", "--out-dir", "missing"],
            cwd=COURSE_ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING", completed.stdout + completed.stderr)
        from main import build_parser
        self.assertIsNone(build_parser().parse_args(["--case", "fresh_rest"]).regression_checkpoint)


if __name__ == "__main__":
    unittest.main()
