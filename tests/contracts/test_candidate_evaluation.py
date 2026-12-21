"""Regression controls for independent evaluation and the history-only gate."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.candidate_batch import score_destination
from experiments.historical_inputs import normalize_lock, checked_member, history
from experiments.score_candidates import STAGE_FIELDS, acceptance, compare
from experiments.expanded_scope import _compare_scope, REGISTRY_SHA256


def record():
    stage = dict.fromkeys(STAGE_FIELDS, 0.0)
    stage.update(chair_hit=True, floor_hit=True, collision_free=False, seat_supported=False,
                 foot_heights_mm=[-2.28, -4.43], lift_matches=0)
    return dict(initial=stage, final=stage.copy(), method="unresolved", joint_drift_mm=0.0,
                image_landmark_change_px=0.0, image_observations=12)


def gate(result, original, mode="historical"):
    row = dict(status="success", scoring_completeness="complete", physical_verdict="FAIL",
               exact=compare(result, original))
    return acceptance(["t"], {"t": row}, mode)


class HistoricalGate(unittest.TestCase):
    def test_repeatable_error_blocks_regression_but_not_new_scoring(self):
        for stage, key, value in (("initial", "joint_error_mm", 1.0), ("final", "chair_hit", False),
                                  (None, "method", "unchanged"), (None, "image_observations", 0),
                                  (None, "joint_drift_mm", 2.0), (None, "image_landmark_change_px", 1.0)):
            altered = record()
            (altered[stage] if stage else altered)[key] = value
            with self.subTest(key=key):
                first = gate(altered, record())
                self.assertEqual(first, gate(altered, record()))
                self.assertFalse(first[1])
                self.assertEqual(first[0]["mismatch"], 1)
                self.assertTrue(gate(altered, record(), "score")[1])

    def test_unresolved_is_valid_evidence(self):
        summary, accepted = gate(record(), record())
        self.assertTrue(accepted)
        self.assertEqual(summary["exact"], 1)
        self.assertEqual(summary["failed"], 0)

    def test_missing_and_empty_comparison(self):
        partial = record()
        del partial["final"]["seat_gap_mm"]
        for old in (None, {}, partial):
            summary, accepted = gate(record(), old)
            self.assertFalse(accepted)
            self.assertEqual(summary["compared"], 0)
            self.assertEqual(summary["not_comparable"], 1)
        self.assertTrue(gate(record(), None, "score")[1])
        summary, accepted = acceptance(["t", "u"], {"t": {"status": "failed"}}, "historical")
        self.assertFalse(accepted)
        self.assertEqual((summary["missing"], summary["failed"], summary["total"]), (["u"], 1, 2))
        with self.assertRaises(ValueError):
            acceptance([], {}, "historical")


class Locks(unittest.TestCase):
    def test_pinned_lock_cannot_be_replaced(self):
        with patch("experiments.historical_inputs.resolve_project_context"), \
                patch("experiments.historical_inputs.resolve_project_target"), \
                patch("experiments.historical_inputs.sha256_file", return_value="other"):
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                history(Path.cwd(), [])

    def test_study_relative_keys_and_wrong_sources(self):
        key = "outputs/training/seated_pose_continuation/images/a.png"
        original = r"images\a.png"
        entries = normalize_lock([(original, "good")], True)
        self.assertEqual(checked_member(entries, key, "good"), (original, "good"))
        for mapping, path, actual in (({}, key, "good"), (entries, key, "wrong"),
                                      (entries, "images/a.png", "good"),
                                      (normalize_lock([("images/a.png", "good")], False), key, "good"),
                                      (entries, key.replace("seated_pose_continuation", "other"), "good")):
            with self.assertRaises(ValueError):
                checked_member(mapping, path, actual)
        for pairs, flag in (([(original, "good"), ("images/a.png", "bad")], True),
                            ([(original, "good")], False), ([(r"..\x", "bad")], True)):
            with self.assertRaises(ValueError):
                normalize_lock(pairs, flag)

    def test_formal_scope_requires_independent_declarations_and_consumers(self):
        fixture = [{"logical_id": "chair", "version": "v1", "sha256": "pinned"}]
        assets = SimpleNamespace(access_policy="runtime_inference", manifest=SimpleNamespace(
            identity=lambda: {"manifest_sha256": REGISTRY_SHA256}, source_path="registry"),
            asset_states=lambda: fixture, verified_assets=lambda: fixture, access_records=lambda: fixture,
            verified_bundles=lambda: [], bundle_access_records=lambda: [])
        from azimuth.pipeline.expanded_inference import EXPANDED_REQUIRED_ROLES, EXPANDED_REQUIRED_BUNDLES
        lock = dict(entry="azimuth.pipeline.expanded_inference:registry", status="success", failures=[],
                    missing_or_invalid=[], registry=dict(manifest_sha256=REGISTRY_SHA256, source_path="registry"),
                    compatibility=dict(resolution_mode="project_registry", access_policy="runtime_inference",
                                       verification_mode="required_dependency_content_before_inference",
                                       required_roles=list(EXPANDED_REQUIRED_ROLES),
                                       required_bundles=list(EXPANDED_REQUIRED_BUNDLES),
                                       fallback_used=False, legacy_runtime_assets_used=False,
                                       decision_selection="expanded"),
                    declared_assets=fixture, verified_assets=fixture, consumed_assets=fixture,
                    verified_bundles=[], consumed_bundles=[])
        self.assertEqual(_compare_scope(lock, assets)["verified_assets"], 1)
        for field in ("declared_assets", "consumed_assets", "verified_assets"):
            for key, value in (("logical_id", "control_weights"), ("sha256", "bad"), ("version", "v2")):
                changed = deepcopy(lock)
                changed[field] = [dict(fixture[0], **{key: value})]
                with self.assertRaises(ValueError):
                    _compare_scope(changed, assets)


class Destinations(unittest.TestCase):
    def test_exclusive_names(self):
        with TemporaryDirectory() as tmp, patch("experiments.candidate_batch.resolve_project_target",
                                                side_effect=lambda ctx, path, **kw: path):
            root = Path(tmp)
            source = root / "architecture-r5a-old"
            dest = root / "architecture-r5a1-new"
            source.mkdir()
            dest.mkdir()
            for name in ("score1", "score2"):
                self.assertEqual(score_destination(None, source, None, name), source / name)
            target = score_destination(None, source, dest.name, "eval-third")
            self.assertEqual(target, dest / "eval-third")
            target.mkdir()
            for name in ("eval-third", "../x", "eval-x/y", "predictions", "seal.json", "eval-..", "NUL"):
                with self.assertRaises(ValueError):
                    score_destination(None, source, dest.name, name)
            with self.assertRaises(ValueError):
                score_destination(None, source, "../escape", "eval-3")
