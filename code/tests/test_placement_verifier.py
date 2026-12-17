"""Verifier behavior against the sealed reference and perturbations.

The seated reference satisfies its class checks. Full region coverage exposes
a real self-intersection in that fixture, and the verifier must report it.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "research"))

from azimuth.body import BodyModel, load_pose  # noqa: E402
from furniture_placement import FurnitureAsset, JointLimits, verify  # noqa: E402
from furniture_placement import thresholds as th  # noqa: E402
from furniture_placement.signature import posture  # noqa: E402


class Fixture:
    body = None
    furniture = None
    limits = None
    pose = None
    translation = None

    @classmethod
    def load(cls):
        if cls.body is not None:
            return cls
        cls.body = BodyModel(ROOT / "model/smplx/SMPLX_NEUTRAL.npz")
        cls.furniture = FurnitureAsset.load(ROOT / "model/chair.json",
                                            ROOT / "model/chair_regions.json")
        cls.limits = JointLimits.load(ROOT / "model/joint_limits.json")
        cls.pose, cls.translation = load_pose(ROOT / "model/seated_pose.npz")
        return cls


def verdict(spec_id, pose=None, translation=None):
    fixture = Fixture.load()
    spec = th.spec_by_id(spec_id)
    pose = fixture.pose if pose is None else pose
    translation = fixture.translation if translation is None else translation
    return verify(pose, translation, fixture.body, fixture.furniture, fixture.limits, spec)


class SeatedReferenceTest(unittest.TestCase):
    def test_reference_seated_pose_meets_the_class_but_is_rejected_for_self_intersection(self):
        result = verdict("sit_seat")
        self.assertFalse(result.ok)
        self.assertEqual(result.report["verdict"], "reject")
        self.assertEqual(len(result.reasons), 1)
        self.assertTrue(result.reasons[0].startswith("self_intersection:"), result.reasons)
        self.assertGreater(result.report["self_intersection"]["by_pair"]["right_forearm|torso"], 0)
        self.assertEqual(result.report["signature"]["p"], "upright")
        self.assertEqual(result.report["signature"]["a"], "above")

    def test_report_is_fully_specified(self):
        report = verdict("sit_seat").report
        for key in ("thresholds_version", "spec_id", "verdict", "reasons", "furniture",
                    "self_intersection", "joint_limits", "ground", "gaps_mm_by_role",
                    "signature", "mirror_class"):
            self.assertIn(key, report)
        self.assertEqual(report["thresholds_version"], th.THRESHOLDS_VERSION)


class NegativeCaseTest(unittest.TestCase):
    """Damaged samples must be rejected, for the reason the damage implies."""

    def test_body_pushed_into_the_seat_is_a_penetration(self):
        fixture = Fixture.load()
        translation = fixture.translation.copy()
        translation[1] -= 0.028  # Native Y maps to chair Z.
        result = verdict("sit_seat", translation=translation)
        self.assertFalse(result.ok)
        joined = " ".join(result.reasons)
        self.assertIn("furniture_intersection", joined)
        self.assertIn("furniture_penetration", joined)
        self.assertGreater(result.report["furniture"]["intersecting_triangles"]["seat"], 0)
        self.assertGreater(result.report["furniture"]["sampled_penetration_mm"]["seat"],
                           th.MAX_PENETRATION_MM)

    def test_hyperextended_knee_is_a_limit_violation(self):
        fixture = Fixture.load()
        pose = fixture.pose.copy()
        pose[4, 0] = np.radians(-30.0)  # knees flex at +X, so this is backwards
        result = verdict("sit_seat", pose=pose)
        self.assertFalse(result.ok)
        self.assertTrue(any("joint_limit" in reason for reason in result.reasons),
                        result.reasons)

    def test_standing_far_away_is_not_proximity(self):
        fixture = Fixture.load()
        translation = fixture.translation.copy()
        translation[0] += 0.60
        result = verdict("stand_beside", translation=translation)
        self.assertFalse(result.ok)
        self.assertTrue(any("proximity_gap_out_of_band" in reason
                            for reason in result.reasons), result.reasons)

    def test_a_seated_body_is_not_a_bystander(self):
        result = verdict("stand_beside")
        self.assertFalse(result.ok)
        self.assertTrue(any("proximity_gap_out_of_band" in reason
                            for reason in result.reasons), result.reasons)

    def test_seated_body_does_not_count_as_bare_hand_contact(self):
        result = verdict("touch_back")
        self.assertFalse(result.ok)
        joined = " ".join(result.reasons)
        self.assertIn("incidental_gap_too_large", joined)

    def test_ground_penetration_is_detected(self):
        fixture = Fixture.load()
        # Isolate vertical displacement with the original pose, clear of furniture.
        translation = fixture.translation.copy()
        translation[0] += 2.0
        before = verdict("sit_seat", translation=translation)
        translation[1] -= 0.015
        result = verdict("sit_seat", translation=translation)
        self.assertAlmostEqual(result.report["ground"]["minimum_gap_mm"],
                               before.report["ground"]["minimum_gap_mm"] - 15, delta=.002)
        self.assertTrue(any(r.startswith("ground_penetration:") for r in result.reasons))
        self.assertFalse(any(result.report["furniture"]["intersecting_triangles"].values()))
        self.assertGreater(result.report["ground"]["penetration_mm"], 0.0,
                           "the sample should now reach below the floor")

    def test_ground_check_reports_the_floor(self):
        result = verdict("sit_seat")
        self.assertEqual(result.report["ground"]["penetration_mm"], 0.0)
        self.assertLess(abs(result.report["ground"]["minimum_gap_mm"]), 1.0)


class BystandingTest(unittest.TestCase):
    """Standing beside the chair is a proximity class with standing as its sample."""

    def _standing(self, chair_x):
        fixture = Fixture.load()
        pose = np.zeros((55, 3), dtype=np.float32)
        vertices, _ = fixture.body(torch.as_tensor(pose), torch.zeros(3), mesh=True)
        # Put the lowest mesh point on the floor; native Y is the chair's up axis.
        up = -0.45 - float(vertices.detach().numpy()[:, 2].min())
        translation = np.array([-chair_x, up, 0.0], dtype=np.float32)
        return verify(pose, translation, fixture.body, fixture.furniture,
                      fixture.limits, th.spec_by_id("stand_beside"))

    def test_bystander_clears_solid_but_is_inside_the_side_band_lower_limit(self):
        # Same legacy fixture. The torso has a valid lateral projection near
        # the derived plane even though the nearest solid is over 17 mm away.
        result = self._standing(0.40)
        solid, lateral = result.report["contact_checks"]
        self.assertTrue(solid["passed"])
        self.assertAlmostEqual(solid["gap_mm"], 17.375, delta=.001)
        self.assertFalse(lateral["passed"])
        self.assertAlmostEqual(lateral["gap_mm"], .190, delta=.001)
        self.assertEqual(result.reasons, ("not_beside_the_furniture",))
        self.assertFalse(result.ok)
        self.assertEqual(result.report["signature"]["c"], [])

    def test_standing_too_far_is_not_interaction(self):
        result = self._standing(0.60)
        self.assertFalse(result.ok)
        self.assertTrue(any("proximity_gap_out_of_band" in reason for reason in result.reasons))

    def test_standing_inside_the_chair_is_a_collision(self):
        result = self._standing(0.25)
        self.assertFalse(result.ok)
        self.assertTrue(any("furniture_intersection" in reason for reason in result.reasons))


class SignatureTest(unittest.TestCase):
    def test_mirror_images_share_a_class(self):
        """Swapping the two sides of the body must not create a new class."""
        from furniture_placement.signature import mirror_class as canonical

        representative = {"m": "load", "c": (("left_thigh", "support"),),
                          "a": "above", "p": "upright", "detail": {}}
        mirrored = {"m": "load", "c": (("right_thigh", "support"),),
                    "a": "above", "p": "upright", "detail": {}}
        self.assertEqual(canonical(representative), canonical(mirrored))

    def test_contact_side_changes_the_class(self):
        """A forward sit and a reverse straddle differ in the contact set."""
        from furniture_placement.signature import mirror_class as canonical

        forward = {"m": "load", "c": (("left_thigh", "support"),),
                   "a": "above", "p": "upright", "detail": {}}
        straddle = {"m": "load", "c": (("torso", "back"), ("left_thigh", "support")),
                    "a": "above", "p": "upright", "detail": {}}
        self.assertNotEqual(canonical(forward), canonical(straddle))

    def test_seated_and_squatting_are_different_postures(self):
        seated = np.zeros((55, 3))
        seated[1, 0] = seated[2, 0] = np.radians(-80.0)
        seated[4, 0] = seated[5, 0] = np.radians(75.0)
        squat = np.zeros((55, 3))
        squat[1, 0] = squat[2, 0] = np.radians(-120.0)
        squat[4, 0] = squat[5, 0] = np.radians(135.0)
        self.assertEqual(posture(np.degrees(seated)), "upright")
        self.assertEqual(posture(np.degrees(squat)), "squat")


if __name__ == "__main__":
    unittest.main()
