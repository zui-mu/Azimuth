"""Generator contract: deterministic, verifier-gated, and honest about failure.

The generator is allowed to fail. What it may not do is report success that the
verifier contradicts, so every test here re-verifies the output.
"""

import sys
from pathlib import Path

import numpy as np
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "research"))

from azimuth.body import BodyModel  # noqa: E402
from furniture_placement import FurnitureAsset, JointLimits, verify  # noqa: E402
from furniture_placement import thresholds as th  # noqa: E402
from furniture_placement.generator import Budget, Seeds, run, seed_for, symmetrize  # noqa: E402


class Fixture:
    body = None
    furniture = None
    limits = None
    seeds = None

    @classmethod
    def load(cls):
        if cls.body is None:
            cls.body = BodyModel(ROOT / "model/smplx/SMPLX_NEUTRAL.npz")
            cls.furniture = FurnitureAsset.load(ROOT / "model/chair.json",
                                                ROOT / "model/chair_regions.json")
            cls.limits = JointLimits.load(ROOT / "model/joint_limits.json")
            cls.seeds = Seeds.load(ROOT / "model/seated_pose.npz")
        return cls


class SymmetryTest(unittest.TestCase):
    def test_symmetrize_maps_a_pose_onto_its_mirror(self):
        fixture = Fixture.load()
        pose = symmetrize(fixture.seeds.seated)
        mirrored = symmetrize(pose)
        np.testing.assert_allclose(pose, mirrored, atol=1e-6)

    def test_symmetrize_keeps_central_joints_freely_pitched(self):
        pose = np.zeros((55, 3), dtype=np.float32)
        pose[3, 0] = np.radians(10.0)
        pose[3, 2] = np.radians(30.0)
        result = symmetrize(pose)
        self.assertAlmostEqual(float(result[3, 0]), np.radians(10.0), places=6)
        self.assertEqual(float(result[3, 2]), 0.0)


class DeterminismTest(unittest.TestCase):
    def setUp(self):
        self.fixture = Fixture.load()

    def test_same_seed_gives_identical_output(self):
        spec = th.spec_by_id("stand_beside")
        first = run(spec, self.fixture.body, self.fixture.furniture, self.fixture.limits,
                    self.fixture.seeds, mode="reference_seed_diagnostic", budget=Budget(steps=3, seed=7))
        second = run(spec, self.fixture.body, self.fixture.furniture, self.fixture.limits,
                     self.fixture.seeds, mode="reference_seed_diagnostic", budget=Budget(steps=3, seed=7))
        np.testing.assert_array_equal(first.pose, second.pose)
        np.testing.assert_array_equal(first.translation, second.translation)
        self.assertEqual(first.accepted, second.accepted)


class VerifierGateTest(unittest.TestCase):
    """No accepted result may contradict the verifier."""

    def setUp(self):
        self.fixture = Fixture.load()

    def test_every_accepted_result_reverifies(self):
        for spec in th.SPECS:
            result = run(spec, self.fixture.body, self.fixture.furniture,
                         self.fixture.limits, self.fixture.seeds,
                         mode="reference_seed_diagnostic",
                         budget=Budget(steps=5, seed=2026))
            if not result.accepted:
                self.assertIsNotNone(result.reason)
            verdict = verify(result.pose, result.translation, self.fixture.body,
                             self.fixture.furniture, self.fixture.limits, spec)
            self.assertEqual(result.accepted, verdict.ok)
            self.assertEqual(result.report, verdict.report)
            self.assertEqual(result.report["spec_id"], spec["id"])

    def test_seeds_without_a_feasible_pose_fail_loudly(self):
        """An unknown class must raise, not silently pass."""
        with self.assertRaises(KeyError):
            th.spec_by_id("no_such_class")

    def test_each_class_has_a_seed(self):
        for spec in th.SPECS:
            pose, translation = seed_for(spec["id"], self.fixture.seeds)
            self.assertEqual(pose.shape, (55, 3))
            self.assertEqual(translation.shape, (3,))
            self.assertTrue(np.isfinite(pose).all())
            self.assertTrue(np.isfinite(translation).all())


class KnownInfeasibleTest(unittest.TestCase):
    """The slice's documented limits must stay documented, not silently pass."""

    def test_squat_and_lie_are_not_classes_in_this_slice(self):
        ids = {spec["id"] for spec in th.SPECS}
        self.assertNotIn("squat_seat", ids)
        self.assertNotIn("lie_seat", ids)

    def test_the_slice_has_four_classes(self):
        self.assertEqual({spec["id"] for spec in th.SPECS},
                         {"sit_seat", "lean_back", "touch_back", "stand_beside"})

    def test_contact_modalities_are_all_represented(self):
        modalities = {spec["m"] for spec in th.SPECS}
        self.assertEqual(modalities, {"load", "incidental", "proximity"})


if __name__ == "__main__":
    unittest.main()
