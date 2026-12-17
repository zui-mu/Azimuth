"""Finite surface attribution and independent class checks for the chair."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from azimuth.body import BodyModel, load_pose
from furniture_placement import FurnitureAsset, JointLimits, thresholds as th, verify
from furniture_placement.signature import contact_set, mirror_class, role_gaps
from furniture_placement.verifier import _class_checks, forward_mesh

MODEL = Path(__file__).resolve().parents[2] / "model"


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chair = FurnitureAsset.load(MODEL / "chair.json", MODEL / "chair_regions.json")

    def gaps(self, point):
        regions = {"left_thigh": np.array([0])}
        with patch("furniture_placement.signature.body_regions", return_value=regions):
            return role_gaps([point], None, self.chair)

    def test_top_and_inclusive_edge(self):
        for point in [(0, 0, .002), (.23, .22, .002)]:
            self.assertEqual(self.gaps(point)["support"]["left_thigh"], 2)

    def test_side_of_slab_is_not_support(self):
        self.assertIsNone(self.gaps((.232, 0, -.014))["support"]["left_thigh"])

    def test_bottom_is_not_support(self):
        self.assertIsNone(self.gaps((0, 0, -.030))["support"]["left_thigh"])

    def test_no_projection(self):
        self.assertIsNone(self.gaps((1, 1, .001))["support"]["left_thigh"])

    def test_outside_edge_by_a_micron(self):
        self.assertIsNone(self.gaps((.230001, 0, .002))["support"]["left_thigh"])

    def test_tolerance_and_unrounded_band(self):
        for z, expected in [(-.0001, True), (-.00010001, False), (0, True),
                            (.005, True), (.00500001, False)]:
            with self.subTest(z=z):
                self.assertEqual(("left_thigh", "support") in contact_set(self.gaps((0, 0, z))), expected)

    def test_side_is_exterior_and_mirrored(self):
        for x in (-.25, .25):
            gaps = self.gaps((x, 0, .2))
            self.assertAlmostEqual(gaps["side"]["left_thigh"], 20)
            self.assertFalse(contact_set(gaps))
        self.assertIsNone(self.gaps((.21, 0, .2))["side"]["left_thigh"])
        self.assertIsNone(self.gaps((.25, .3, .2))["side"]["left_thigh"])

    def test_top_no_side_contact(self):
        self.assertEqual(set(contact_set(self.gaps((0, 0, .001)))), {("left_thigh", "support")})

    def test_back_faces(self):
        for pt, valid in [((0, -.153, .3), True), ((0, -.183, .3), False),
                          ((0, -.17, .416), True)]:
            self.assertEqual(("left_thigh", "back") in contact_set(self.gaps(pt)), valid)

    def test_negative_normal(self):
        from furniture_placement.signature import measure_surface
        back = replace(self.chair.by_name("backrest_front"), offset=-.181, normal_sign=-1)
        row = measure_surface(np.array([[0, -.183, .3]]), np.array([0]), back, "torso", self.chair)
        self.assertAlmostEqual(row["gap_mm"], 2)
        self.assertTrue(row["contact"])

    def check_class(self, spec, **points):
        from furniture_placement.signature import measure_surfaces
        samples = np.asarray(list(points.values()), dtype=float)
        regions = {name: np.array([i]) for i, name in enumerate(points)}
        evidence = measure_surfaces(samples, regions, self.chair)
        reasons = []
        checks = _class_checks(th.spec_by_id(spec), evidence, 20., reasons)
        self.assertEqual(all(row["passed"] for row in checks), not reasons)
        return reasons

    def test_both_thighs(self):
        self.assertFalse(self.check_class("sit_seat", left_thigh=(0, 0, .001), right_thigh=(0, 0, .002)))

    def test_one_thigh_far(self):
        self.assertTrue(self.check_class("sit_seat", left_thigh=(0, 0, .001), right_thigh=(0, 0, .08)))

    def test_one_thigh_missing(self):
        self.assertTrue(self.check_class("sit_seat", right_thigh=(0, 0, .001)))

    def test_both_thighs_outside(self):
        self.assertTrue(self.check_class("sit_seat", left_thigh=(1, 0, .001), right_thigh=(-1, 0, .001)))

    def test_any_hand_front_or_top(self):
        for left in [(0, -.153, .3), (0, -.17, .416)]:
            self.assertFalse(self.check_class("touch_back", left_hand=left, right_hand=(1, 1, 1),
                                              left_thigh=(1, 0, .2), right_thigh=(-1, 0, .2)))

    def test_one_thigh_forbids_incidental(self):
        reasons = self.check_class("touch_back", left_hand=(0, -.153, .3), left_thigh=(0, 0, .001))
        self.assertIn("incidental_but_seat_is_loaded", reasons)

    def test_absent_sample_does_not_prove_unloaded(self):
        self.assertTrue(self.check_class("touch_back", left_hand=(0, -.153, .3)))

    def test_lean_requires_front_and_bilateral_seat(self):
        seated = dict(left_thigh=(0, 0, .001), right_thigh=(0, 0, .002))
        self.assertFalse(self.check_class("lean_back", torso=(0, -.153, .3), **seated))
        self.assertTrue(self.check_class("lean_back", torso=(0, -.153, .3)))
        self.assertTrue(self.check_class("lean_back", torso=(0, -.17, .416), **seated))
        self.assertTrue(self.check_class("lean_back", torso=(0, -.149, .3), **seated))

    def test_proximity_both_sides_and_tangential_limits(self):
        for x in (.25, -.25):
            self.assertFalse(self.check_class("stand_beside", torso=(x, 0, .2)))
        self.assertTrue(self.check_class("stand_beside", torso=(.25, .4, .2)))

    def test_signature_and_mirror(self):
        from furniture_placement.signature import signature
        results = []
        for name in ("left_hand", "right_hand"):
            with patch("furniture_placement.signature.body_regions",
                       return_value={name: np.array([0]), "torso": np.array([1])}):
                sig = signature([[0, -.153, .3], [.25, 0, .3]], np.zeros((55, 3)),
                                None, self.chair, "incidental")
                self.assertEqual(sig["c"], ((name, "back"),))
                results.append(mirror_class(sig))
        self.assertEqual(*results)

    def test_reject_invalid_regions(self):
        base = json.loads((MODEL / "chair_regions.json").read_bytes())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "regions.json"
            for index, update in [(0, {"axis": -1}), (0, {"axis": True}), (0, {"offset": -.01}),
                                  (0, {"offset": float("nan")}), (0, {"name": "floor"}),
                                  (0, {"component": "missing"}), (0, {"normal_sign": -1}),
                                  (0, {"bounds": {"x": [-.3, .2], "y": [-.2, .2]}}),
                                  (0, {"bounds": {"x": [1, 0], "y": [0, 1]}}),
                                  (0, {"bounds": {"x": [0, .1], "z": [0, .1]}}),
                                  (0, {"bounds": {"x": [0, float("inf")], "y": [0, .1]}}),
                                  (3, {"offset": -.42}), (4, {"component": "missing"})]:
                with self.subTest(index=index, update=update):
                    data = json.loads(json.dumps(base))
                    data["regions"][index].update(update)
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        FurnitureAsset.load(MODEL / "chair.json", path)

    def test_native_displacement(self):
        body = BodyModel(MODEL / "smplx/SMPLX_NEUTRAL.npz")
        q, t = load_pose(MODEL / "seated_pose.npz")
        v = forward_mesh(body, q, t)[0]
        for i, expected in enumerate([[-.01, 0, 0], [0, 0, .01], [0, .01, 0]]):
            moved = forward_mesh(body, q, t + .01 * np.eye(3)[i])[0]
            np.testing.assert_allclose(moved - v, np.broadcast_to(expected, v.shape), atol=3e-7)

    def test_deterministic_report_distinguishes_contact_from_verdict(self):
        body = BodyModel(MODEL / "smplx/SMPLX_NEUTRAL.npz")
        q, t = load_pose(MODEL / "seated_pose.npz")
        args = (q, t, body, self.chair, JointLimits.load(MODEL / "joint_limits.json"),
                th.spec_by_id("sit_seat"))
        a = verify(*args)
        self.assertEqual(a.report, verify(*args).report)
        self.assertEqual(a.report["contact_version"], "placement-contact/2")
        self.assertTrue(a.report["contact_checks"][0]["passed"])
        self.assertTrue(a.report["surface_evidence"]["seat_top"]["left_thigh"]["contact"])
        self.assertEqual(len(a.report["self_intersection"]["by_pair"]), 37)
        self.assertFalse(a.ok)
        self.assertIn("self_intersection:", a.reasons[0])

    def test_offset_plane_contact_boundary(self):
        y = -.155 + .005
        self.assertIn(("left_thigh", "back"), contact_set(self.gaps((0, y, .3))))
        self.assertNotIn(("left_thigh", "back"), contact_set(self.gaps((0, np.nextafter(y, 1.), .3))))

    def test_side_band_is_open_at_five_closed_at_fifty(self):
        self.assertTrue(self.check_class("stand_beside", torso=(.23 + .005, 0, .2)))
        self.assertFalse(self.check_class("stand_beside", torso=(.23 + .05, 0, .2)))
        self.assertTrue(self.check_class("stand_beside", torso=(.23 + .050001, 0, .2)))

    def test_legacy_annotation_supports_opposite_side_sign(self):
        base = json.loads((MODEL / "chair_regions.json").read_bytes())
        base["side_sign"] = -1
        base["regions"][-1]["offset"] = -.23
        with TemporaryDirectory() as directory:
            path = Path(directory) / "regions.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            chair = FurnitureAsset.load(MODEL / "chair.json", path)
            self.assertEqual(chair.by_name("lateral_outside").normal_sign, -1)
            with patch("furniture_placement.signature.body_regions", return_value={"torso": np.array([0])}):
                for x in (-.25, .25):
                    self.assertAlmostEqual(role_gaps([[x, 0, .2]], None, chair)["side"]["torso"], 20)
