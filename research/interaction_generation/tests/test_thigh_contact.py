import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from interaction_generation.acceptance import StaticVerifier
from interaction_generation.body import ShapeBodyModel
from interaction_generation.geometry import OriginalMesh, self_crossings
from test_geometry import box
from interaction_generation.thigh_contact import ThighAtlas


def fixture(target="left_thigh", levels=(.004, .004), x_offset=0.):
    """Two finite top planes and a downward-oriented hand over the named plane."""
    left = np.array([[-.055, -.055, 0.], [.055, -.055, 0.],
                     [.055, .055, 0.], [-.055, .055, 0.]])
    right = left + [.20, 0., 0.]
    x = (target == "right_thigh") * .20 + x_offset
    palm = np.array([[.005, -.020, levels[0]], [.028, -.018, levels[1]],
                     [.029, .009, levels[1]], [.002, .013, levels[0]]]) + [x, 0., 0.]
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                      [8, 10, 9], [8, 11, 10]])
    atlas = object.__new__(ThighAtlas)
    atlas.faces = faces
    atlas._thigh_faces = {"left_thigh": np.array([0, 1]), "right_thigh": np.array([2, 3])}
    atlas._palm_faces = {"left_palm": frozenset({4, 5}), "right_palm": frozenset()}
    atlas._palm_samples = {"left_palm": np.arange(8, 12), "right_palm": np.empty(0, dtype=int)}
    atlas._hand_vertices = atlas._palm_samples.copy()
    contact = dict(body_part="left_palm", surface=target, role="touch",
                   samples=[8, 9, 10, 11])
    return np.vstack((left, right, palm)), atlas, contact


class ThighContactTests(unittest.TestCase):
    def test_positive_finite_same_and_opposite_side_and_sparse_query(self):
        for target in ("left_thigh", "right_thigh"):
            with self.subTest(target=target):
                vertices, atlas, contact = fixture(target)
                row = atlas.measure_contact(vertices, contact)
                self.assertEqual(row["status"], "pass")
                self.assertAlmostEqual(row["min_distance_mm"], 4.0)
                self.assertEqual(row["positive_close_count"], 4)
                self.assertEqual(self_crossings(vertices, atlas.faces)["count"], 0)
                ids = atlas.face_ids(target)
                a = atlas.nearest(vertices, target, vertices[8:])
                b = atlas.nearest_triangles(target, vertices[atlas.faces[ids]], vertices[8:])
                np.testing.assert_array_equal(a.face_id, b.face_id)
                np.testing.assert_allclose(a.closest_m, b.closest_m)
                reconstructed = (vertices[atlas.faces[a.face_id]] * a.barycentric[..., None]).sum(axis=1)
                np.testing.assert_allclose(a.closest_m, reconstructed)

    def test_just_outside_patch_and_hover_cannot_claim_touch(self):
        for shift, height in ((.055, .001), (0., .0061)):
            vertices, atlas, contact = fixture(levels=(height, height), x_offset=shift)
            self.assertEqual(atlas.measure_contact(vertices, contact)["status"], "fail")

    def test_shallow_raw_pairs_are_only_classified_on_intended_surface(self):
        vertices, atlas, contact = fixture("right_thigh", levels=(-.00065, .002))
        pairs = self_crossings(vertices, atlas.faces)["pairs"]
        self.assertTrue(pairs)
        right = atlas.measure_contact(vertices, contact)
        audit = atlas.classify(vertices, pairs, [right])
        self.assertEqual(audit["touch_pairs"], pairs)
        self.assertEqual(audit["blocking_pairs"], [])
        wrong = atlas.measure_contact(vertices, dict(contact, surface="left_thigh"))
        self.assertEqual(atlas.classify(vertices, pairs, [wrong])["blocking_pairs"], pairs)
        self.assertEqual(atlas.classify(vertices, pairs, [])["blocking_pairs"], pairs)
        unrelated = [0, 2]
        third = atlas.classify(vertices, pairs + [unrelated], [right])
        self.assertEqual(third["blocking_pairs"], [unrelated])
        self.assertEqual(third["touch_pairs"], pairs)

    def test_deep_crossing_and_buried_without_crossing_rejected(self):
        for levels in ((-.006, .002), (-.005, -.005)):
            vertices, atlas, contact = fixture(levels=levels)
            row = atlas.measure_contact(vertices, contact)
            self.assertEqual(row["status"], "fail")
            self.assertGreater(row["max_hand_behind_top_mm"], 4)
            pairs = self_crossings(vertices, atlas.faces)["pairs"]
            self.assertEqual(atlas.classify(vertices, pairs, [row])["blocking_pairs"], pairs)

    def test_invalid_role_and_misattributed_samples_rejected(self):
        vertices, atlas, contact = fixture()
        for edge in (dict(contact, role="support"), dict(contact, role="clearance"),
                     dict(contact, samples=[0, 1]), dict(contact, body_part="right_palm")):
            with self.subTest(edge=edge):
                with self.assertRaises(ValueError):
                    atlas.measure_contact(vertices, edge)



class StaticThighPolicyTests(unittest.TestCase):
    def verifier_fixture(self, levels, *, contact_samples=(8, 9, 10, 11), extra_pair=False):
        rest, atlas, touch = fixture()
        candidate, _, _ = fixture(levels=levels)
        touch["samples"] = list(contact_samples)
        # The independent ground-support triangle sits below the attached contact geometry.
        feet = np.array([[-.10, -.10, 0.], [.1, -.10, 0.], [0., .1, 0.]])
        faces = np.vstack([atlas.faces, [12, 13, 14]])
        if extra_pair:
            # An unrelated vertical tissue face crosses a target face.
            rogue = np.array([[-.025, -.03, -.015], [-.023, -.035, .010], [-.018, -.021, .012]])
            rest = np.vstack((rest + [0., 0., .5], feet, rogue + [0., 0., .6]))
            candidate = np.vstack((candidate + [0., 0., .5], feet, rogue + [0., 0., .5]))
            faces = np.vstack((faces, [15, 16, 17]))
        else:
            rest = np.vstack((rest + [0., 0., .5], feet))
            candidate = np.vstack((candidate + [0., 0., .5], feet))
        atlas.faces = faces
        support = dict(body_part="left_sole", surface="ground", role="support",
                       samples=[12, 13, 14])

        class Body:
            def __call__(self, q, _t):
                vertices = rest if q[0, 0] == 0 else candidate
                joints = torch.zeros((55, 3))
                joints[:, 2] = .8
                return torch.tensor(vertices, dtype=torch.float32), joints

        body = Body()
        body.faces = faces
        body.weights = torch.zeros((len(candidate), 55))
        body.weights[:, 0] = 1.
        q = np.zeros((55, 3), np.float32)
        q[0, 0] = .1
        v_cad, f_cad = box([.5, .5, 0.], [.6, .6, .3])
        with patch("interaction_generation.thigh_contact.ThighAtlas", return_value=atlas):
            verifier = StaticVerifier(body, allow_thigh_contacts=True)
        return verifier, q, OriginalMesh(v_cad, f_cad), [support, touch], candidate

    def test_full_verifier_shallow_only_requires_and_records_exact_pair(self):
        verifier, q, cad, contacts, _ = self.verifier_fixture((-.00065, .002),
                                                              contact_samples=(8, 11))
        report = verifier.evaluate(q, np.zeros(3), cad, contacts)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["contacts"][-1]["positive_close_count"], 0)
        self.assertGreater(report["contacts"][-1]["crossing_witness_count"], 0)
        self.assertEqual(report["self_intersection"]["raw_pairs"],
                         report["self_intersection"]["thigh_touch_pair_count"])
        self.assertEqual(report["self_intersection"]["new_pair_count"], 0)

    def test_local_shallow_without_exact_crossing_is_rejected(self):
        verifier, q, cad, contacts, _ = self.verifier_fixture((-.0004, -.0004))
        report = verifier.evaluate(q, np.zeros(3), cad, contacts)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["self_intersection"]["raw_pairs"], 0)
        self.assertEqual(report["contacts"][-1]["crossing_witness_count"], 0)

    def test_exact_unrelated_crossing_and_cad_remain_blocking(self):
        verifier, q, cad, contacts, candidate = self.verifier_fixture((-.00065, .002),
                                                                     extra_pair=True)
        report = verifier.evaluate(q, np.zeros(3), cad, contacts)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["checks"]["contacts"], "pass")
        self.assertGreater(report["self_intersection"]["thigh_touch_pair_count"], 0)
        self.assertTrue(any(6 < max(p) for p in report["self_intersection"]["new_pairs"]))
        center = candidate[verifier.body.faces[4]].mean(axis=0)
        v_cad, f_cad = box(center - .004, center + .004)
        cad = OriginalMesh(v_cad, f_cad)
        strict = StaticVerifier(verifier.body).evaluate(q, np.zeros(3), cad, contacts[:1])
        attached = verifier.evaluate(q, np.zeros(3), cad, contacts)
        self.assertEqual(strict["cad"], attached["cad"])
        self.assertEqual(attached["cad"]["status"], "fail")
        self.assertEqual(attached["status"], "fail")

    def test_exact_zero_gap_on_intended_faces(self):
        verifier, q, cad, contacts, _ = self.verifier_fixture((0., 0.))
        report = verifier.evaluate(q, np.zeros(3), cad, contacts)
        self.assertEqual(report["contacts"][-1]["min_distance_mm"], 0.)
        self.assertEqual(report["status"], "pass")


MODEL = Path(os.environ.get("AZIMUTH_SMPLX_PATH", ""))


@unittest.skipUnless(MODEL.is_file(), "Requires the licensed local SMPL-X asset.")
class LicensedThighAtlasTests(unittest.TestCase):
    def test_finite_anterior_patches_follow_lbs(self):
        body = ShapeBodyModel(MODEL, np.zeros(10))
        atlas = ThighAtlas(body)
        for label in ("left_thigh", "right_thigh"):
            ids = atlas.face_ids(label)
            self.assertGreater(len(ids), 30)
            self.assertLess(len(ids), 500)
        self.assertFalse(set(atlas.face_ids("left_thigh")) & set(atlas.face_ids("right_thigh")))
        q = torch.zeros(55, 3)
        q[1:3, 0] = -np.deg2rad(80)
        with torch.inference_mode():
            vertices, _ = body(q, torch.zeros(3))
        v = vertices.numpy()
        for side in ("left", "right"):
            surface = side + "_thigh"
            ids = atlas.face_ids(surface)
            triangles = v[body.faces[ids]]
            center = triangles[len(ids)//2].mean(axis=0)
            hit = atlas.nearest(v, surface, center[None])
            self.assertLess(hit.distance_m[0], 2e-7)
            self.assertIn(hit.face_id[0], ids)
            opposite = "left_thigh" if side == "right" else "right_thigh"
            self.assertGreater(atlas.nearest(v, opposite, center[None]).distance_m[0], .005)

    def test_verifier_is_opt_in(self):
        body = ShapeBodyModel(MODEL, np.zeros(10))
        self.assertIsNone(StaticVerifier(body).thigh_atlas)
        self.assertIsInstance(StaticVerifier(body, allow_thigh_contacts=True).thigh_atlas, ThighAtlas)
