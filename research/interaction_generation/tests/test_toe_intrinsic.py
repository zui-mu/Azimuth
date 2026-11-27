import copy
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from interaction_generation.body import ShapeBodyModel
from interaction_generation.geometry import OriginalMesh, check_meshes, self_crossings
from interaction_generation.toe_intrinsic import ToeIntrinsicClassifier, _triangle_gap
from test_geometry import box


SEAM_PAIRS = [[4258, 4323], [4258, 15766], [4317, 15766],
              [4323, 14848], [14789, 15766], [14848, 15766]]
MODEL_PATH = Path(os.environ.get("AZIMUTH_SMPLX_PATH", ""))


def pose(degrees):
    q = torch.zeros((55, 3))
    q[4, 0] = np.radians(degrees)
    return q


class TriangleGapTests(unittest.TestCase):
    def test_interior_edge_to_edge_is_measured(self):
        first = np.array([[-1., 0., 0.], [1., 0., 0.], [0., -1., 0.]])
        second = np.array([[0., -1., .01], [0., 1., .01], [0., 0., 1.]])
        self.assertAlmostEqual(_triangle_gap(first, second), .01, places=12)
        second[:, 2] -= .01
        self.assertEqual(_triangle_gap(first, second), 0.)


@unittest.skipUnless(MODEL_PATH.is_file(), "Requires the licensed local SMPL-X asset.")
class ToeIntrinsicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = ShapeBodyModel(MODEL_PATH, np.zeros(10, dtype=np.float32))
        cls.classifier = ToeIntrinsicClassifier(cls.body)
        cls.zero = torch.zeros(3)
        cls.q60 = pose(60)
        with torch.inference_mode():
            cls.v60, cls.j60 = cls.body(cls.q60, cls.zero)
        cls.ids = np.unique(cls.body.faces[np.asarray(SEAM_PAIRS).ravel()])

    def test_independent_isolated_control_and_exact_ablation(self):
        result = self.classifier.classify(self.v60, self.q60, self.zero, SEAM_PAIRS)
        self.assertEqual(result["intrinsic_pairs"], SEAM_PAIRS)
        self.assertEqual(result["blocking_pairs"], [])
        self.assertTrue(all(row["counterfactual_gap_mm"] > 0.001 for row in result["records"]))
        self.assertTrue(all(row["knee_joint_id"] == 4 for row in result["records"]))
        independent = copy.deepcopy(self.body)
        independent.pose_basis[:, 27:36] = 0
        with torch.inference_mode():
            v_muted, j_muted = independent(self.q60, self.zero, vertex_indices=self.ids)
            _, v_counterfactual = self.classifier._knee_off(self.q60, self.zero, self.ids)
        torch.testing.assert_close(self.j60, j_muted, rtol=0, atol=0)
        np.testing.assert_allclose(v_counterfactual, v_muted.numpy(), rtol=0, atol=4e-7)

    def test_deep_pairs_from_independent_knee_control_remain_blocking(self):
        q = pose(90)
        with torch.inference_mode():
            v, _ = self.body(q, self.zero)
        result = self.classifier.classify(v, q, self.zero, SEAM_PAIRS)
        expected = [[4258, 4323], [4258, 15766], [14789, 15766]]
        self.assertEqual(result["blocking_pairs"], expected)
        for row in result["records"]:
            if row["pair"] in expected:
                self.assertGreater(row["max_footprint_negative_extent_mm"], .9)
                self.assertEqual(row["reason"], "outside_shallow_bounds")

    def test_cross_foot_geometry_stays_blocking(self):
        faces = self.body.faces
        joints = self.body.weights.numpy().argmax(axis=1)
        right = int(np.flatnonzero((joints[faces] == 11).all(axis=1))[0])
        a, b = SEAM_PAIRS[0]
        vertices = self.v60.numpy().copy()
        vertices[faces[right]] = vertices[faces[b]]
        self.assertEqual(self_crossings(vertices, faces[[a, right]])["count"], 1)
        result = self.classifier.classify(vertices, self.q60, self.zero, [[a, right]])
        self.assertEqual(result["intrinsic_pairs"], [])
        self.assertEqual(result["blocking_pairs"], [sorted([a, right])])
        self.assertEqual(result["records"][0]["reason"], "outside_calibrated_toe_seam")

    def test_different_shape_and_inconsistent_pose_fail_closed(self):
        shaped = ShapeBodyModel(MODEL_PATH, np.array([1.5, -1, .5, 0, 0, 0, 0, 0, 0, 0]))
        trials = ((ToeIntrinsicClassifier(shaped), self.q60, "unverified_template"),
                  (self.classifier, pose(0), "candidate_pose_mismatch"))
        for classifier, q, expected in trials:
            with self.subTest(expected=expected):
                result = classifier.classify(self.v60, q, self.zero, SEAM_PAIRS)
                self.assertEqual(result["blocking_pairs"], SEAM_PAIRS)
                self.assertTrue(all(row["reason"] == expected for row in result["records"]))

    def test_floor_and_cad_still_fail_on_original_mesh(self):
        with torch.inference_mode():
            original = self.v60.numpy().copy()
        center = original[self.body.faces[4258]].mean(axis=0)
        v_cad, f_cad = box(center - .003, center + .003)
        cad = OriginalMesh(v_cad, f_cad)
        report = check_meshes(original, self.body.faces, cad)
        self.assertGreater(report["surface_pair_count"], 0)
        self.assertEqual(report["status"], "fail")
        self.assertLess(original[:, 2].min(), -1e-7)
        result = self.classifier.classify(original, self.q60, self.zero, SEAM_PAIRS)
        self.assertEqual(result["intrinsic_pairs"], SEAM_PAIRS)
        np.testing.assert_array_equal(original, self.v60.numpy())
        self.assertLess(original[:, 2].min(), -1e-7)
