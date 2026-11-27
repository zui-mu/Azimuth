import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from interaction_generation import fold_diagnostics
from interaction_generation.fold_diagnostics import FoldClassifier


def shoulder_patch(depth_mm=0.75, *, labels=(14, 17), joined=True, separation_m=0.012):
    """Oriented shallow crossing with an independently prescribed z displacement."""
    d = depth_mm / 1000
    vertices = np.array([[-.010, -.008, 0], [.010, -.008, 0], [0, .012, 0],
                         [-.003, -.004, -d], [.003, -.004, -d], [0, .006, d],
                         [-.010, .016, 0]])
    rest = vertices.copy()
    rest[3:6, 1] += separation_m + .017
    rest[:, 2] = 0
    faces = [[0, 1, 2], [3, 4, 5]]
    if joined:
        faces.extend([[2, 3, 6], [1, 6, 2], [6, 3, 4]])
    weights = np.zeros((len(vertices), 55))
    weights[:3, labels[0]], weights[3:6, labels[1]] = 1., 1.
    weights[6, labels[0]] = 1.
    if labels == (14, 17):
        weights[:3, [14, 17]] = [.72, .28]
        weights[3:6, [14, 17]] = [.24, .76]
    joints = np.zeros((55, 3))
    joints[14] = [.105, 0, 0]
    return SimpleNamespace(template=rest, faces=np.array(faces), weights=weights,
                           rest_joints=joints), vertices


class FoldClassifierTests(unittest.TestCase):
    def test_local_shoulder_and_bidirectional_exact_geometry(self):
        body, v = shoulder_patch(separation_m=0)
        result = FoldClassifier(body).classify(v, [[1, 0]])
        self.assertEqual(result["fold_pairs"], [[0, 1]])
        self.assertEqual(result["blocking_pairs"], [])
        row, = result["records"]
        self.assertEqual(row["original_vertex_ids"], [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(row["dominant_joint_ids"], [14, 17])
        self.assertEqual(row["rest_min_edge_hops"], 1)
        self.assertAlmostEqual(row["rest_min_edge_path_mm"], np.hypot(3, 1))
        self.assertAlmostEqual(row["exact_cross_segment_mm"], 3.0)
        self.assertEqual(row["exact_triangle_pair_distance_mm"], 0.)
        self.assertEqual(row["joint_neighborhood"], "right_shoulder")
        other = row["triangle_b_on_triangle_a"]
        np.testing.assert_allclose(other["signed_vertex_distances_mm"], [-.75, -.75, .75])
        np.testing.assert_allclose(other["vertex_to_finite_triangle_mm"], [.75, .75, .75])
        self.assertAlmostEqual(other["footprint_negative_extent_mm"], .75)

    def test_reject_deep_same_patch_even_with_short_intersection_segment(self):
        body, v = shoulder_patch(depth_mm=1.5, separation_m=0)
        result = FoldClassifier(body).classify(v, [[0, 1]])
        self.assertEqual(result["blocking_pairs"], [[0, 1]])
        row, = result["records"]
        self.assertAlmostEqual(row["exact_cross_segment_mm"], 3.0)
        self.assertGreater(row["max_footprint_negative_extent_mm"], 1.25)
        self.assertIn("local_negative_extent_exceeds_limit", row["blocking_reasons"])

    def test_reject_disconnected_and_remote_same_neighborhood(self):
        for joined, separation_m in [(False, 0), (True, .05)]:
            with self.subTest(joined=joined, separation_m=separation_m):
                body, v = shoulder_patch(joined=joined, separation_m=separation_m)
                result = FoldClassifier(body).classify(v, [[0, 1]])
                self.assertEqual(result["blocking_pairs"], [[0, 1]])
                self.assertIn("rest_tissue_path_exceeds_limit", result["records"][0]["blocking_reasons"])

    def test_reject_shallow_cross_part_and_unresolved_same_foot(self):
        for labels in ((4, 17), (10, 10), (10, 11), (0, 3)):
            with self.subTest(labels=labels):
                body, v = shoulder_patch(labels=labels, separation_m=0)
                result = FoldClassifier(body).classify(v, [[0, 1]])
                self.assertEqual(result["blocking_pairs"], [[0, 1]])
                row, = result["records"]
                self.assertAlmostEqual(row["exact_cross_segment_mm"], 3.0)
                self.assertIn("unvalidated_joint_neighborhood", row["blocking_reasons"])

    def test_reuses_rest_distances_across_poses(self):
        body, vertices = shoulder_patch(separation_m=0)
        classifier = FoldClassifier(body)
        with patch.object(fold_diagnostics, "dijkstra", wraps=fold_diagnostics.dijkstra) as source:
            first = classifier.classify(vertices, [[0, 1]])
            self.assertEqual(source.call_count, 6)
            second = classifier.classify(vertices + [0, 0, .1], [[1, 0]])
            self.assertEqual(source.call_count, 6)
        self.assertEqual(first["fold_pairs"], second["fold_pairs"])
        self.assertAlmostEqual(first["records"][0]["rest_min_edge_path_mm"],
                               second["records"][0]["rest_min_edge_path_mm"])

    def test_opposed_rest_normals_block_even_a_shallow_shoulder_pair(self):
        body, vertices = shoulder_patch(separation_m=0)
        # Original winding is shared by rest and posed triangles.
        body.faces[1, [1, 2]] = body.faces[1, [2, 1]]
        result = FoldClassifier(body).classify(vertices, [[0, 1]])
        self.assertEqual(result["blocking_pairs"], [[0, 1]])
        row, = result["records"]
        self.assertAlmostEqual(row["rest_normal_dot"], -1.)
        self.assertLess(row["max_footprint_negative_extent_mm"], 1.25)
        self.assertIn("unconfirmed_rest_skin_transition", row["blocking_reasons"])

    def test_non_transverse_or_invalid_pairs_fail_closed(self):
        body, v = shoulder_patch(separation_m=0)
        v[3:6, 2] = 0.
        classifier = FoldClassifier(body)
        result = classifier.classify(v, [[0, 1], [1, 0]])
        self.assertEqual(result["blocking_pairs"], [[0, 1]])
        self.assertIn("unconfirmed_transverse_crossing", result["records"][0]["blocking_reasons"])
        self.assertEqual(classifier.classify(v, []),
                         {"fold_pairs": [], "blocking_pairs": [], "records": []})
        for invalid in ([[0, 0]], [[1, 9]], [[0.2, 1.0]]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    classifier.classify(v, invalid)


if __name__ == "__main__":
    unittest.main()
