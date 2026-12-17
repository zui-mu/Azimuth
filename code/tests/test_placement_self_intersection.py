"""Regression tests for the placement self-intersection index contract."""
import unittest
from pathlib import Path
import numpy as np

from azimuth.body import BodyModel
from azimuth.collision import (REGIONS, checked_region_pairs, region_face_ids,
                              self_intersection_pairs)
from furniture_placement.regions import body_regions


class RegionIndexContractTest(unittest.TestCase):
    def test_maximum_vertex_index_and_unreferenced_vertex_are_legal(self):
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        self.assertEqual(region_face_ids(faces, [0, 2, 3]).tolist(), [[2, 3, 0]])
        self.assertEqual(region_face_ids(faces, [0, 2, 3, 4], vertex_count=5).tolist(),
                         [[2, 3, 0]])

    def test_negative_out_of_range_or_non_integer_indexes_are_refused(self):
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        for ids in ([-1, 0, 1], [0, 1, 4], [0., 1., 2.], [True, False, True], [[0, 1, 2]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                region_face_ids(faces, ids)

    def test_real_template_maps_joint_columns_to_all_registered_vertex_regions(self):
        template = Path(__file__).resolve().parents[2] / "model/smplx/SMPLX_NEUTRAL.npz"
        body = BodyModel(template)
        mapped = body_regions(body)
        self.assertEqual(tuple(mapped), tuple(REGIONS))
        for side in ("left", "right"):
            for part in ("forearm", "hand", "thigh", "calf", "foot"):
                name = f"{side}_{part}"
                self.assertTrue(len(mapped[name]), name)
                self.assertGreater(mapped[name].max(), 54, name)
        pairs = checked_region_pairs()
        self.assertEqual(len(pairs), 37)
        number = sum(bool(len(region_face_ids(body.faces, mapped[a])) and
                          len(region_face_ids(body.faces, mapped[b]))) for a, b in pairs)
        self.assertEqual(number, 37)
        with self.assertRaises(ValueError):
            self_intersection_pairs(body.template.detach().cpu().numpy(), body.faces,
                                    vertex_regions=REGIONS)


class SelfIntersectionChainTest(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                  [.25, .25, -1.], [.25, .25, 1.], [.75, .25, 0.]])
        self.faces = np.array([[0, 1, 2], [3, 4, 5]])
        self.part = {"left_hand": [0, 1, 2], "torso": [3, 4, 5]}
        self.pair = [("left_hand", "torso")]

    def test_cross_region_collision_detected_in_full_chain(self):
        self.assertEqual(self_intersection_pairs(self.vertices, self.faces,
                                                 vertex_regions=self.part, pairs=self.pair),
                         {"left_hand|torso": 1})

    def test_separated_regions_are_not_reported(self):
        self.vertices[3:, 2] += 4.
        self.assertEqual(self_intersection_pairs(self.vertices, self.faces,
                                                 vertex_regions=self.part, pairs=self.pair),
                         {"left_hand|torso": 0})

    def test_shared_vertex_is_excluded(self):
        self.faces[1, 0] = 0
        self.part["torso"] = [0, 4, 5]
        self.assertEqual(self_intersection_pairs(self.vertices, self.faces,
                                                 vertex_regions=self.part, pairs=self.pair),
                         {"left_hand|torso": 0})

    def test_empty_or_missing_checked_region_cannot_report_clear(self):
        for regions in ({"left_hand": [], "torso": [3, 4, 5]},
                        {"torso": [3, 4, 5]},
                        {"left_hand": [0, 1], "torso": [3, 4, 5]}):
            with self.subTest(regions=regions), self.assertRaisesRegex(ValueError, "left_hand"):
                self_intersection_pairs(self.vertices, self.faces, vertex_regions=regions, pairs=self.pair)


if __name__ == "__main__":
    unittest.main()
