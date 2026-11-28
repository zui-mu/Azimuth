"""Confirm alias-only CAD rebinding, fallbacks, ambiguity and legacy idempotence."""
import unittest

import numpy as np

from interaction_generation.geometry import OriginalMesh
from interaction_generation.seated_wrist_bridge import rebind_armrests


class WristAlias(unittest.TestCase):
    def setUp(self):
        verts = [[0,0,0], [1,0,0], [0,1,0], [0,0,1]]
        faces = [[0,2,1], [0,1,3], [0,3,2], [1,2,3]]
        self.mesh = OriginalMesh(verts, faces, {"surface_1":[0], "surface_2":[3], "other":[1]})

    def test_unique_pair_reuses_exact_cad(self):
        result = rebind_armrests(self.mesh, {"left_armrest": ["surface_1"], "right_armrest": ["surface_2"]})
        self.assertEqual(result.sha256, self.mesh.sha256)
        np.testing.assert_array_equal(result.triangles, self.mesh.triangles)
        self.assertEqual(result.regions, {**self.mesh.regions, "left_armrest": (0,), "right_armrest": (3,)})
        self.assertEqual(self.mesh.regions, {"surface_1": (0,), "surface_2": (3,), "other": (1,)})
        self.assertIs(rebind_armrests(result, {"left_armrest": ["surface_1"]}), result)

    def test_ambiguous_and_dangling(self):
        semantic = {"left_armrest": ["surface_1", "other"], "right_armrest": ["missing"]}
        self.assertIs(rebind_armrests(self.mesh, semantic), self.mesh)
        partial = rebind_armrests(self.mesh, {"left_armrest": ["surface_1"], "right_armrest": ["missing"]})
        self.assertIn("left_armrest", partial.regions)
        self.assertNotIn("right_armrest", partial.regions)

    def test_identical_side_targets_not_inferred(self):
        shared = {"left_armrest": ["surface_1"], "right_armrest": ["surface_1"]}
        self.assertIs(rebind_armrests(self.mesh, shared), self.mesh)

    def test_existing_literal_is_not_overwritten(self):
        first = rebind_armrests(self.mesh, {"left_armrest": ["surface_1"]})
        self.assertIs(rebind_armrests(first, {"left_armrest": ["other"]}), first)


if __name__ == "__main__":
    unittest.main()
