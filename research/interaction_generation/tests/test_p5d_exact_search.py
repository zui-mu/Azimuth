import unittest

import numpy as np

from interaction_generation.acceptance import support_equilibrium
from interaction_generation.p4_nearfield import FaceNeighborhood
from interaction_generation.p4_support import _directions
from interaction_generation.geometry import self_crossings
from interaction_generation.p5d_exact_search import RegionalNeighborhood, raw_pairs, wrench_margin


class ExactSearchTests(unittest.TestCase):
    def test_tree_and_plane_pruning_preserve_exact_raw_pair_set(self):
        rng = np.random.default_rng(215)
        vertices = rng.uniform(-.03, .03, size=(120, 3))
        faces = rng.permutation(len(vertices)).reshape(-1, 3)
        expected = {tuple(pair) for pair in self_crossings(vertices, faces)['pairs']}
        self.assertEqual(raw_pairs(vertices, faces), expected)

    def test_regional_path_bounds_match_filtered_original_query(self):
        rng = np.random.default_rng(1103)
        vertices = rng.uniform(-.02, .02, size=(36, 3))
        end = vertices+rng.uniform(-.008, .008, size=vertices.shape)
        error = rng.uniform(0., .002, size=len(vertices))
        faces = rng.choice(len(vertices), size=(14, 3))
        labels = np.arange(len(faces)) % 3
        scopes = {(0, 0), (0, 1), (1, 2), (2, 2)}
        excluded = {(1, 2), (3, 6)}
        original = FaceNeighborhood(faces, labels, scopes, excluded=excluded)
        query = RegionalNeighborhood(faces, labels, scopes, excluded=excluded)
        blocked = {(0, 1)}
        pairs = [p for p in original.pairs(vertices, end, error=error)
                 if tuple(sorted(labels[p])) not in blocked]
        np.testing.assert_array_equal(query.path_pairs(vertices, end, error, blocked), pairs)
        np.testing.assert_array_equal(query.witnesses(vertices).pairs, original.witnesses(vertices).pairs)

    def test_prepared_lp_agrees_with_original_quantized_margin(self):
        points = np.array([[x, y, z] for z in (0., .44)
                           for x in (-.1, .1) for y in (-.12, .12)])
        normals = np.tile([0., 0., 1.], (len(points), 1))
        groups = np.repeat(['floor', 'seat'], 4)
        for com in np.array([[.051, .029, .7], [.10008, 0., .7], [0., .056, .78]]):
            def feasible(c):
                return support_equilibrium(c, points, normals, groups=groups)['status'] == 'pass'

            fast = wrench_margin(points, normals, groups, com)
            self.assertEqual(fast.feasible, feasible(com))
            if fast.feasible:
                lo, hi = 0., .256
                for _ in range(12):
                    mid = (lo+hi)/2
                    if all(feasible(com+mid*d) for d in _directions):
                        lo = mid
                    else:
                        hi = mid
                self.assertAlmostEqual(fast.mm, lo*np.cos(np.pi/8)*1000, places=10)
