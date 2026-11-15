import unittest

from azimuth.geometry import look_at
from azimuth.training.reliability import feature_rows, split_poses


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.cameras = [look_at("a", (0, 3, 1), (0, 0, 0)),
                        look_at("b", (-3, 2, 1), (0, 0, 0)),
                        look_at("c", (3, 2, 1), (0, 0, 0))]
        self.views = {
            camera.id: {"left_knee": {"pixel": camera.project((.1, .4, .2))[0].tolist(),
                                      "visibility": .8, "presence": .9, "valid": True}}
            for camera in self.cameras
        }

    def test_clean_observations_are_consistent_and_feature_order_is_permutation_invariant(self):
        rows = feature_rows(self.cameras, self.views, "left_knee")
        reordered = feature_rows(list(reversed(self.cameras)), self.views, "left_knee")
        self.assertEqual(set(rows), {"a", "b", "c"})
        for name in rows:
            self.assertEqual(rows[name], reordered[name])
            self.assertLess(rows[name]["loo_reprojection"], 1e-9)

    def test_missing_view_has_no_three_view_features(self):
        self.views["a"]["left_knee"]["valid"] = False
        self.assertEqual(feature_rows(self.cameras, self.views, "left_knee"), {})

    def test_pose_groups_disjoint_and_reproducible(self):
        names = [f"pilot_{i:03}" for i in range(12)]
        split = split_poses(names, 2026)
        self.assertEqual(split, split_poses(list(reversed(names)), 2026))
        self.assertEqual([len(split[k]) for k in ("train", "validation", "test")], [8, 2, 2])
        self.assertEqual(set().union(*map(set, split.values())), set(names))

    def test_weighted_triangulation_handles_observation_confidence(self):
        from azimuth.geometry import reconstruct_joint

        pixels = {camera: view["left_knee"]["pixel"].copy() for camera, view in self.views.items()}
        pixels["b"][0] += 30
        result = reconstruct_joint(self.cameras, pixels, max_error_px=5.0,
                                   observation_weights={"a": 1., "b": 0.1, "c": 1.})
        self.assertEqual(result["support"], ["a", "c"])
        for recovered, target in zip(result["point_m"], (.1, .4, .2)):
            self.assertAlmostEqual(recovered, target, places=8)

    def test_joint_scoring_missing_views_falls_back_to_visibility(self):
        from azimuth.training.compare import observation_weights

        self.views["b"]["left_knee"]["valid"] = False
        result = observation_weights(self.cameras, self.views, "left_knee", "learned", {})
        self.assertEqual(result, {"a": .8, "c": .8})
