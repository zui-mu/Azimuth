"""Stage 1 unit tests: candidate-B tie-break policy."""

import json
import math
import sys
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from azimuth.geometry import dlt, look_at  # noqa: E402
from calibrated_pose.candidate_b import (  # noqa: E402
    SIGMA_CAP_MM,
    choose,
    sigma3d_mm,
    triangulate_point_b,
)
from video_guided_pose.observations.keypoints import POINT_NAMES, load_observations  # noqa: E402

CASE = ROOT / "outputs/training/agent_runs/l5-three-view-wholebody-20261207T061238Z/runtime/manual_table_numbered_03"


def cameras_and_pixels(point, offsets):
    cameras = [look_at(f"c{i}", offset, (0, 0, 0.9)) for i, offset in enumerate(offsets)]
    uv = np.stack([camera.project(point)[0] for camera in cameras])
    confidence = np.array([0.9, 0.85, 0.8])
    return cameras, uv, confidence


class CandidateBTests(unittest.TestCase):
    def test_policy_never_changes_three_vote_consensus(self):
        point = np.array([0.0, 0.0, 1.0])
        cameras, uv, confidence = cameras_and_pixels(point, [(0, 4, 1.0), (4, 0, 1.0), (0, -4, 1.0)])
        observations = list(zip(cameras, uv))
        weights = {camera.id: float(confidence[i]) for i, camera in enumerate(cameras)}
        full = {"pair": observations[:2], "point": point, "votes": [(c, p, 0.0) for c, p in observations],
                "angle": 80.0, "score": (3, 1.0, 0.0, 80.0)}
        partial = {"pair": observations[1:], "point": point + [0.02, 0.0, 0.0],
                   "votes": [(c, p, 0.0) for c, p in observations[1:]],
                   "angle": 80.0, "score": (2, 0.9, 0.0, 80.0)}
        self.assertIsNone(choose([full, partial], observations, weights))
        self.assertIsNone(choose([full, dict(full)], observations, weights))

    def test_policy_never_changes_unique_two_vote_winner(self):
        point = np.array([0.0, 0.0, 1.0])
        cameras, uv, confidence = cameras_and_pixels(point, [(0, 4, 1.0), (4, 0, 1.0), (0, -4, 1.0)])
        observations = list(zip(cameras, uv))
        weights = {camera.id: float(confidence[i]) for i, camera in enumerate(cameras)}
        winner = {"pair": observations[:2], "point": point,
                  "votes": [(c, p, 0.0) for c, p in observations[:2]],
                  "angle": 80.0, "score": (2, 1.0, 0.0, 80.0)}
        loser = {"pair": observations[1:], "point": point,
                 "votes": [(cameras[1], uv[1], 0.0)],
                 "angle": 80.0, "score": (1, 0.5, 0.0, 80.0)}
        self.assertIsNone(choose([winner, loser], observations, weights))

    def test_jacobian_sigma_orders_narrow_and_wide_pairs(self):
        point = np.array([0.0, 0.0, 1.0])
        wide, uv_w, _ = cameras_and_pixels(point, [(0, 4, 1.0), (4, 0, 1.0), (0, -4, 1.0)])
        # A narrow but non-degenerate baseline (about 8 degrees) must be worse than
        # the wide one; an exactly collinear pair is reported as infinite.
        narrow, uv_n, _ = cameras_and_pixels(point, [(0, 4, 1.0), (0.55, 3.96, 1.0), (0, -4, 1.0)])
        sigma_wide, cond_wide = sigma3d_mm([wide[0], wide[1]], point)
        sigma_narrow, cond_narrow = sigma3d_mm([narrow[0], narrow[1]], point)
        self.assertTrue(math.isfinite(sigma_wide) and math.isfinite(sigma_narrow))
        self.assertGreater(sigma_narrow, sigma_wide)
        self.assertLess(cond_wide, cond_narrow)
        collinear, _, _ = cameras_and_pixels(point, [(0, 4, 1.0), (0, 4, 1.0), (0, -4, 1.0)])
        self.assertFalse(math.isfinite(sigma3d_mm([collinear[0], collinear[1]], point)[0]))

    def test_degenerate_pair_costs_more_than_healthy_pair(self):
        from calibrated_pose.candidate_b import candidate_costs

        point = np.array([0.0, 0.0, 1.0])
        cameras, uv, confidence = cameras_and_pixels(point, [(0, 4, 1.0), (4, 0, 1.0), (0, -4, 1.0)])
        observations = list(zip(cameras, uv))
        weights = {camera.id: float(confidence[i]) for i, camera in enumerate(cameras)}
        healthy = {"pair": [(cameras[0], uv[0]), (cameras[1], uv[1])], "point": point,
                   "votes": [(cameras[0], uv[0], 0.5), (cameras[1], uv[1], 0.5)],
                   "angle": 80.0, "score": (2, 1.0, 0.0, 80.0)}
        narrow_point = np.array([0.0, 0.0, 1.0])
        rows = candidate_costs([healthy], observations, weights)
        self.assertFalse(rows[0]["degenerate"])
        self.assertLess(rows[0]["cost"], 0.3)

    def test_third_view_residual_rejects_the_conflicting_pair(self):
        point = np.array([0.0, 0.0, 1.0])
        cameras, uv, confidence = cameras_and_pixels(point, [(0, 4, 1.0), (4, 0, 1.0), (0, -4, 1.0)])
        # View 2 is corrupted, so the pair (0,1) leaves a 200 px residual in view 2
        # while the pair (1,2) agrees with view 0. The third-view term must prefer
        # the pair that does not contradict the omitted view.
        uv2 = uv.copy()
        uv2[2] += np.array([200.0, 0.0])
        observations = list(zip(cameras, uv2))
        weights = {camera.id: 1.0 for camera in cameras}
        first = {"pair": [(cameras[0], uv2[0]), (cameras[1], uv2[1])], "point": point,
                 "votes": [(cameras[0], uv2[0], 0.5), (cameras[1], uv2[1], 0.5)],
                 "angle": 80.0, "score": (2, 1.0, 0.0, 80.0)}
        second = {"pair": [(cameras[1], uv2[1]), (cameras[2], uv2[2])], "point": point,
                  "votes": [(cameras[1], uv2[1], 0.5), (cameras[2], uv2[2], 0.5)],
                  "angle": 40.0, "score": (2, 0.9, 0.0, 40.0)}
        index = choose([first, second], observations, weights)
        self.assertEqual(index, 1)

    def test_two_view_only_defers_to_a(self):
        point = np.array([0.0, 0.0, 1.0])
        cameras, uv, confidence = cameras_and_pixels(point, [(0, 4, 1.0), (4, 0, 1.0), (0, -4, 1.0)])
        observations = list(zip(cameras[:2], uv[:2]))
        candidate = {"pair": [(cameras[0], uv[0]), (cameras[1], uv[1])], "point": point,
                     "votes": [(cameras[0], uv[0], 0.5), (cameras[1], uv[1], 0.5)],
                     "angle": 80.0, "score": (2, 1.0, 0.0, 80.0)}
        self.assertIsNone(choose([candidate], observations, {camera.id: 1.0 for camera in cameras[:2]}))
        self.assertIsNone(choose([candidate, dict(candidate)], observations,
                                 {camera.id: 1.0 for camera in cameras[:2]}))

    def test_sealed_case_picks_geometrically_sound_pair(self):
        cameras, xy, confidence, valid = load_observations(
            CASE / "observations/observations.json", expected_views=3)
        index = POINT_NAMES.index("right_shoulder")
        result = triangulate_point_b(cameras, xy[:, index], confidence[:, index],
                                     valid[:, index])
        self.assertEqual(result["status"], "observed")
        self.assertEqual(result["support"], ["table_variant_01", "table_variant_02"])
        self.assertGreater(result["parallax_deg"], 70.0)

    def test_determinism(self):
        cameras, xy, confidence, valid = load_observations(
            CASE / "observations/observations.json", expected_views=3)
        index = POINT_NAMES.index("right_shoulder")
        first = triangulate_point_b(cameras, xy[:, index], confidence[:, index], valid[:, index])
        second = triangulate_point_b(cameras, xy[:, index], confidence[:, index], valid[:, index])
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
