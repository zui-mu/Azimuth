"""Course-7 constrained lower/upper IK policy and guard tests."""
from __future__ import annotations

from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

import main as course_main
from azimuth.solver.policy import resolve_policy
from azimuth.solver.refiner import geometry_refiner as gr
from azimuth.solver.refiner import lower_refiner as lr
from azimuth.solver.refiner import upper_refiner as ur


class Course7PolicyTests(unittest.TestCase):
    def test_default_legacy_and_stable_v4_flags_unchanged(self):
        self.assertEqual(resolve_policy(None).name, "legacy")
        self.assertFalse(resolve_policy(None).seat_aware_lower)
        stable = resolve_policy("stable_v4")
        self.assertTrue(stable.stable_lower)
        self.assertFalse(stable.seat_aware_lower)
        self.assertFalse(stable.obstacle_aware_upper)
        self.assertFalse(stable.seat_recovery_mode)
        self.assertEqual(gr.SMALL, gr.Limits(15.0, 15.0, 2.0))
        self.assertEqual(gr.LARGE, gr.Limits(55.0, 125.0, 100.0))

    def test_v5_presets_and_recovery_switch_are_explicit(self):
        seat = resolve_policy("seat_v5")
        obstacle = resolve_policy("obstacle_v5")
        constrained = resolve_policy("constrained_v5")
        recovery = resolve_policy("seat_recovery_v5")
        self.assertTrue(seat.seat_aware_lower and not seat.obstacle_aware_upper)
        self.assertTrue(obstacle.obstacle_aware_upper and not obstacle.seat_aware_lower)
        self.assertTrue(constrained.seat_aware_lower and constrained.obstacle_aware_upper)
        self.assertTrue(recovery.seat_aware_lower and recovery.seat_recovery_mode)
        self.assertEqual(recovery.seat_recovery_root_mm, 6.0)
        self.assertEqual(gr.limits_for_lower_policy(seat, {"mode": "seat_aware_recovery"}), gr.SMALL)
        self.assertEqual(gr.limits_for_lower_policy(recovery, {"mode": "seat_aware_recovery"}),
                         gr.Limits(15.0, 15.0, 6.0))
        self.assertEqual(gr.limits_for_lower_policy(recovery, {"mode": "seat_aware_small"}), gr.SMALL)

    def test_cli_parser_exposes_v5_presets_but_default_remains_legacy(self):
        parser = course_main.build_parser()
        args = parser.parse_args(["--case", "fresh_rest"])
        self.assertEqual(args.solver_policy, "legacy")
        for name in ("seat_v5", "obstacle_v5", "constrained_v5", "seat_recovery_v5"):
            parsed = parser.parse_args(["--case", "fresh_rest", "--solver-policy", name])
            self.assertEqual(parsed.solver_policy, name)


class SeatAwareLowerTests(unittest.TestCase):
    def test_root_levels_include_interior_and_limits(self):
        strict_levels = lr._seat_aware_root_levels(0.002)
        recovery_levels = lr._seat_aware_root_levels(0.006)
        self.assertIn(0.001, strict_levels)
        self.assertIn(-0.002, strict_levels)
        self.assertEqual(max(abs(v) for v in strict_levels), 0.002)
        self.assertIn(0.003, recovery_levels)
        self.assertEqual(max(abs(v) for v in recovery_levels), 0.006)

    def test_precheck_accepts_joint_seat_and_planted_window(self):
        original = torch.tensor([[0.0008, 0.0008], [0.035, 0.035]])
        new_floor = torch.tensor([[0.0008, 0.0008], [0.041, 0.041]])
        reasons = lr.seat_aware_precheck_reasons(
            new_floor, original, ["PLANTED", "LIFTED"], torch.tensor([True, False]),
            0.006, 0.0016, 0.0002, True, True, {}, {}, torch.tensor([0.0]),
            0.0008, 0.0008)
        self.assertEqual(reasons, [])

    def test_precheck_rejects_planted_window_seat_lift_and_lower_collision(self):
        original = torch.tensor([[0.0008, 0.0008], [0.035, 0.035]])
        bad_floor = torch.tensor([[0.003, 0.0008], [0.041, 0.041]])
        reasons = lr.seat_aware_precheck_reasons(
            bad_floor, original, ["PLANTED", "LIFTED"], torch.tensor([True, False]),
            0.006, 0.0016, -0.003, True, True, {"seat": 0}, {"seat": 4}, torch.tensor([0.0]),
            0.0008, 0.0008)
        self.assertIn("planted_window_left", reasons)
        self.assertIn("seat", reasons)
        self.assertIn("lower_collision", reasons)
        moved_lift = torch.tensor([[0.0008, 0.0008], [0.050, 0.050]])
        self.assertIn("changed_unused_foot", lr.seat_aware_precheck_reasons(
            moved_lift, original, ["PLANTED", "LIFTED"], torch.tensor([True, False]),
            0.006, 0.0016, 0.0002, True, True, {}, {}, torch.tensor([0.0]),
            0.0008, 0.0008))
        self.assertIn("support_center_xy_shift", lr.seat_aware_precheck_reasons(
            torch.tensor([[0.0008, 0.0008], [0.041, 0.041]]), original,
            ["PLANTED", "LIFTED"], torch.tensor([True, False]),
            0.006, 0.0016, 0.0002, True, True, {}, {}, torch.tensor([5.0]),
            0.0008, 0.0008))

    def test_unreachable_candidate_is_rejected(self):
        class FakeDecoder:
            def targets(self, pose, translation):
                return (torch.zeros(1, 2, 3), torch.zeros(1, 2, 3),
                        torch.eye(3)[None, None].repeat(1, 2, 1, 1))
            def __call__(self, pose, translation, ankle, frame, knee_hint=None):
                return pose.clone(), torch.zeros(1, 2, dtype=torch.bool)
        stations = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
                                 [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]]])
        candidates, info = lr._dual_side_candidates_seat(
            FakeDecoder(), None, torch.zeros(55, 3), torch.zeros(3),
            torch.zeros(2, 2), stations, {}, 0, intent_state="PLANTED")
        self.assertEqual(candidates, [])
        self.assertGreater(info["local_candidates_rejected"], 0)

    def test_nonfinite_pose_is_rejected_by_physical_score(self):
        scored = lr.score_plantar_candidate(
            pose=torch.full((55, 3), float("nan")), translation=torch.zeros(3), side=0,
            heel_gap_m=0.0008, forefoot_gap_m=0.0008, target_gap_m=0.0008,
            support_center_m=[0.0, 0.0], angle_max_deg=1.0, knee_hint_offset_m=0.0,
            root_shift_m=0.0, intent_state="PLANTED", candidate_id="bad")
        self.assertFalse(scored["feasible"])
        self.assertIn("non_finite_pose", scored["hard_failure_reasons"])


class ObstacleAwareUpperTests(unittest.TestCase):
    def test_obstacle_direction_tracks_geometry_and_left_right_mirror(self):
        class FakeGeometry:
            def __init__(self, side):
                self.regions = {
                    side + "_forearm": np.array([[0, 1, 2]]),
                    side + "_hand": np.array([[3, 4, 5]]),
                }
                self.nomination_basis = [[[0, 1, 2]], [[3, 4, 5]]]
                self.measure = types.SimpleNamespace(thigh={side: np.array([[0, 1, 2]])})

        def run(side, sign):
            verts = np.array([[sign * 0.18, 0.0, 0.02], [sign * 0.18, 0.01, 0.02],
                              [sign * 0.18, -0.01, 0.02], [sign * 0.18, 0.0, 0.01],
                              [sign * 0.18, 0.01, 0.01], [sign * 0.18, -0.01, 0.01]])
            box = {"name": "armrest_" + side,
                   "min": [min(sign * 0.2, sign * 0.3), -0.05, 0.0],
                   "max": [max(sign * 0.2, sign * 0.3), 0.05, 0.05]}
            with mock.patch.object(ur, "_thigh_surface_query",
                                   return_value={"valid_surface": True,
                                                 "surface_normal": [0.0, 0.0, 1.0]}):
                selected = ur._select_obstacle_and_direction(
                    verts, FakeGeometry(side), side, [box], {box["name"]}, 1)
            self.assertIsNotNone(selected)
            return selected

        left = run("left", -1.0)
        right = run("right", 1.0)
        self.assertEqual(left["box_name"], "armrest_left")
        self.assertEqual(right["box_name"], "armrest_right")
        self.assertAlmostEqual(float(left["direction"][0]), 1.0, places=5)
        self.assertAlmostEqual(float(right["direction"][0]), -1.0, places=5)
        self.assertEqual(float(left["direction"][2]), 0.0)
        self.assertEqual(float(right["direction"][2]), 0.0)
        self.assertAlmostEqual(float(np.dot(left["direction"], right["direction"])), -1.0, places=5)

    def test_free_hand_is_not_obstacle_modified(self):
        trials, info = ur._obstacle_aware_trials(
            None, None, torch.zeros(55, 3), torch.zeros(3), torch.zeros(55, 3),
            torch.zeros(55, 3), [1, 2], 1, False, {"target_mm": [0, 0, 0]}, {}, 10,
            asset={"collision_boxes": []}, policy=resolve_policy("constrained_v5"))
        self.assertEqual(trials, [])
        self.assertEqual(info, {})
        locked_right_free = gr.locked_joint_ids([1, 2])
        self.assertIn(17, locked_right_free)
        self.assertIn(19, locked_right_free)
        self.assertIn(21, locked_right_free)
        self.assertNotIn(16, locked_right_free)
        self.assertNotIn(18, locked_right_free)
        self.assertNotIn(20, locked_right_free)
        locked_left_free = gr.locked_joint_ids([2, 1])
        self.assertIn(16, locked_left_free)
        self.assertIn(18, locked_left_free)
        self.assertIn(20, locked_left_free)
        self.assertNotIn(17, locked_left_free)

    def test_refine_upper_free_free_route_is_noop(self):
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        out_pose, trace = ur.refine_upper(
            None, pose, translation,
            {"armrests": {"left": {}, "right": {}}}, None, [2, 2],
            policy=resolve_policy("constrained_v5"))
        self.assertTrue(torch.equal(out_pose, pose))
        self.assertEqual(trace["route"], [2, 2])
        self.assertFalse(trace["applied"])
        self.assertEqual(trace["reason"], "no_active_supported_arm")

    def test_exact_budget_shared_cap_and_duplicate_accounting(self):
        budget = ur.ExactBudget(48)
        pose = torch.zeros(55, 3)
        trans = torch.zeros(3)
        self.assertEqual(budget.try_register(pose, trans, 1, "b"), "ok")
        self.assertEqual(budget.try_register(pose.clone(), trans.clone(), 1, "b"), "duplicate")
        for index in range(1, 48):
            candidate = pose.clone()
            candidate[0, 0] = index * 1e-3
            self.assertEqual(budget.try_register(candidate, trans, 1, "b"), "ok")
        over = pose.clone()
        over[0, 0] = 1.0
        self.assertEqual(budget.try_register(over, trans, 1, "b"), "exhausted")
        summary = budget.summary()
        self.assertEqual(summary["unique_exact_candidates"], 48)
        self.assertEqual(summary["duplicate_candidates"], 1)
        self.assertTrue(summary["budget_exhausted"])


if __name__ == "__main__":
    unittest.main()
