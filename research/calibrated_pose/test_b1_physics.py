import unittest
from types import SimpleNamespace

import numpy as np

from calibrated_pose.b1_physics import (
    Collision, Environment, _project_ground_tail, _support_sites, accept_environment, ground_targets, foot_can_pull,
)


class B1ProtectionTests(unittest.TestCase):
    def test_near_feet_keep_clearance(self):
        for mm in (5, 10, 15):
            with self.subTest(mm=mm):
                self.assertFalse(foot_can_pull(mm / 1000, (mm / 1000,) * 2, .004, .008))
        self.assertTrue(foot_can_pull(.001, (.001, .002), .004, .008))
        self.assertFalse(foot_can_pull(.001, (.001, .020), .004, .008))

    def test_ground_targets_raise_penetrating_sites_only(self):
        z = np.array([-.004, -.000001, 0., .005, .010, .015])
        ids, targets = ground_targets(z, .0003, 96)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(targets, [.0003, .0003])

    def test_seat_support_uses_public_surface_query_fields(self):
        from calibrated_pose.cad_exact import SurfaceQuery

        points = np.array([[x, y, .01] for x in range(4) for y in range(4)], dtype=float)
        ids = np.arange(len(points))

        def nearest(queries, name):
            closest = queries.copy()
            closest[:, 2] = 0.
            return SurfaceQuery(np.full(len(queries), .01), np.zeros(len(queries), dtype=int),
                                closest, np.tile([0., 0., 1.], (len(queries), 1)))

        cad = SimpleNamespace(regions={"seat": [0]}, nearest=nearest)
        scene = SimpleNamespace(cad=cad, regions={
            side: {"heel": ids[:8], "forefoot": ids[8:], "seat": ids}
            for side in ("left", "right")
        })
        joints = np.zeros((22, 3))
        joints[4:6, 1] = 1.
        cfg = dict(protect_foot_m=.004, support_station_max_delta_m=.008, seat_surface_ids=["seat"],
                   sole_station_samples=6, ground_margin_m=.0003, seat_samples=8,
                   seat_thigh_slope_max=.60, seat_xy_coverage_fraction=.20, seat_capture_m=.018)
        sites, protected = _support_sites(scene, points, joints, cfg, True)
        self.assertEqual([site[2] for site in sites], ["seat_contact", "seat_contact"])
        self.assertEqual(len(protected), 2)

    def test_reject_iou_drop(self):
        old = Environment(.008, Collision({}, frozenset()), .9)
        new = Environment(0., old.collision, .89499)
        self.assertEqual(accept_environment(old, new, .005, .000005), "iou_drop")
        new = Environment(0., old.collision, .895)
        self.assertIsNone(accept_environment(old, new, .005, .000005))

    def test_existing_upper_collision_allows_ground_improvement(self):
        old = Environment(.008, Collision({("left_hand", 0): .019}, frozenset({("left_hand", 0)})), .9)
        clean_ground = Environment(0., old.collision, .9)
        self.assertIsNone(accept_environment(old, clean_ground, .005, .000005))
        deeper = Environment(0., Collision({("left_hand", 0): .020}, old.collision.witnesses), .9)
        self.assertEqual(accept_environment(old, deeper, .005, .000005), "cad_deeper")

    def test_new_impact_and_new_enclosure_are_rejected(self):
        old = Environment(0., Collision({}, frozenset()), .9)
        for key in (("left_foot", 1), ("cad_inside_body", 2)):
            with self.subTest(key=key):
                new = Environment(0., Collision({}, frozenset({key})), .9)
                self.assertEqual(accept_environment(old, new, .005, .000005), "new_cad_collision")
        deeper = Environment(.0001, old.collision, .9)
        self.assertEqual(accept_environment(old, deeper, .005, .000005), "ground_deeper")



class B1ProjectionTests(unittest.TestCase):
    def project(self, *, lowest=-.0004, foot=.010, start=.0, iou=.9, cad=.002, sites=()):
        import torch

        vertices = np.array([[0., 0., lowest], [0., 0., foot], [0., 0., .0075]])
        q = np.zeros((55, 3), dtype=np.float32)
        t = np.array([0., 0., start], dtype=np.float32)
        initial = (q, np.zeros_like(t), vertices, np.zeros((55, 3)))
        candidate = (q, t, vertices, initial[3])

        class Body:
            model_to_chair = torch.eye(3)

            def __call__(self, pose, translation):
                return torch.tensor(vertices) + (translation - torch.from_numpy(t)), torch.zeros((55, 3))

        def exact(mesh, signed, value):
            depth = Collision({("left_hand", 0): cad}, frozenset({("left_hand", 0)}))
            return Environment(max(0., -float(mesh[:, 2].min())), depth, value), {"status": "fail"}

        scene = SimpleNamespace(body=Body(), signed=lambda _: None, exact=exact,
                                regions={"left": {"heel": np.array([1]), "forefoot": np.array([1])}})
        fitter = SimpleNamespace(metrics=lambda *_a, **_kw: {"view": {"iou": iou}})
        env = Environment(-lowest, Collision({("left_hand", 0): .002}, frozenset({("left_hand", 0)})), .9)
        cfg = dict(settings=dict(ground_margin_m=.0003, root_bound_m=.020, protect_foot_m=.004,
                                 near_window_m=[.005, .015], iou_width=320,
                                 numeric_guard_m=.000005, iou_budget=.005),
                   projection=dict(maximum_lift_m=.001, minimum_post_ground_z_m=0.,
                                   support_max_gap_m={"ground_contact": .008, "seat_contact": .005}))
        result, post, details = _project_ground_tail(scene, candidate, initial, env, env, fitter, sites, [], cfg)
        return candidate, result, post, details

    def test_projection_clears_ground_with_original_margin_and_preserves_rotations(self):
        candidate, result, _, record = self.project()
        self.assertEqual(record["projection_status"], "applied")
        self.assertAlmostEqual(result[2][:, 2].min(), .0003, places=8)
        np.testing.assert_array_equal(result[0], candidate[0])
        np.testing.assert_array_equal(result[1][:2], candidate[1][:2])

    def test_lift_over_one_mm_skips_without_partial_move(self):
        candidate, result, _, record = self.project(lowest=-.0008)
        self.assertIs(result, candidate)
        self.assertEqual(record["projection_rejected_reason"], "projection_over_1mm")

    def test_total_root_limit_is_not_clamped(self):
        candidate, result, _, record = self.project(start=.0195)
        self.assertIs(result, candidate)
        self.assertEqual(record["projection_rejected_reason"], "root_height_limit")

    def test_deepening_cad_reverts_to_v1(self):
        candidate, result, _, record = self.project(cad=.0021)
        self.assertIs(result, candidate)
        self.assertEqual(record["projection_rejected_reason"], "cad_deeper")

    def test_iou_below_m1_guard_reverts_to_v1(self):
        candidate, result, _, record = self.project(iou=.8949)
        self.assertIs(result, candidate)
        self.assertEqual(record["projection_rejected_reason"], "iou_drop")

    def test_near_ground_window_14_5_and_15mm_are_protected(self):
        for foot in (.0145, .015):
            with self.subTest(foot=foot):
                candidate, result, _, record = self.project(foot=foot)
                self.assertIs(result, candidate)
                self.assertEqual(record["projection_rejected_reason"], "near_foot_protected")

    def test_established_support_cannot_be_lifted_out_of_contact(self):
        sites = [(np.array([2]), .0003, "ground_contact")]
        candidate, result, _, record = self.project(sites=sites)
        self.assertIs(result, candidate)
        self.assertEqual(record["projection_rejected_reason"], "support_contact_lost")


if __name__ == "__main__":
    unittest.main()
