import unittest
from collections import Counter
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from calibrated_pose.b1_physics import Collision, Environment
from calibrated_pose.b1_runtime import runtime_policy
from calibrated_pose.b2_physics import (
    arm_pose, geometry_guard, improves, limit_safe, refine, single_thread_cpu, support_guard,
)


class B2PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((55, 3), np.float32)
        self.t = np.zeros(3, np.float32)
        self.env = Environment(0., Collision({}, frozenset()), .9)
        self.axis = np.array([0.2, 1., 0.3])
        self.axis /= np.linalg.norm(self.axis)

    def test_clean_b1_pose_passes_through_without_search(self):
        scene = Mock()
        scene.body.side_effect = None
        scene.body.return_value = (torch.zeros((6, 3)), torch.zeros((55, 3)))
        scene.signed.return_value = (np.zeros(6), None, None)
        scene.exact.return_value = (self.env, {"surface_pairs": [], "inside_body_ids": [],
                                              "inside_cad_ids": [], "status": "pass"})
        self_mesh = Mock()
        self_mesh.measure.return_value = {}
        a, b, row = refine(scene, self_mesh, self.q, self.t, self.q, self.t, None, {},
                           [], {}, {}, {}, "fixture")
        self.assertIs(a, self.q)
        self.assertIs(b, self.t)
        self.assertEqual(row["b2_fallback_reason"], "no_target_collision")
        self.assertFalse(row["b2_applied"])
        self.assertEqual(scene.body.call_count, 1)

    def test_local_rotation_preserves_elbow_to_wrist_axis_and_all_frozen_joints(self):
        self.q[18] = [0.1, 0.2, -0.3]
        for side in (0, 1):
            e, w = 18+side, 20+side
            out = arm_pose(self.q, side, self.axis, np.deg2rad(10), np.array([0., .2, 0.]))
            np.testing.assert_array_equal(np.delete(out, [e, w], 0), np.delete(self.q, [e, w], 0))
            start = Rotation.from_rotvec(self.q[e].astype(float))
            end = Rotation.from_rotvec(out[e].astype(float))
            np.testing.assert_allclose(start.apply(self.axis), end.apply(self.axis), atol=1e-7)
            self.assertAlmostEqual((start.inv()*end).magnitude(), np.deg2rad(10), places=7)
            self.assertEqual(out.dtype, np.float32)

    def test_angle_and_existing_joint_limit_violations(self):
        lim = np.deg2rad(np.broadcast_to([-20., 20.], (3, 2)))
        base = self.q.copy()
        base[18, 1] = np.deg2rad(25)
        delta = np.array([0., np.deg2rad(30), 0.])
        good = arm_pose(base, 0, self.axis, 0., delta)
        self.assertTrue(limit_safe(base, good, (18, 20), {18:lim, 20:lim*2}, 30.))
        self.assertFalse(limit_safe(base, good, (18, 20), {18:lim, 20:lim*2}, 10.))
        worse = base.copy()
        worse[18, 1] += .001
        self.assertFalse(limit_safe(base, worse, (18, 20), {18:lim, 20:lim*2}, 30.))

    def test_guard_compares_both_iou_references_and_centers(self):
        self.assertEqual(geometry_guard(.9, .89, .894, 0., .005, .002), "iou_drop_m1")
        self.assertEqual(geometry_guard(.89, .9, .894, 0., .005, .002), "iou_drop_b1")
        self.assertEqual(geometry_guard(.9, .9, .9, .0021, .005, .002), "center_drift")
        self.assertIsNone(geometry_guard(.9, .9, .895, .002, .005, .002))

    def test_guard_preserves_ground_non_target_cad_and_support(self):
        cfg = dict(near_window_m=[.005,.015],protect_foot_m=.004)
        support = {"ground_contact": .008, "seat_contact": .005}
        v = np.array([[0.,0.,.0145],[0.,0.,.002],[0.,0.,.500],[0.,0.,.015]])
        sites = [(np.array([1]), .0003,"ground_contact"),(np.array([2]), .500,"seat_contact")]
        protected = [(np.array([i]), v[i,2]) for i in (0,3)]
        for index, z, reason in ((0,.0152,"near_foot_window"),(3,.0151,"near_foot_window"),
                                 (1,.009,"support_ground_contact"),(2,.506,"support_seat_contact")):
            out=v.copy()
            out[index,2]=z
            self.assertEqual(support_guard(out,sites,protected,cfg,support),reason)
        self.assertIsNone(support_guard(v,sites,protected,cfg,support))

    def test_physical_gain_requires_real_reduction(self):
        self.assertFalse(improves((2, 6, .020), (2, 6, .020), 5e-6))
        self.assertTrue(improves((2, 6, .020), (2, 6, .019), 5e-6))
        self.assertTrue(improves((2, 6, .020), (1, 4, .020), 5e-6))

    def test_frozen_guards_return_the_exact_b1_pose(self):
        from unittest.mock import patch

        q = self.q
        candidate = q.copy()
        candidate[20, 2] = .1
        m1 = q.copy()
        m1[0, 0] = .1
        v = np.array([[0., 0., .0145], [0., 0., .002], [0., 0., .5], [0., 0., .015]])
        exact = {"status": "fail", "inside_body_ids": [], "inside_cad_ids": []}
        start = (Environment(0., Collision({(20, 0): .01}, frozenset({(20, 0)})), None),
                 exact, Counter({(20, 0): 2}), {})
        clean = (Environment(0., Collision({}, frozenset()), None), exact, Counter(), {})
        b1, _ = runtime_policy()
        settings = dict(iou_width=320, iou_budget=.005, center_budget_m=.002,
                        self_depth_fail_mm=2., exact_candidates_per_pose=2)
        xyz = np.zeros((55, 3))
        sites = [(np.array([1]), .0003, "ground_contact"), (np.array([2]), .5, "seat_contact")]
        protected = [(np.array([i]), v[i, 2]) for i in (0, 3)]
        ground = (Environment(.001, clean[0].collision, None), *clean[1:])
        lower_cad = (Environment(0., Collision({(7, 1): .001}, frozenset({(7, 1)})), None),
                     exact, Counter({(7, 1): 1}), {})
        expected = [
            ("ground_deeper", ground, None, .9, .9, .9),
            ("new_cad_collision", lower_cad, None, .9, .9, .9),
            ("near_foot_window", clean, (0, .0151), .9, .9, .9),
            ("near_foot_window", clean, (3, .0151), .9, .9, .9),
            ("support_ground_contact", clean, (1, .012), .9, .9, .9),
            ("support_seat_contact", clean, (2, .510), .9, .9, .9),
            ("iou_drop_m1", clean, None, .89, .9, .894),
            ("iou_drop_b1", clean, None, .9, .89, .894),
        ]
        for reason, mesh, change, iou_b1, iou_m1, iou in expected:
            with self.subTest(reason=reason, change=change):
                v2 = v.copy()
                if change:
                    v2[change[0], 2] = change[1]
                base = "calibrated_pose.b2_physics."
                with (patch(base+"_forward", side_effect=[(v, xyz), (v, xyz), (v2, xyz)]),
                      patch(base+"_mesh_state", side_effect=[start, mesh]),
                      patch(base+"_candidate_pool", return_value=([(0., candidate)], 0)),
                      patch(base+"_support_sites", return_value=(sites, protected)),
                      patch(base+"_mean_iou", side_effect=[iou_b1, iou_m1, iou])):
                    actual, translate, rec = refine(Mock(), Mock(), q, self.t, m1, self.t,
                                                    Mock(), {}, {}, {}, settings, b1, "fixture")
                self.assertIs(actual, q)
                self.assertIs(translate, self.t)
                self.assertEqual(rec["b2_fallback_reason"], reason)
                self.assertEqual(rec["sides"]["left"]["b2_fallback_reason"], reason)
                self.assertFalse(rec["b2_applied"])

    def test_thread_budget_is_restored_even_on_exception(self):
        initial = torch.get_num_threads()
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with single_thread_cpu():
                self.assertEqual(torch.get_num_threads(), 1)
                raise RuntimeError("fixture")
        self.assertEqual(torch.get_num_threads(), initial)



class RuntimePolicyCheckoutTests(unittest.TestCase):
    def test_policy_seal_accepts_lf_and_crlf_and_rejects_content_changes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from calibrated_pose.b2_runtime import POLICY_PATH, _read_policy

        with TemporaryDirectory() as folder:
            checkout = Path(folder) / POLICY_PATH.name
            checkout.write_bytes(POLICY_PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual(_read_policy(checkout), _read_policy(POLICY_PATH))
            checkout.write_bytes(checkout.read_bytes().replace(b'"schema"', b'"tampered"'))
            with self.assertRaisesRegex(ValueError, "policy seal mismatch"):
                _read_policy(checkout)
