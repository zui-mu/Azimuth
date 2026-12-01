"""Finite occluded-segment completion and independent conflict branches."""

import json
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from azimuth.body import JOINT_COUNT, MODEL_TO_CHAIR, BodyModel
from interaction_generation import occlusion_limb_completer as completer


CHAINS = {
    "left_forearm": (16, 18, 20),
    "right_forearm": (17, 19, 21),
    "left_shin": (1, 4, 7),
    "right_shin": (2, 5, 8),
}


class Skeleton(BodyModel):
    """Real joint-only FK on known segment lengths without licensed mesh data."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        parents = [0] * (JOINT_COUNT - 1)
        rest = torch.zeros(JOINT_COUNT, 3)
        for side, sign in enumerate((1, -1)):
            shoulder, elbow, wrist = 16 + side, 18 + side, 20 + side
            hip, knee, ankle = 1 + side, 4 + side, 7 + side
            rest[[shoulder, elbow, wrist], 0] = sign * torch.tensor([.2, .5, .75])
            rest[[shoulder, elbow, wrist], 1] = .45
            rest[[hip, knee, ankle], 0] = sign * .1
            rest[[hip, knee, ankle], 1] = torch.tensor([0., -.4, -.8])
            for parent, child in ((shoulder, elbow), (elbow, wrist), (hip, knee), (knee, ankle)):
                parents[child - 1] = parent
        self.parents = tuple(parents)
        self.rest_joints = rest
        self.joint_offsets = rest[1:] - rest[parents]
        self.model_to_chair = torch.from_numpy(MODEL_TO_CHAIR.copy())


class RecordedVerifier:
    """Return controlled full-certificate statuses in candidate order."""

    def __init__(self, outcomes=()):
        self.outcomes = outcomes
        self.calls = []

    def evaluate(self, q, t, cad, contacts):
        index = len(self.calls)
        self.calls.append((q.copy(), t.copy(), cad, tuple(contacts)))
        mesh, self_mesh, natural = self.outcomes[index] if index < len(self.outcomes) else ('pass',) * 3
        return dict(status="fail", cad={"status": mesh}, self_intersection={"status": self_mesh},
                    checks=dict(geometry="fail", contacts="fail", support="fail", naturalness=natural),
                    support={"status": "fail"}, naturalness={"status": natural}, contacts=[],
                    ground_min_mm=-1., timing_s={})


class LimbCompletionTests(unittest.TestCase):
    def setUp(self):
        self.body = Skeleton()
        self.q = np.zeros((55, 3), dtype=np.float32)
        self.t = np.array([.2, .9, -.15], dtype=np.float32)
        self.cad = object()

    def joints(self, q):
        _, joints = self.body(torch.from_numpy(q), torch.from_numpy(self.t), mesh=False)
        return joints.numpy()

    def test_all_four_limbs_keep_fk_length_and_proximal_pose(self):
        self.q[0] = [.08, .5, -.1]
        for limb, (proximal, hinge, endpoint) in CHAINS.items():
            with self.subTest(limb=limb):
                q = self.q.copy()
                q[proximal] = [.2, -.1, .3]
                initial = self.joints(q)
                verifier = RecordedVerifier()
                status, selected, receipts = completer.complete_limb(
                    self.body, self.cad, q, self.t, limb, verifier=verifier)
                self.assertEqual(status, "completed")
                self.assertEqual(len(receipts), len(verifier.calls))
                self.assertIn(len(receipts), (2, 3))
                self.assertEqual(sum(row['selected'] for row in receipts), 1)
                json.dumps(receipts, allow_nan=False)
                other = np.arange(55) != hinge
                unique = set()
                for candidate, translation, cad, _ in verifier.calls:
                    np.testing.assert_array_equal(candidate[other], q[other])
                    np.testing.assert_array_equal(translation, self.t)
                    self.assertIs(cad, self.cad)
                    moved = self.joints(candidate)
                    np.testing.assert_array_equal(moved[[proximal, hinge]], initial[[proximal, hinge]])
                    self.assertAlmostEqual(np.linalg.norm(moved[endpoint] - moved[hinge]),
                                           .25 if endpoint >= 20 else .4, places=6)
                    self.assertLessEqual(np.linalg.norm(candidate[hinge] - q[hinge]), np.deg2rad(45.) + 1e-6)
                    unique.add(tuple(candidate[hinge]))
                self.assertEqual(len(unique), len(receipts))
                np.testing.assert_array_equal(selected, q)
                np.testing.assert_array_equal(q[hinge], self.q[hinge])

    def test_forward_candidate_can_win_despite_support_and_contact_failure(self):
        verifier = RecordedVerifier([('fail', 'pass', 'pass')])
        contacts = ({"body_part": "left_palm", "surface": "table", "role": "support"},)
        result = completer.complete_limb(self.body, self.cad, self.q, self.t, "left_forearm",
                                         verifier=verifier, contacts=iter(contacts))
        self.assertEqual(result.status, "completed")
        selected = next(row for row in result.receipts if row['selected'])
        self.assertEqual(selected['proposal'], 'forward')
        self.assertEqual(selected['checks']['support'], 'fail')
        self.assertEqual(selected['checks']['contacts'], 'fail')
        self.assertGreater(self.joints(result.q)[20, 1], self.joints(self.q)[20, 1] + .1)
        self.assertTrue(all(edges == contacts for _, _, _, edges in verifier.calls))

    def test_self_intersection_and_naturalness_are_independent_refusal_gates(self):
        verifier = RecordedVerifier([('pass', 'uncertain', 'pass'), ('pass', 'pass', 'fail'),
                                     ('pass', 'not_checked', 'pass')])
        result = completer.complete_limb(self.body, self.cad, self.q, self.t, "left_forearm", verifier=verifier)
        self.assertEqual(result.status, "unresolved")
        self.assertIsNone(result.q)
        self.assertFalse(any(row['selected'] for row in result.receipts))

    def test_invisible_core_limb_never_completes_even_with_a_passable_pose(self):
        verifier = RecordedVerifier()
        result = completer.complete_limb(self.body, self.cad, self.q, self.t, "left_forearm",
                                         core=True, verifier=verifier)
        self.assertEqual(result.status, "need_more_views")
        self.assertIsNone(result.q)
        self.assertEqual(verifier.calls, [])

    def test_invisible_core_limb_returns_before_reading_geometry_or_pose(self):
        result = completer.complete_limb(None, None, None, None, "right_shin", core=True)
        self.assertEqual(result.status, "need_more_views")
        self.assertIsNone(result.q)
        self.assertEqual(result.receipts[0]['reason'], 'invisible_core_limb')

    def test_later_candidate_wins_when_rotation_is_smaller(self):
        self.q[16, 1] = np.deg2rad(20.)
        self.q[16, 2] = np.deg2rad(-65.)
        self.q[18, 1] = np.deg2rad(-30.)
        verifier = RecordedVerifier([('fail', 'pass', 'pass')])
        result = completer.complete_limb(self.body, self.cad, self.q, self.t, "left_forearm", verifier=verifier)
        self.assertEqual(len(result.receipts), 3)
        self.assertEqual([row['proposal'] for row in result.receipts if row['selected']], ['down'])
        delta = Rotation.from_rotvec(result.q[18]).inv() * Rotation.from_rotvec(self.q[18])
        self.assertLess(delta.magnitude(), np.deg2rad(30.))

    def test_readonly_native_inputs_are_supported(self):
        q = self.q.astype(np.float64)
        t = self.t.copy()
        q.flags.writeable = t.flags.writeable = False
        result = completer.complete_limb(self.body, self.cad, q, t, 'left_shin', verifier=RecordedVerifier())
        np.testing.assert_array_equal(result.q, q)

    def test_near_the_edit_bound_still_tries_distinct_bends(self):
        self.q[4, 2] = np.deg2rad(44.999)
        verifier = RecordedVerifier()
        result = completer.complete_limb(self.body, self.cad, self.q, self.t, 'left_shin', verifier=verifier)
        self.assertEqual(len(result.receipts), 2)
        first, second = [q[4] for q, _, _, _ in verifier.calls]
        self.assertGreater(np.linalg.norm(first - second), 1e-4)
        self.assertTrue(all(row['joint_rotation_delta_rad'] <= np.deg2rad(45.) + 1e-6
                            for row in result.receipts))

    def test_non_anatomical_start_beyond_bound_has_no_selected_pose(self):
        self.q[4, 2] = np.deg2rad(100.)
        verifier = RecordedVerifier()
        result = completer.complete_limb(self.body, self.cad, self.q, self.t, "left_shin", verifier=verifier)
        self.assertEqual(result.status, "unresolved")
        self.assertIsNone(result.q)
        self.assertEqual(verifier.calls, [])
        self.assertEqual(result.receipts[0]['reason'], 'no_bounded_anatomical_candidate')


class ConflictRouteTests(unittest.TestCase):
    def test_routes_copy_only_one_hinge_from_each_independent_alternative(self):
        base = np.zeros((55, 3))
        left = np.ones_like(base) * .2
        right = np.ones_like(base) * .3
        shins = np.ones_like(base) * .4
        poses = completer.route_conflicts(base, iter([("left_forearm", left), ("right_forearm", right),
                                                    ("left_shin", shins), ("right_shin", shins)]))
        self.assertEqual(len(poses), 3)
        for q, hinge, value in zip(poses, (18, 19, 4), (.2, .3, .4), strict=True):
            expected = np.zeros_like(base)
            expected[hinge] = value
            np.testing.assert_array_equal(q, expected)
        poses[0][18] = 0
        np.testing.assert_array_equal(base, np.zeros_like(base))
        np.testing.assert_array_equal(left, np.full_like(base, .2))

    def test_skips_noops_and_duplicates_without_spending_limit(self):
        base = np.zeros((55, 3), dtype=int)
        alternative = np.full((55, 3), .35)
        routes = completer.route_conflicts(base, [('left_shin', base), ('left_shin', alternative),
                                          ('left_shin', alternative.copy()), ('right_shin', alternative)], limit=2)
        self.assertEqual(len(routes), 2)
        np.testing.assert_array_equal(routes[0][4], [.35, .35, .35])
        np.testing.assert_array_equal(routes[1][5], [.35, .35, .35])
        self.assertEqual(completer.route_conflicts(base, iter(()), limit=0), ())


class OriginalMeshCompletionTests(unittest.TestCase):
    def test_default_verifier_checks_original_cad_and_body_mesh_without_support(self):
        from interaction_generation.body import ShapeBodyModel
        from interaction_generation.geometry import OriginalMesh
        from test_geometry import box

        default = Path(__file__).resolve().parents[3] / "model/smplx/SMPLX_NEUTRAL.npz"
        path = Path(os.environ.get('AZIMUTH_SMPLX_PATH', default))
        if not path.is_file():
            self.skipTest('Official local SMPL-X neutral template is required.')
        body = ShapeBodyModel(path, [1.5, -1., .5, 0., 0., 0., 0., 0., 0., 0.])
        cad = OriginalMesh(*box([3., 3., .0], [4., 4., 1.]), {})
        q = np.zeros((55, 3), dtype=np.float32)
        t = np.array([0., 1.25, 0.], dtype=np.float32)
        result = completer.complete_limb(body, cad, q, t, 'right_forearm')
        self.assertEqual(result.status, 'completed')
        selected = next(row for row in result.receipts if row['selected'])
        self.assertEqual(selected['checks']['cad'], 'pass')
        self.assertEqual(selected['checks']['self_intersection'], 'pass')
        self.assertEqual(selected['checks']['support'], 'uncertain')
        _, joints = body(torch.from_numpy(result.q), torch.from_numpy(t), mesh=False)
        self.assertAlmostEqual(selected['segment_length_m'], (joints[21] - joints[19]).norm().item(), places=6)
