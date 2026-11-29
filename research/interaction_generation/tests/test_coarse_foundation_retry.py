import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from interaction_generation.coarse_foundation_retry import _contact_window, retry_foundation


def certificate(status):
    return {
        "status": status,
        "checks": dict(geometry=status, contacts="pass", support="pass", naturalness="pass"),
        "cad": dict(status=status, surface_pair_count=int(status == "fail"),
                    inside_body_vertices=0, inside_cad_vertices=0),
        "self_intersection": dict(new_pair_count=0),
        "contacts": [],
        "ground_min_mm": 1.,
    }


class RetryTests(unittest.TestCase):
    def test_contact_window_requires_enough_exterior_samples(self):
        points = np.zeros((3, 20, 3))
        closest = np.zeros((20, 3))
        normals = np.broadcast_to([0., 0., 1.], closest.shape)
        points[:, :, 2] = .02
        points[0, :4, 2] = .004
        points[1, :2, 2] = .004
        points[1, 2:4, 2] = -.004
        points[2, :2, 2] = .004
        residual = _contact_window(points, closest, normals, {"max_gap_m": .01})
        np.testing.assert_allclose(residual[0], 0.)
        self.assertGreater(np.linalg.norm(residual[1]), 0.)
        self.assertGreater(np.linalg.norm(residual[2]), 0.)

    def test_preserves_an_existing_exact_pass_by_identity(self):
        candidate = np.zeros((55, 3)), np.zeros(3), certificate("pass")
        returned, trace = retry_foundation(
            None, None, (), *candidate[:2], candidate, make_problem=None,
        )
        self.assertIs(returned, candidate)
        self.assertEqual(trace, [])

    def test_a_local_solve_cannot_bypass_exact_failure_or_pose_limit(self):
        q, t = np.zeros((55, 3)), np.zeros(3)
        failure = certificate("fail")
        passed = certificate("pass")
        candidate = q, t, failure
        exact_q = q.copy()
        calls = []
        cad = SimpleNamespace(closed=True)
        bearing = [{"role": "support", "surface": "ground"}]

        def make_problem(cq, ct, report, *, directional):
            return SimpleNamespace(solve=lambda steps: (exact_q.copy(), t.copy(), 0.))

        def evaluate(nq, nt, mesh, contacts):
            self.assertIs(mesh, cad)
            self.assertIs(contacts, bearing)
            calls.append(float(np.rad2deg(nq[3, 0])))
            return passed if nq[3, 0] else failure

        verifier = SimpleNamespace(evaluate=evaluate)
        # Perfect optimizer cost with an exact failure, then an exact pass
        # outside the per-joint limit, then a pass inside the limit.
        for angle, should_accept in ((0., False), (25., False), (24., True)):
            with self.subTest(angle=angle):
                exact_q[3, 0] = np.deg2rad(angle)
                calls.clear()
                with patch("interaction_generation.coarse_foundation_retry._solve_staged",
                           side_effect=lambda problem, report, weight, budget: problem.solve(1)):
                    returned, trace = retry_foundation(
                        verifier, cad, bearing, q, t, candidate, make_problem=make_problem,
                    )
                self.assertGreater(len(trace), 0)
                self.assertLessEqual(len(calls), 6)
                if should_accept:
                    self.assertIs(returned[2], passed)
                    self.assertAlmostEqual(np.rad2deg(returned[0][3, 0]), 24.)
                else:
                    self.assertIsNone(returned)
