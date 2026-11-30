import unittest

import numpy as np

from interaction_generation.p4_nearfield import (
    FaceNeighborhood, fixed_decrease, interval_safe, skin_chord_error,
)


class P4Nearfield(unittest.TestCase):
    def setUp(self):
        self.faces = np.array([[0, 1, 2], [3, 4, 5]])
        tri = np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]])
        self.vertices = np.concatenate((tri, tri + [.001, .001, .002]))
        self.query = FaceNeighborhood(self.faces, labels=np.array([0, 1]), scopes={(0, 1)})

    def test_no_existing_intersection_is_needed_to_generate_repulsion(self):
        pairs = self.query.pairs(self.vertices, pad=.008)
        witnesses = self.query.witnesses(self.vertices, limit=4)
        self.assertEqual(pairs.tolist(), [[0, 1]])
        self.assertEqual(witnesses.pairs.tolist(), [[0, 1]])
        self.assertEqual(witnesses.residual(self.vertices[None, :]).shape, (1, 1))
        self.assertGreater(witnesses.residual(self.vertices[None, :])[0, 0], 0)

    def test_safe_endpoints_do_not_certify_a_tunnel(self):
        def frame(u):
            result = self.vertices.copy()
            result[3:, 2] -= .004*u
            return result

        self.assertFalse(interval_safe(self.query, frame, np.zeros(6), 0., 1., self.query.pairs(frame(0), pad=.008)))
        self.assertTrue(interval_safe(self.query, frame, np.zeros(6), 0., .25, self.query.pairs(frame(0), pad=.008)))

    def test_curved_motion_uses_remainder_and_actual_midpoints(self):
        def frame(u):
            v = self.vertices.copy()
            v[3:, 2] -= .012*u*(1-u)
            return v

        pairs = self.query.pairs(self.vertices, pad=.008)
        # The chord is stationary, but the actual trajectory crosses the lower plane.
        self.assertFalse(interval_safe(self.query, frame, np.r_[np.zeros(3), [.003]*3], 0., 1., pairs))

    def test_fixed_correspondence_rejects_illusory_refreshed_gain(self):
        self.assertFalse(fixed_decrease(np.array([.01]), np.array([.012])))
        self.assertTrue(fixed_decrease(np.array([.01]), np.array([.008])))
        self.assertFalse(fixed_decrease(np.array([.01]), np.array([np.nan])))

    def test_translation_has_no_chord_remainder(self):
        class EmptyRig:
            parents = np.arange(54)
            offsets = np.zeros(55)
            rest_reach = np.ones(3)
            corrective = np.zeros((3, 54))
            weights = np.full((3, 55), 1/55)
        bound = skin_chord_error(EmptyRig(), np.zeros((55, 3)))
        np.testing.assert_array_equal(bound, np.zeros(3))
