import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from interaction_generation.coarse_surface_hands import _coarse_pole, _shoulder_twists, candidates


class CoarsePoleTest(unittest.TestCase):
    def test_elbow_radial_direction_transfers_between_torso_frames(self):
        coarse = np.array([[1., 2., 3.], [2., 4., 2.], [3., 2., 3.]])
        coarse_frame = Rotation.from_euler("z", 43, degrees=True).as_matrix()
        base_frame = Rotation.from_euler("y", 22, degrees=True).as_matrix()
        np.testing.assert_allclose(
            _coarse_pole(coarse, coarse_frame, base_frame),
            base_frame @ coarse_frame.T @ (np.array([0., 2., -1.]) / np.sqrt(5)),
        )

    def test_shoulder_twist_holds_elbow_position_and_forearm_rotation(self):
        pose = np.zeros((55, 3))
        pose[16] = [.3, -.5, .4]
        pose[18] = [.1, .2, .7]
        rest = np.zeros((55, 3))
        rest[18] = [.2, -.03, .04]
        upper, lower = Rotation.from_rotvec(pose[[16, 18]])
        twists = list(_shoulder_twists(pose, 0, rest))
        self.assertTrue(any(angle != 0 for angle, _ in twists))
        for angle, candidate in twists:
            with self.subTest(angle=angle):
                new_upper, new_lower = Rotation.from_rotvec(candidate[[16, 18]])
                np.testing.assert_allclose(new_upper.apply(rest[18]), upper.apply(rest[18]))
                np.testing.assert_allclose((new_upper * new_lower).as_matrix(), (upper * lower).as_matrix())
                np.testing.assert_array_equal(candidate[20:], pose[20:])


class CertificateYieldTest(unittest.TestCase):
    def test_rejected_fallback_is_opt_in_capped_and_ranked(self):
        base = np.zeros((55, 3), dtype=np.float32)
        body = SimpleNamespace(rest_joints=torch.zeros(55, 3))
        t = np.zeros(3, dtype=np.float32)
        contacts = [
            dict(body_part="left_palm", surface="rail", role="touch"),
            dict(body_part="right_palm", surface="rail", role="touch"),
        ]

        def arm_options(body, verifier, cad, edge, *_):
            side = contacts.index(edge)
            for length in (3, 1, 2):
                pose = base.copy()
                pose[16 + side, 0] = length
                yield float(length), pose, {"body_part": edge["body_part"]}

        def evaluate(q, t, cad, graph, **kwargs):
            count = int(q[16:18, 0].sum())
            return dict(status="fail", support={"status": "pass"}, ground_min_mm=1.,
                        contacts=[dict(edge, status="pass") for edge in graph],
                        cad=dict(status="pass", surface_pair_count=0, inside_body_vertices=0,
                                 inside_cad_vertices=0),
                        checks=dict(contacts="pass", support="pass", naturalness="pass"),
                        self_intersection=dict(new_pair_count=count, new_pairs=[[0, 1]] * count,
                                               new_label_pairs=[[9, 16]] * count))

        verifier = SimpleNamespace(evaluate=evaluate)
        module = "interaction_generation.coarse_surface_hands"

        def skip_cleanup(body, verifier, cad, contacts, q, t, report, base_q, sides):
            return q, report, []

        with (patch(module + "._decode", return_value=(None, None)),
              patch(module + "._world_rotations"), patch(module + "._arm_options", side_effect=arm_options),
              patch(module + "._repair_shoulders", side_effect=skip_cleanup),
              patch(module + "._screen_options", side_effect=lambda options, *_: options)):
            args = body, verifier, object(), contacts, base, t, base
            self.assertEqual(list(candidates(*args)), [])
            returned = list(candidates(*args, include_rejected=True))
        paired_lengths = [int(q[16:18, 0].sum()) for q, _ in returned]
        self.assertEqual(paired_lengths, [2, 3])
        self.assertTrue(all(metadata["certificate"]["status"] == "fail" for _, metadata in returned))


if __name__ == "__main__":
    unittest.main()
