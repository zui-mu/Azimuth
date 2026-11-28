import unittest

import numpy as np

from interaction_generation.seated_bridge import UpperBodyModel, _seated_support


class SeatedBridgeTests(unittest.TestCase):
    def test_optimizable_rows_and_dummy_translation_never_move_lower_body(self):
        model = UpperBodyModel.__new__(UpperBodyModel)
        model.q = np.arange(165, dtype=float).reshape(55, 3)
        model.t = np.array([.1, .2, .3])
        model.lower_count = 2
        model.rotation_ids = np.array([[13, 2], [19, 0]])
        pose, translation = model.unpack(np.ones((3, 5)))
        np.testing.assert_array_equal(translation, np.repeat(model.t[None], 3, axis=0))
        changed = np.flatnonzero(np.any(pose[0] != model.q, axis=1)).tolist()
        self.assertEqual(changed, [13, 19])

    def test_layered_path_requires_a_seat_and_two_ground_supports(self):
        edges = [dict(body_part=part, surface=surface, role="support")
                 for part, surface in (("pelvis", "seat"), ("left_sole", "ground"), ("right_sole", "ground"))]
        hand = dict(body_part="left_palm", surface="left_thigh", role="touch")
        self.assertEqual(_seated_support([*edges, hand]), edges)
        self.assertIsNone(_seated_support(edges[:2]))
        self.assertIsNone(_seated_support([*edges, {**hand, "role": "support"}]))
