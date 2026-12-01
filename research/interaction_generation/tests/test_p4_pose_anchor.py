import unittest

import numpy as np

from interaction_generation.p4_pose_anchor import FreeArmAnchor, free_arm_sides


def joints():
    pose = np.zeros((55, 3))
    pose[12] = [0, 0, 2]
    pose[16:18] = [[-1, 0, 2], [1, 0, 2]]
    pose[18:20] = [[-1, 0, 1], [1, 0, 1]]
    pose[20:22] = [[-1, 1, 1], [1, 1, 1]]
    return pose


class FreeArmSelectionTest(unittest.TestCase):
    def test_palm_and_elbow_contacts_exclude_only_the_declared_arm(self):
        for contact, free in (
            ({"body_part": "left_palm", "role": "touch"}, (1,)),
            ({"body_part": "right_palm", "role": "support"}, (0,)),
            ({"body_part": "right_elbow", "role": "clearance"}, (0,)),
        ):
            with self.subTest(contact=contact):
                self.assertEqual(free_arm_sides([contact], ()), free)

    def test_unknown_and_non_arm_contacts_leave_both_arms_free(self):
        contacts = [{"body_part": "left_palm", "role": "unknown"},
                    {"body_part": "left_sole", "role": "support"}]
        self.assertEqual(free_arm_sides(contacts, {0, 1, 12}), (0, 1))

    def test_collision_on_collar_arm_or_finger_excludes_the_correct_side(self):
        for labels, free in (({13}, (1,)), ({19}, (0,)), ({25, 39}, (1,)),
                             ({40, 54}, (0,)), ({20, 54}, ())):
            with self.subTest(labels=labels):
                self.assertEqual(free_arm_sides([], labels), free)


class FreeArmAnchorTest(unittest.TestCase):
    def test_rigid_motion_and_uniform_length_change_leave_directions_anchored(self):
        seed = joints()
        anchor = FreeArmAnchor.from_seed(seed)
        rotation = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        moved = 1.2 * (seed @ rotation.T) + [2., -1., .6]
        np.testing.assert_allclose(anchor.residual(np.stack((seed, moved)), (0, 1)),
                                   np.zeros((2, 12)), atol=1e-12)

    def test_residual_penalizes_local_direction_drift_in_both_segments(self):
        seed = joints()
        anchor = FreeArmAnchor.from_seed(seed)
        moved = seed.copy()
        moved[18] = [-2, 0, 2]
        moved[20] = [-2, 0, 1]
        np.testing.assert_allclose(anchor.residual(moved, (0,)),
                                   [[-.06, 0., .06, 0., -.075, -.075]])
        np.testing.assert_array_equal(anchor.residual(moved, (1,)), np.zeros((1, 6)))

    def test_no_free_arms_add_no_residual_columns(self):
        seed = joints()
        anchor = FreeArmAnchor.from_seed(seed)
        self.assertEqual(anchor.residual(np.stack((seed, seed)), ()).shape, (2, 0))
