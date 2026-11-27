import unittest

import numpy as np

from interaction_generation.seated_wrist import free_seated_sides, wrist_local_zone


class SeatedWristTests(unittest.TestCase):
    def test_bound_palm_and_elbow_are_excluded(self):
        rail_names = {"left_armrest","right_armrest"}
        seated = {"body_part":"pelvis","role":"support"}
        self.assertEqual(free_seated_sides([seated],rail_names),(0,1))
        self.assertEqual(free_seated_sides([seated,{"body_part":"left_palm","role":"clearance"}],rail_names),(1,))
        self.assertEqual(free_seated_sides([seated,{"body_part":"right_elbow","role":"touch"}],rail_names),(0,))
        self.assertEqual(free_seated_sides([seated],{"backrest"}),())
        self.assertEqual(free_seated_sides([],rail_names),())

    def test_target_region_is_on_the_front_outer_side_of_either_thigh(self):
        thigh_point = np.array([-.1,.17,-.15])
        for side, sign in ((0,-1),(1,1)):
            low, high = wrist_local_zone(thigh_point,side)
            center = (low+high)/2
            self.assertGreater(sign*(center[0]-thigh_point[0]),0.)
            self.assertGreater(center[1],thigh_point[1])
            self.assertGreater(center[2],thigh_point[2])
            self.assertTrue(np.all(low<high))
