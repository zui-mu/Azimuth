import unittest

import numpy as np

from interaction_generation.pose_priors import shoulder_metrics, supportive_posture_residual
from interaction_generation.solver_core import natural_residual


def person():
    joints = np.zeros((1,55,3))
    joints[0,0] = [0.,0.,.9]
    joints[0,[1,2]] = [[-.09,0.,.8],[.09,0.,.8]]
    joints[0,[4,5]] = [[-.095,.1,.46],[.095,.1,.46]]
    joints[0,[7,8]] = [[-.1,0.,.09],[.1,0.,.09]]
    joints[0,12] = [0.,.16,1.4]
    joints[0,[16,17]] = [[-.18,.14,1.37],[.18,.14,1.37]]
    return joints


class RepairPoseTests(unittest.TestCase):
    def test_close_to_side_and_flex_is_preferred(self):
        relaxed = person()
        relaxed[0,[18,19,20,21]] = [[-.27,.25,1.13],[.27,.25,1.13],
                                     [-.34,.46,.95],[.34,.46,.95]]
        spaced = relaxed.copy()
        spaced[0,[18,19,20,21]] = [[-.43,.14,1.33],[.43,.14,1.33],
                                   [-.68,.14,1.32],[.68,.14,1.32]]
        q = np.zeros((1,55,3))
        self.assertLess(np.linalg.norm(natural_residual(q,relaxed,set())),
                        np.linalg.norm(natural_residual(q,spaced,set())))

    def test_supporting_elbows_down_and_back_are_preferred(self):
        good = person()
        good[0,[18,19,20,21]] = [[-.27,.21,1.10],[.27,.22,1.10],
                                  [-.24,.46,1.04],[.24,.44,1.04]]
        bad = good.copy()
        bad[0,[18,19]] = [[-.43,.17,1.36],[.43,.17,1.36]]
        q = np.zeros((1,55,3))
        active = {"left_palm","right_palm"}
        self.assertLess(np.linalg.norm(natural_residual(q,good,active)),
                        np.linalg.norm(natural_residual(q,bad,active)))
        self.assertLess(shoulder_metrics(good)[0]["max_elbow_outboard_mm"],
                        shoulder_metrics(bad)[0]["max_elbow_outboard_mm"])

    def test_table_prior_distinguishes_side_bend_and_knee_deep_flexion(self):
        j = person()
        q = np.zeros((1,55,3))
        q[:,[4,5],0] = .30
        twisted = q.copy()
        twisted[:,[4,5],0] = 1.10
        skewed = j.copy()
        skewed[:,12,0] += .19
        self.assertLess(np.linalg.norm(supportive_posture_residual(q,j)),
                        np.linalg.norm(supportive_posture_residual(twisted,skewed)))
