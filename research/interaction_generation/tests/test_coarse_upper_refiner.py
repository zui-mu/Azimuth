import unittest

import numpy as np

from interaction_generation.robust_refiner import _arm_frame, _coarse_upper_seed, _grouped_pairs


class CoarseUpperTests(unittest.TestCase):
    def test_copy_is_local_to_parent_and_keeps_foundation(self):
        base = np.zeros((55,3))
        coarse = np.ones((55,3))
        q = _coarse_upper_seed(base,coarse)
        np.testing.assert_array_equal(q[[0,1,2,3,6,9,10,11]],base[[0,1,2,3,6,9,10,11]])
        np.testing.assert_array_equal(q[[13,14,16,17,18,19,20,21]],coarse[[13,14,16,17,18,19,20,21]])

    def test_torso_alignment_does_not_depend_on_world_yaw(self):
        from scipy.spatial.transform import Rotation
        from interaction_generation.pose_priors import body_axes

        body = np.zeros((1,55,3))
        body[0,12] = [0,0,1]
        body[0,[16,17]] = [[-.2,0,.95],[.2,0,.95]]
        body[0,[18,19]] = [[-.27,.1,.72],[.23,.22,.75]]
        body[0,[20,21]] = [[-.33,.4,.78],[.32,.43,.79]]
        rotated = Rotation.from_euler("z",68,degrees=True).apply(body.reshape(-1,3)).reshape(body.shape)
        for a,b in zip(_arm_frame(body),_arm_frame(rotated),strict=True):
            np.testing.assert_allclose(a,b,atol=1e-12)
        self.assertTrue(np.isfinite(body_axes(body)).all())

    def test_heavy_elbow_group_cannot_drop_a_foot_group(self):
        triangles = np.arange(53*3).reshape(-1,3)
        mesh = np.tile(np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),(53,1))
        pairs = [[i,i+1] for i in range(50)]+[[51,52]]
        labels = np.r_[np.full(51,19),11,11]
        chosen,group_weights = _grouped_pairs(mesh,triangles,pairs,labels,8)
        self.assertIn((51,52),map(tuple,chosen))
        self.assertEqual(len(group_weights),8)
