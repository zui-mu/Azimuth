"""Analytic controls for the finite palm patch, arm shell and observation weighting."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from interaction_generation import p8a_reach as reach


class WristPatchControls(unittest.TestCase):
    def patch(self, *, lo=(-1., -1.), hi=(1., 1.), anchor=(0., 0.), radius=1.,
              requested=(0., 0.), shoulder=(0., 0., 0.), offset=(0., 0., 0.), lengths=(.3, .3)):
        return reach._wrist_patch(np.array(lo), np.array(hi), np.array(anchor), radius,
                                  np.array(requested), 0., np.array(shoulder),
                                  np.array(offset), np.array(lengths))

    def test_shell_crosses_patch_even_when_center_and_all_corners_miss(self):
        # All corners lie outside maximum reach and the centre lies inside the flexion hole.
        hit, r = self.patch(lo=(-.6, -.05), hi=(.6, .05))
        self.assertTrue(r['feasible'])
        self.assertAlmostEqual(r['distance_min_m'], 0.)
        self.assertAlmostEqual(r['distance_max_m'], np.hypot(.6, .05))
        self.assertAlmostEqual(np.linalg.norm(hit), .6*np.cos(np.deg2rad(55)), places=7)
        self.assertGreater(r['selection_move_mm'], 300.)

    def test_side_lengths_and_rotated_palm_offset_change_shell_membership(self):
        args = dict(lo=(.90, -.1), hi=(1.1, .1), anchor=(1., 0.), radius=.05,
                    requested=(1., 0.), offset=(.45, 0., -.05))
        hit, yes = self.patch(**args, lengths=(.35, .3))
        self.assertTrue(yes['feasible'])
        np.testing.assert_allclose(hit, [1., 0., 0.])
        self.assertFalse(self.patch(**args, lengths=(.17, .16))[1]['feasible'])
        self.assertFalse(self.patch(**{**args, 'offset': (0., 0., 0.)}, lengths=(.35, .3))[1]['feasible'])

    def test_slide_disk_clips_rectangle_and_can_make_patch_empty(self):
        args = dict(lo=(.4, .3), hi=(.9, .8), anchor=(0., 0.))
        self.assertEqual(self.patch(**args, radius=.49)[1]['reason'], 'empty_slide_patch')
        point, tangent = self.patch(**args, radius=.5)
        self.assertTrue(tangent['feasible'])
        self.assertAlmostEqual(tangent['distance_min_m'], .5)
        self.assertAlmostEqual(tangent['distance_max_m'], .5)
        np.testing.assert_allclose(point, [.4, .3, 0.], atol=1e-8)
        self.assertEqual(self.patch(radius=.12)[1]['reason'], 'entire_patch_too_close')

    def test_protocol_has_24_distinct_coupled_designs_and_is_json(self):
        designs = reach.protocol()['designs']
        self.assertEqual(len(designs), 24)
        self.assertEqual(len({json.dumps(d, sort_keys=True) for d in designs}), 24)
        self.assertGreaterEqual(len({d['requested_tilt_deg'] for d in designs}), 4)
        self.assertGreater(len({d['swivel_deg'] for d in designs}), 1)
        self.assertEqual(reach.protocol(), reach.protocol())

    def test_fixed_furniture_can_become_reachable_after_shoulder_tilts_forward(self):
        args = dict(lo=(.6, -.1), hi=(1., .1), anchor=(.7, 0.), radius=.05)
        self.assertFalse(self.patch(**args, shoulder=(0., 0., .3))[1]['feasible'])
        self.assertTrue(self.patch(**args, shoulder=(.25, 0., .23))[1]['feasible'])

    def test_both_ends_of_shell_have_distinct_positive_penalties(self):
        for distance, near, far in ((.08,True,False),(.45,False,False),(.88,False,True)):
            with self.subTest(distance=distance):
                _,r = self.patch(anchor=(distance,0.), requested=(distance,0.), radius=0.)
                expected_near = max(0.,.6*np.cos(np.deg2rad(55))-distance)
                expected_far = max(0.,distance-.6*np.cos(np.deg2rad(7.5)))
                self.assertAlmostEqual(r['near_penalty_mm'],1000*expected_near)
                self.assertAlmostEqual(r['far_penalty_mm'],1000*expected_far)
                self.assertEqual(r['target_lower_margin_m'] < 0,near)
                self.assertEqual(r['target_upper_margin_m'] < 0,far)

    def test_swivel_rotates_elbow_at_fixed_shoulder_wrist_and_bone_lengths(self):
        body = SimpleNamespace(parents=(0,)*54)
        hand = SimpleNamespace(finger_rotvecs=np.zeros((15,3)))
        rest = np.zeros((55,3))
        rest[18,0],rest[20,0] = .32,.60
        frames = np.tile(np.eye(3),(55,1,1))
        shoulder = np.array([.1,.25,.75])
        target = shoulder+[.4,.1,-.12]
        joints = rest+shoulder
        bends = []
        for swivel in (-30.,30.):
            q = np.zeros((55,3))
            _,axis = reach._arm_pose(body,q,frames,joints,rest,0,hand,np.eye(3),target,
                                      np.array([0.,1.,0.]),np.array([1.,0.,0.]),swivel,{}, {})
            upper,lower = Rotation.from_rotvec(q[[16,18]]).as_matrix()
            elbow = shoulder+upper@(rest[18]-rest[16])
            wrist = elbow+upper@lower@(rest[20]-rest[18])
            np.testing.assert_allclose(wrist,target,atol=1.e-8)
            self.assertAlmostEqual(np.linalg.norm(elbow-shoulder),.32)
            self.assertAlmostEqual(np.linalg.norm(wrist-elbow),.28)
            bend=elbow-shoulder
            bends.append(bend-(bend@axis)*axis)
        np.testing.assert_allclose(Rotation.from_rotvec(np.pi/3*axis).apply(bends[0]),bends[1],atol=1.e-8)

    def test_unstable_loo_and_missing_loo_do_not_gain_full_view_weight(self):
        views = ('a', 'b', 'c')
        def weight(drifts):
            return reach._loo({'leave_one_out_drift_mm': dict(zip(views, drifts))}, views)['reliability']
        self.assertEqual(weight([0, 0, 0]), 1.)
        self.assertLess(weight([180, 0, 0]), weight([None, None, None]))
        self.assertLess(weight([0, 0, None]), 1.)


class RuntimePoolControl(unittest.TestCase):
    def test_pool_is_reproducible_and_its_wrist_receipts_describe_returned_fk(self):
        from interaction_generation.body import ShapeBodyModel
        from interaction_generation.geometry import OriginalMesh
        from interaction_generation.p5b_route_a import joints_only
        from interaction_generation.solver_core import sample_atlas

        path = Path(os.environ.get('AZIMUTH_SMPLX_PATH', 'model/smplx/SMPLX_NEUTRAL.npz'))
        if not path.is_file():
            self.skipTest('Runtime control requires the local SMPL-X template.')
        body = ShapeBodyModel(path, [.2, -.4]+[0.]*8)
        cad = OriginalMesh([[-.5,.2,.95],[.5,.2,.95],[.5,.8,.95],[-.5,.8,.95]],
                           [[0,1,2],[0,2,3]], {'table_top': [0,1]})
        atlas = sample_atlas(body)
        graph = [dict(body_part=part, role='support', surface=surface, samples=atlas[part])
                 for side in ('left','right') for part,surface in
                 ((side+'_sole','ground'), (side+'_palm','table_top'))]
        q = np.zeros((55,3), np.float32)
        t = np.zeros(3, np.float32)
        points = {i:dict(point_m=np.array([(-1)**i*.2,.30,1.+.1*(9-i)],np.float32),support=['a','b'])
                  for i in range(5,11)}
        cameras = [dict(id=v,K=np.diag([200.,200.,1.]),R=np.eye(3),t=[0.,0.,3.],width=480,height=320)
                   for v in ('a','b','c')]
        obs = {c['id']:(np.zeros((17,2),np.float32),np.ones(17,np.float32),None) for c in cameras}
        obs['c'][1][9] = 0.
        consistency = {'left_wrist':dict(leave_one_out_drift_mm={'a':140.,'b':None,'c':0.})}
        context = [graph,points,cameras,obs,consistency]
        first = reach.propose(body,cad,q,t,*context)
        replay = json.loads(json.dumps(context,default=lambda value:value.tolist()))
        second = reach.propose(body,cad,q.tolist(),t.tolist(),*replay)
        self.assertEqual(len(first),24)
        self.assertTrue(any(f['domain_admissible'] for _,_,f in first))
        self.assertEqual(np.count_nonzero(q)+np.count_nonzero(t),0)
        for (pose, trans, f), (other, other_t, g) in zip(first, second, strict=True):
            np.testing.assert_array_equal(pose,other)
            np.testing.assert_array_equal(trans,other_t)
            self.assertEqual(json.dumps(f,allow_nan=False),json.dumps(g,allow_nan=False))
            self.assertNotIn('left_wrist',f['view_residuals_px']['c'])
            self.assertNotIn('geometry_proven_excluded',f)
            self.assertLess(abs(f['actual_tilt_deg']-f['requested_tilt_deg']),1.)
            j = joints_only(body,pose,trans)
            for i, side in enumerate(('left','right')):
                arm = f['arms'][side]
                np.testing.assert_allclose(arm['actual_wrist_m'],j[20+i],atol=2.e-6)
                d = np.linalg.norm(j[20+i]-j[16+i])
                self.assertAlmostEqual(arm['actual_shoulder_wrist_distance_m'],d,places=6)
                self.assertAlmostEqual(arm['actual_lower_margin_m'],d-arm['radius_min_m'],places=6)
                self.assertAlmostEqual(arm['actual_upper_margin_m'],arm['radius_max_m']-d,places=6)
                if arm['feasible']:
                    np.testing.assert_allclose(arm['target_wrist_m'],j[20+i],atol=2.e-6)
                    self.assertLessEqual(arm['slide_mm'],80.00001)
