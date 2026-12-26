"""Geometry and input contracts with synthetic, label-free sensor data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import numpy as np
from scipy.spatial.transform import Rotation
from azimuth.general import consistency, cp2, fitting, g1, optics, pipeline


class General(unittest.TestCase):
    def setUp(self):
        self.pts = np.array([[sign*w, 0., z] for w,z in [
            (.22,.6),(.27,.32),(.32,.07),(.11,0),(.12,-.42),(.13,-.84)
        ] for sign in [1,-1]])
        self.cams = [g1.Camera(str(i),np.array([[800,0,320],[0,800,240],[0,0,1]]),
                     np.eye(3),np.array([i,0.,4]),640,480) for i in [-1,0,1]]
        self.uv = np.array([[c.project(x)[0] for x in self.pts] for c in self.cams])
        self.w = np.ones((3,12))

    def raw(self):
        return g1.ObservationContract.identity(self.cams,self.uv,self.w,self.w>0)

    def test_camera(self):
        row = vars(self.cams[0]).copy()
        v = optics.WorkView.create(row)
        np.testing.assert_allclose(v.pixels(self.uv[0]),self.uv[0]*optics.FOCAL/800)
        with self.assertRaises(ValueError):
            optics.WorkView.create(dict(row,distortion=[1,0,0,0]))

    def test_binding(self):
        self.assertEqual(list(g1.JOINT_IDS),[16,17,18,19,20,21,1,2,4,5,7,8])
        for n,p in enumerate(self.pts):
            np.testing.assert_allclose(consistency.joint(self.raw(),n)['point_m'],p,atol=1e-7)
        self.w[:2,3] = 0
        self.assertIsNone(consistency.joint(self.raw(),3)['point_m'])

    def test_exchange(self):
        perm = np.tile(np.arange(12),(3,1))
        perm[0,10:12]=[11,10]
        a = self.raw()
        b = consistency.remap(a,perm)
        np.testing.assert_equal(a.uv_px,consistency.remap(b,perm).uv_px)
        self.assertFalse(np.array_equal(a.uv_px,b.uv_px))

    def test_full_frame(self):
        for axes,theta in [(s,d) for s in 'xyz' for d in (0,90,180)]+[('xyz',[42,106,-78])]:
            r=Rotation.from_euler(axes,theta,degrees=True).as_matrix()
            choices=fitting.frames(self.pts,self.pts@r.T+1,self.w[0])
            self.assertIn('H2',choices)
            for m in choices.values():
                np.testing.assert_allclose(m,r,atol=1e-7)
                self.assertAlmostEqual(np.linalg.det(m),1)
        self.assertFalse(fitting.frames(self.pts,self.pts,np.zeros(12)))

    def test_nonfinite(self):
        self.uv[0,0,0]=float('nan')
        with self.assertRaises(ValueError):
            self.raw()

    def test_metric_gradient_and_outlier(self):
        j=torch.zeros((55,3),dtype=torch.float64,requires_grad=True)
        p=torch.zeros((12,3),dtype=torch.float64)
        p[0,1]=.01
        p[1,1]=1.
        p[2,1]=float('nan')
        f=lambda x:fitting.loss3(x,p,torch.ones(12))
        f(j).backward()
        self.assertGreater(abs(j.grad[16,1]),abs(j.grad[17,1]))
        self.assertTrue(torch.isfinite(j.grad).all())
        e=torch.zeros_like(j)
        e[16,1]=1e-6
        self.assertAlmostEqual(j.grad[16,1].item(),((f(j+e)-f(j-e))/2e-6).item(),places=6)

    def test_calibration(self):
        net=cp2.SharedCalibrator().eval()
        self.assertEqual(sum(x.numel() for x in net.parameters()),963)
        x=net(torch.zeros((36,26))).detach().numpy().reshape(3,12,3)
        a=self.raw()
        frames=[cp2.torso_frame(u,v) for u,v in zip(self.uv,a.valid)]
        np.testing.assert_equal(cp2.apply_predictions(a,frames,x).uv_px,a.uv_px)
        x[...,0]=1
        b=cp2.apply_predictions(a,frames,x)
        np.testing.assert_allclose(np.linalg.norm(b.uv_px-self.uv,axis=-1),np.repeat([[.2*frames[0]['length_px']],[0],[.2*frames[2]['length_px']]],12,axis=1))

    def test_missing_assets(self):
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            pipeline.assets(Path(d),True)

    def test_boundary(self):
        with self.assertRaises(SystemExit):
            pipeline.main(['--pipeline','general','--case','none','--asset-root','.',
                           '--output',str(Path(__file__).parent/'rejected')])

    def test_inadequate_views_cannot_borrow_opposite_side(self):
        from types import SimpleNamespace
        points=torch.zeros(55,3,dtype=torch.float64)
        points[g1.JOINT_IDS]=torch.tensor(self.pts)
        body=SimpleNamespace(rest_joints=points)
        self.w[:2,10]=0
        data=consistency.reconstruct(self.raw(),body)[2]
        self.assertFalse(data['valid_3d'][10])
        self.assertTrue(np.isnan(data['points_m'][10]).all())
        self.assertTrue(data['valid_3d'][11])
        self.assertFalse(data['support_views'][10].any())


class GuardedSelection(unittest.TestCase):
    def setUp(self):
        from azimuth.general.selection import choose
        self.pick = choose
        self.base = dict(valid=True, support=32, joints=list(range(12)), torso=[0.,0.,1.],
                         violations=[], region_hits={}, environment_ok=True, cad='pass',
                         long_bone_outliers=0, problems=[], ground_mm=0., depth_mm=0.,
                         pairs=0, wrapped=0, inside=0)

    def test_no_gain_not_a_veto(self):
        self.assertEqual(self.pick(self.base, self.base), ('C3', []))

    def test_invalid(self):
        bad = dict(valid=False, reason='nonfinite fit')
        self.assertEqual(self.pick(self.base, bad)[0], 'T4')
        self.assertEqual(self.pick(bad, self.base)[0], 'C3')
        with self.assertRaises(ValueError):
            self.pick(bad, bad)

    def test_guard(self):
        for diff in [dict(joints=list(range(11))),dict(support=29),
                     dict(torso=[0,0,-1]),dict(violations=['left_knee_bend']),
                     dict(region_hits={'1/3':1}),dict(cad='uncertain'),
                     dict(long_bone_outliers=1),dict(environment_ok=False),
                     dict(ground_mm=.001),dict(depth_mm=1),dict(problems=['pairs'],pairs=1)]:
            with self.subTest(**diff):
                self.assertEqual(self.pick(self.base,dict(self.base,**diff))[0],'T4')

    def test_penetrating(self):
        a=dict(self.base,ground_mm=5,problems=['ground'],environment_ok=False)
        self.assertEqual(self.pick(a,dict(a,ground_mm=6))[0],'T4')
        self.assertEqual(self.pick(a,dict(a,ground_mm=4))[0],'C3')

    def test_identity_depth_and_support(self):
        from azimuth.general.selection import evidence
        cam=g1.Camera('a',np.eye(3),np.eye(3),np.zeros(3),640,480)
        valid=np.ones((3,12),bool)
        c=g1.ObservationContract.identity([cam]*3,np.ones((3,12,2)),valid,valid)
        d=dict(valid_3d=valid[0], support_views=valid.T.copy(),assignment=np.tile(np.arange(12),(3,1)),
               parallax_deg=np.ones(12)*30,points_m=np.ones((12,3)))
        g=dict(joints=-np.ones((55,3)))
        for reason in ['depth','identity','stereo']:
            with self.assertRaisesRegex(ValueError,reason):
                evidence(None,None,0,g,(c,None,d,None))
            d['assignment'][0,0]=1
            if reason=='identity':d['support_views'][0,1:]=False


class RecoveryContracts(unittest.TestCase):
    def test_self(self):
        from azimuth.general.interfaces import compare, distant
        self.assertTrue(distant('left_hand','torso'))
        self.assertFalse(distant('left_hand','left_thigh'))
        def s(tag, n, x):
            return dict(status='UNCERTAIN', groups={tag:n}, span_mm={tag:x})
        for tag in ('blocking','hand_thigh'):
            self.assertTrue(compare(s(tag,1,1),s(tag,2,1)))
        self.assertFalse(compare(s('interface',1,1),s('interface',2,1)))
        self.assertTrue(compare(s('interface',1,1),s('interface',2,4)))

    def test_protect(self):
        from azimuth.general.recovery import guard
        a=dict(self_check={},violations=[],ground_mm=3,cad='pass',pairs=0,inside=0,
               wrapped=0,depth_mm=0,part_depth={},proximity={'1':[0,4]},visual_px=0,visual_mm=0)
        b=dict(a,ground_mm=0)
        inv=dict(rotations_equal=True, displacement_error_mm=0., relative_mm=0., length_mm=0., angle_deg=0.)
        self.assertFalse(guard(a,b,inv))
        for change in (dict(pairs=1),dict(inside=1),dict(wrapped=1),dict(visual_px=5),
                       dict(proximity={'1':[0,9]}),dict(ground_mm=.001)):
            self.assertTrue(guard(a,dict(b,**change),inv))

    def test_axis(self):
        from azimuth.general.recovery import rigid
        delta=np.array([0.,0.,.005])
        self.assertTrue(np.allclose(g1.NATIVE_AXIS@(g1.NATIVE_AXIS.T@delta),delta))
        x=np.arange(165).reshape(55,3)*.001
        a=dict(q=x,joints=x,vertices=x)
        self.assertLess(rigid(a,dict(a,joints=x+delta,vertices=x+delta),delta)['relative_mm'],1e-8)


class EvidenceSelection(unittest.TestCase):
    def setUp(self):
        from azimuth.general import evidence_selection as es
        self.e = es
        self.fixture = General()
        self.fixture.setUp()
        self.pts = self.fixture.pts

    def test_pair_hypotheses(self):
        for start in (6, 10):
            f = General()
            f.setUp()
            f.uv[:, start:] = f.uv[:, np.arange(start, 12)^1]
            r = self.e.visual(f.raw(), self.pts)['total']
            self.assertGreater(r['label'], 0)
            self.assertEqual(r['position'], 0)
            chain = self.e.hypotheses(f.raw(), self.pts, 6, {})
            self.assertEqual(chain['count'], 512)
            self.assertIsNotNone(chain['full_swap'])
            self.assertIsNotNone(chain['distal_swap'])
            self.assertIsNotNone(chain['runner'])
            self.assertEqual(chain['anchored_best']['code'], (0, 0, 7) if start==10 else (0, 0, 0))

    def test_crossed_or_collapsed(self):
        for ids in ([10,11], [6,7]):
            p = self.pts.copy()
            p[ids] = p[ids[::-1]] if ids[0]==10 else p[6]
            self.assertEqual(self.e.axis_weight(p, self.pts, 6), 0)
        self.assertGreater(self.e.axis_weight(-self.pts, self.pts, 6), .9)

    def test_common_mask_and_wrist(self):
        f = self.fixture
        f.w[:2, 4] = 0
        p = self.pts.copy()
        p[5, 0] += .2
        x, y = [self.e.visual(f.raw(), a) for a in (self.pts, p)]
        self.assertEqual(y['total']['slots'], 34)
        for v in (x, y):
            v.update(strong=[5], support=np.ones((12,3), bool), errors=[0]*8)
        y['support'][5] = False
        self.assertGreater(y['total']['position'], 0)
        chains = [dict(codes={}, decisive=False)]*2
        d = self.e.compare_evidence(x,y,np.linalg.norm(p-self.pts,axis=1)*1000,chains,'C3')
        self.assertIn('joint:right_wrist', d['alerts'])
        f.w[:] = 0
        self.assertIsNone(self.e.visual(f.raw(), p)['total']['label'])

    def test_local_only(self):
        e = self.e
        self.assertIn('interface|right_thigh|torso', e.adjacent())
        self.assertIn('interface|left_thigh|torso', e.adjacent())
        for r in ('blocking:x','hand_thigh:x','local_span:boundary|boundary|torso',
                  'local_span:interface|left_calf|torso','local_span:interface|head|unassigned'):
            self.assertFalse(e.local_review(None,None,None,None,[r],{})[0])
        a = dict(status='FAIL', groups={'x':1}, span_mm={'x':1})
        self.assertFalse(e.interfaces.compare(a,dict(a,span_mm={'x':3})))
        self.assertTrue(e.interfaces.compare(a,dict(a,span_mm={'x':3.00001})))

    def test_duplicate_tie_and_invalid(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        e = self.e
        j = np.zeros((55,3))
        j[g1.JOINT_IDS] = self.pts
        body = SimpleNamespace(rest_joints=torch.tensor(j))
        t = dict(points_m=self.pts, support_views=np.ones((12,3),bool),
                 occluded=np.zeros((12,3),bool), valid_3d=np.ones(12,bool),
                 assignment=np.tile(np.arange(12),(3,1)), parallax_deg=np.ones(12)*25,
                 reliability_3d=np.ones(12))
        risk = dict(valid=True, self_check=dict(blocking=0, unresolved=0,status='PASS'),
                    visual_px=0., depth_mm=0., environment_ok=True, violations=[])
        a = {k:dict(original=risk.copy(),applied=False) for k in e.ORDER}
        x = {k:dict(q=np.zeros((55,3)),t=np.zeros(3),joints=j) for k in a}
        def run():
            return e.decide(body,self.fixture.raw(),a,x,dict.fromkeys(a,t))
        with patch.object(e.recovery,'compare',return_value=[]):
            self.assertEqual(run()['equivalent']['T4'], list(a))
            x['C3']['q'][21,1] = .1
            self.assertEqual(run()['stage'], 'T4')
            for k in ('T4','C2'):
                a[k]['original']['valid'] = False
            self.assertEqual(run()['stage'], 'C3')
            a['C3']['original']['valid'] = False
            with self.assertRaises(ValueError):
                run()
